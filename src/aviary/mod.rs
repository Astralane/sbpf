//! Aviary — Multi-tier optimizing sBPF compiler & live A/B runtime.
//!
//! - **Tier 0 (Parrot / Legacy JIT)**: fast template/baseline JIT in `solana-sbpf`
//! - **Tier 1 (`condor`)**: LLVM `-O2` whole-program AOT/JIT compiler (asynchronous background pool)
//! - **Tier 2 (`peregrine`)**: PGO + input-shape-specialized LLVM `-O3` compiler (asynchronous background pool)
//!
//! The host installs a typed compiler configuration before replay. Standalone
//! callers get the same defaults on first use. No process environment overrides.

#![allow(missing_docs)]

pub mod condor;
pub mod peregrine;

use std::cell::Cell;
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Condvar, Mutex, OnceLock,
};
use std::time::Instant;

pub const TIER_T0_PARROT: u8 = 0;
pub const TIER_T0_LEGACY: u8 = 1;
pub const TIER_T1_CONDOR: u8 = 2;
pub const TIER_T2_PEREGRINE: u8 = 3;
pub const TIER_PGO_SAMPLE: u8 = 4;
pub const TIER_INTERPRETED: u8 = 5;
pub const AB_TARGET_NONE: u8 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AviaryAbMode {
    Off,
    Call,
    Window,
}

#[derive(Clone, Debug)]
pub struct AviaryConfig {
    pub condor_enabled: bool,
    pub peregrine_enabled: bool,
    pub async_compile: bool,
    pub compile_threads: usize,
    pub max_compile_shards: usize,
    pub promotion_cu_threshold: u64,
    pub promotion_cu_per_instruction: u64,
    pub max_t1_programs: usize,
    pub max_code_bytes: usize,
    pub ab_mode: AviaryAbMode,
    pub ab_tiers: Vec<u8>,
    pub ab_window_secs: u64,
}

impl Default for AviaryConfig {
    fn default() -> Self {
        Self {
            condor_enabled: true,
            peregrine_enabled: false,
            async_compile: true,
            compile_threads: 2,
            max_compile_shards: 2,
            promotion_cu_threshold: 2_000_000,
            promotion_cu_per_instruction: 100,
            max_t1_programs: 0,
            max_code_bytes: 2048 * 1024 * 1024,
            ab_mode: AviaryAbMode::Off,
            ab_tiers: vec![0, 1],
            ab_window_secs: 10,
        }
    }
}

static AVIARY_CONFIG: OnceLock<AviaryConfig> = OnceLock::new();
static START_INSTANT: OnceLock<Instant> = OnceLock::new();

impl AviaryConfig {
    fn install(self) -> Self {
        let _ = START_INSTANT.set(Instant::now());
        condor::set_promote_cu(self.promotion_cu_threshold);
        condor::set_promote_cu_per_insn(self.promotion_cu_per_instruction);
        condor::set_enabled(self.condor_enabled);
        peregrine::set_enabled(self.peregrine_enabled);
        if self.async_compile {
            condor::set_compile_timeout_ms(180_000);
        }
        self
    }
}

/// Start the compiler pool on the caller's affinity mask before the first VM runs.
/// Reject late initialization rather than silently reusing workers on other CPUs.
pub fn initialize(settings: AviaryConfig) -> Result<(), &'static str> {
    if !(1..=16).contains(&settings.compile_threads)
        || !(1..=24).contains(&settings.max_compile_shards)
        || settings.ab_tiers.is_empty()
        || settings.ab_window_secs == 0
    {
        return Err("invalid Aviary compiler configuration");
    }
    let mut initialized = false;
    let config = AVIARY_CONFIG.get_or_init(|| {
        initialized = true;
        settings.install()
    });
    if !initialized {
        return Err("Aviary already initialized");
    }
    if config.condor_enabled && config.async_compile {
        worker_pool();
    }
    Ok(())
}

pub fn config() -> &'static AviaryConfig {
    AVIARY_CONFIG.get_or_init(|| AviaryConfig::default().install())
}

/// Ensures env-var configuration has been loaded (cheap fast-path after first call).
#[inline(always)]
pub fn ensure_init() {
    if AVIARY_CONFIG.get().is_none() {
        let _ = config();
    }
}

/// Execution metadata captured by `EbpfVm::execute_program` for the caller (e.g. Agave `vm.rs`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AviaryExecInfo {
    pub actual_tier: u8,
    pub ab_target: u8,
    pub t1_ready: bool,
    pub t2_ready: bool,
    pub prog_key: usize,
}

thread_local! {
    static LAST_EXEC_INFO: Cell<AviaryExecInfo> = const { Cell::new(AviaryExecInfo {
        actual_tier: TIER_INTERPRETED,
        ab_target: AB_TARGET_NONE,
        t1_ready: false,
        t2_ready: false,
        prog_key: 0,
    }) };
    static AB_CALL_SEQ: Cell<u64> = const { Cell::new(0) };
}

#[inline(always)]
pub(crate) fn set_last_exec_info(info: AviaryExecInfo) {
    LAST_EXEC_INFO.with(|c| c.set(info));
}

/// Returns the `AviaryExecInfo` for the most recent `EbpfVm::execute_program` call on this thread.
#[inline(always)]
pub fn take_last_exec_info() -> AviaryExecInfo {
    LAST_EXEC_INFO.with(|c| {
        let v = c.get();
        c.set(AviaryExecInfo {
            actual_tier: TIER_INTERPRETED,
            ab_target: AB_TARGET_NONE,
            t1_ready: false,
            t2_ready: false,
            prog_key: 0,
        });
        v
    })
}

/// Selects the maximum execution tier `(max_tier, ab_target)` for this invocation under A/B mode.
///
/// - When `ab_mode == Off`: returns `(2, AB_TARGET_NONE)` (normal full tiering).
/// - When `ab_mode == Call`: round-robins across `ab_tiers` for every call (returns `(target, target)`).
/// - When `ab_mode == Window`: selects the tier for the current `ab_window_secs` wall-clock window.
#[inline(always)]
pub(crate) fn select_ab_tier() -> (u8, u8) {
    let cfg = config();
    match cfg.ab_mode {
        AviaryAbMode::Off => (2, AB_TARGET_NONE),
        AviaryAbMode::Call => {
            let n = cfg.ab_tiers.len() as u64;
            let seq = AB_CALL_SEQ.with(|c| {
                let s = c.get();
                c.set(s.wrapping_add(1));
                s
            });
            let target = cfg.ab_tiers[(seq.checked_rem(n).expect("nonempty A/B tiers")) as usize];
            (target, target)
        }
        AviaryAbMode::Window => {
            let n = cfg.ab_tiers.len() as u64;
            let elapsed = START_INSTANT
                .get()
                .map(|t| t.elapsed().as_secs())
                .unwrap_or(0);
            let slot_idx = elapsed.checked_div(cfg.ab_window_secs).and_then(|i| i.checked_rem(n)).expect("validated A/B schedule");
            let target = cfg.ab_tiers[slot_idx as usize];
            (target, target)
        }
    }
}

// ---------------------------------------------------------------------------
// Global bounded asynchronous background compiler pool (Tier 1 & Tier 2)
// ---------------------------------------------------------------------------

/// Snapshot of Aviary background compiler pool statistics.
#[derive(Clone, Copy, Debug, Default)]
pub struct AviaryPoolStats {
    pub t1_queued: u64,
    pub t1_compiling: u64,
    pub t1_ready: u64,
    pub t1_failed: u64,
    pub t1_compile_ms_total: u64,
    pub t2_queued: u64,
    pub t2_compiling: u64,
    pub t2_ready: u64,
    pub t2_failed: u64,
    pub t2_compile_ms_total: u64,
    pub queue_dropped: u64,
    pub live_code_bytes: u64,
}

static STAT_T1_QUEUED: AtomicU64 = AtomicU64::new(0);
static STAT_T1_COMPILING: AtomicU64 = AtomicU64::new(0);
static STAT_T1_READY: AtomicU64 = AtomicU64::new(0);
static STAT_T1_FAILED: AtomicU64 = AtomicU64::new(0);
static STAT_T1_COMPILE_MS: AtomicU64 = AtomicU64::new(0);
static STAT_T2_QUEUED: AtomicU64 = AtomicU64::new(0);
static STAT_T2_COMPILING: AtomicU64 = AtomicU64::new(0);
static STAT_T2_READY: AtomicU64 = AtomicU64::new(0);
static STAT_T2_FAILED: AtomicU64 = AtomicU64::new(0);
static STAT_T2_COMPILE_MS: AtomicU64 = AtomicU64::new(0);
static STAT_QUEUE_DROPPED: AtomicU64 = AtomicU64::new(0);
static T1_CLAIMED_COUNT: AtomicUsize = AtomicUsize::new(0);
static LIVE_CODE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Returns a point-in-time snapshot of Aviary background compiler pool counters.
pub fn pool_stats() -> AviaryPoolStats {
    AviaryPoolStats {
        t1_queued: STAT_T1_QUEUED.load(Ordering::Relaxed),
        t1_compiling: STAT_T1_COMPILING.load(Ordering::Relaxed),
        t1_ready: STAT_T1_READY.load(Ordering::Relaxed),
        t1_failed: STAT_T1_FAILED.load(Ordering::Relaxed),
        t1_compile_ms_total: STAT_T1_COMPILE_MS.load(Ordering::Relaxed),
        t2_queued: STAT_T2_QUEUED.load(Ordering::Relaxed),
        t2_compiling: STAT_T2_COMPILING.load(Ordering::Relaxed),
        t2_ready: STAT_T2_READY.load(Ordering::Relaxed),
        t2_failed: STAT_T2_FAILED.load(Ordering::Relaxed),
        t2_compile_ms_total: STAT_T2_COMPILE_MS.load(Ordering::Relaxed),
        queue_dropped: STAT_QUEUE_DROPPED.load(Ordering::Relaxed),
        live_code_bytes: LIVE_CODE_BYTES.load(Ordering::Relaxed) as u64,
    }
}

pub(crate) fn record_code_bytes_added(bytes: usize) {
    LIVE_CODE_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

pub(crate) fn record_code_bytes_freed(bytes: usize) {
    let mut cur = LIVE_CODE_BYTES.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(bytes);
        match LIVE_CODE_BYTES.compare_exchange_weak(
            cur,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(v) => cur = v,
        }
    }
}

pub(crate) fn has_code_byte_headroom() -> bool {
    let max_bytes = config().max_code_bytes;
    max_bytes == 0 || LIVE_CODE_BYTES.load(Ordering::Relaxed) < max_bytes
}

pub(crate) fn try_claim_t1_budget() -> bool {
    if !has_code_byte_headroom() {
        return false;
    }
    let max = config().max_t1_programs;
    if max == 0 {
        T1_CLAIMED_COUNT.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    let mut cur = T1_CLAIMED_COUNT.load(Ordering::Relaxed);
    loop {
        if cur >= max {
            return false;
        }
        match T1_CLAIMED_COUNT.compare_exchange_weak(
            cur,
            cur.saturating_add(1),
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

pub(crate) fn release_t1_budget() {
    let mut cur = T1_CLAIMED_COUNT.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(1);
        match T1_CLAIMED_COUNT.compare_exchange_weak(
            cur,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(v) => cur = v,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompilationPriority {
    Adaptive,
    Precompile,
}

pub(crate) enum CompileJob {
    Tier1 {
        exec_ptr: usize,
        slot: Arc<condor::CondorSlot>,
        snapshot: condor::ProgramSnapshot,
        sbpf_insns: usize,
        priority: CompilationPriority,
    },
    Tier2 {
        exec_ptr: usize,
        slot: Arc<condor::CondorSlot>,
        tier1: Arc<condor::CondorCompiled>,
        snapshot: condor::ProgramSnapshot,
        disc: peregrine::DiscKey,
        guard: peregrine::PeregrineGuard,
        trace: peregrine::PgoTrace,
        cand_cu: u64,
    },
}

impl CompileJob {
    /// Live ROI score = live CU demand divided by estimated compile cost (sBPF insns / hot fns).
    /// Re-evaluated on dequeue so any surging program immediately front-runs the queue (V8-style).
    #[inline]
    fn live_roi(&self) -> f64 {
        match self {
            CompileJob::Tier1 {
                slot, sbpf_insns, priority, ..
            } => {
                if *priority == CompilationPriority::Precompile {
                    return f64::INFINITY;
                }
                let cu = slot.live_cum_cu().max(1) as f64;
                let cost = (*sbpf_insns).max(64) as f64;
                cu / cost
            }
            CompileJob::Tier2 {
                slot,
                trace,
                cand_cu,
                ..
            } => {
                let cu = (*cand_cu).saturating_add(slot.live_condor_cu() / 8).max(1) as f64;
                let cost = trace.hot_fns.len().max(1) as f64;
                cu / cost
            }
        }
    }
}

const MAX_T1_QUEUE: usize = 1024;
const MAX_T2_QUEUE: usize = 1024;

#[derive(Default)]
struct PriorityQueueState {
    t2: Vec<CompileJob>,
    t1: Vec<CompileJob>,
}

impl PriorityQueueState {
    fn pop_best(vec: &mut Vec<CompileJob>) -> Option<CompileJob> {
        if vec.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_score = vec[0].live_roi();
        for (i, j) in vec.iter().enumerate().skip(1) {
            let s = j.live_roi();
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        Some(vec.swap_remove(best_idx))
    }

    fn worst_index(vec: &[CompileJob]) -> Option<(usize, f64)> {
        if vec.is_empty() {
            return None;
        }
        let mut worst_idx = 0usize;
        let mut worst_score = vec[0].live_roi();
        for (i, j) in vec.iter().enumerate().skip(1) {
            let s = j.live_roi();
            if s < worst_score {
                worst_score = s;
                worst_idx = i;
            }
        }
        Some((worst_idx, worst_score))
    }
}

struct WorkerPool {
    queue: Arc<(Mutex<PriorityQueueState>, Condvar)>,
}

static WORKER_POOL: OnceLock<WorkerPool> = OnceLock::new();

fn worker_pool() -> &'static WorkerPool {
    WORKER_POOL.get_or_init(|| {
        let num_threads = config().compile_threads;
        let queue = Arc::new((Mutex::new(PriorityQueueState::default()), Condvar::new()));
        for tid in 0..num_threads {
            let q = Arc::clone(&queue);
            std::thread::Builder::new()
                .name(format!("aviary-cc-{tid}"))
                .spawn(move || loop {
                    let job = {
                        let (lock, cvar) = &*q;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            // Always prioritize highest-ROI Tier 2 Peregrine specs ahead of Tier 1.
                            if let Some(j) = PriorityQueueState::pop_best(&mut st.t2) {
                                break j;
                            }
                            if let Some(j) = PriorityQueueState::pop_best(&mut st.t1) {
                                break j;
                            }
                            st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    run_compile_job(job);
                })
                .expect("failed to spawn Aviary compiler worker");
        }
        WorkerPool { queue }
    })
}

fn run_compile_job(job: CompileJob) {
    match job {
        CompileJob::Tier1 {
            exec_ptr,
            slot,
            snapshot,
            ..
        } => {
            STAT_T1_QUEUED.fetch_sub(1, Ordering::Relaxed);
            STAT_T1_COMPILING.fetch_add(1, Ordering::Relaxed);
            let t0 = Instant::now();
            let res = condor::compile_snapshot(&snapshot);
            let ms = t0.elapsed().as_millis() as u64;
            STAT_T1_COMPILING.fetch_sub(1, Ordering::Relaxed);
            STAT_T1_COMPILE_MS.fetch_add(ms, Ordering::Relaxed);
            match res {
                Ok(mut compiled) => {
                    compiled.budget_counted = true;
                    STAT_T1_READY.fetch_add(1, Ordering::Relaxed);
                    slot.publish_compiled(exec_ptr, compiled, ms);
                }
                Err(err) => {
                    release_t1_budget();
                    STAT_T1_FAILED.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "[AVIARY] T1 Condor compile failed (insns={}, ver={:?}): {}",
                        snapshot.text_bytes.len() / 8,
                        snapshot.version,
                        err
                    );
                    slot.mark_failed(exec_ptr, &err);
                }
            }
        }
        CompileJob::Tier2 {
            exec_ptr,
            slot,
            tier1,
            snapshot,
            disc,
            guard,
            trace,
            ..
        } => {
            STAT_T2_QUEUED.fetch_sub(1, Ordering::Relaxed);
            STAT_T2_COMPILING.fetch_add(1, Ordering::Relaxed);
            let t0 = Instant::now();
            let res = peregrine::compile_peregrine_spec_from_snapshot(
                &snapshot, &tier1, guard, trace,
            );
            let ms = t0.elapsed().as_millis() as u64;
            STAT_T2_COMPILING.fetch_sub(1, Ordering::Relaxed);
            STAT_T2_COMPILE_MS.fetch_add(ms, Ordering::Relaxed);
            match res {
                Ok(mut compiled) => {
                    compiled.budget_counted = true;
                    STAT_T2_READY.fetch_add(1, Ordering::Relaxed);
                    slot.peregrine.publish_spec(exec_ptr, disc, compiled);
                }
                Err(err) => {
                    STAT_T2_FAILED.fetch_add(1, Ordering::Relaxed);
                    eprintln!("[AVIARY] T2 Peregrine compile failed for disc {:?}: {}", disc, err);
                }
            }
        }
    }
}

pub(crate) fn submit_tier1(
    exec_ptr: usize,
    slot: Arc<condor::CondorSlot>,
    snapshot: condor::ProgramSnapshot,
    priority: CompilationPriority,
) -> bool {
    let sbpf_insns = (snapshot.text_bytes.len() / 8).max(1);
    let new_job = CompileJob::Tier1 {
        exec_ptr,
        slot,
        snapshot,
        sbpf_insns,
        priority,
    };
    let (lock, cvar) = &*worker_pool().queue;
    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
    if st.t1.len() >= MAX_T1_QUEUE {
        let new_roi = new_job.live_roi();
        if let Some((worst_idx, worst_roi)) = PriorityQueueState::worst_index(&st.t1) {
            if new_roi > worst_roi {
                let evicted = st.t1.swap_remove(worst_idx);
                if let CompileJob::Tier1 { slot: ev_slot, .. } = evicted {
                    ev_slot.revert_queued_to_cold();
                    release_t1_budget();
                }
                st.t1.push(new_job);
                cvar.notify_one();
                return true;
            }
        }
        STAT_QUEUE_DROPPED.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    STAT_T1_QUEUED.fetch_add(1, Ordering::Relaxed);
    st.t1.push(new_job);
    cvar.notify_one();
    true
}

pub(crate) fn submit_tier2(
    exec_ptr: usize,
    slot: Arc<condor::CondorSlot>,
    tier1: Arc<condor::CondorCompiled>,
    snapshot: condor::ProgramSnapshot,
    disc: peregrine::DiscKey,
    guard: peregrine::PeregrineGuard,
    trace: peregrine::PgoTrace,
    cand_cu: u64,
) -> bool {
    if !has_code_byte_headroom() {
        return false;
    }
    let new_job = CompileJob::Tier2 {
        exec_ptr,
        slot,
        tier1,
        snapshot,
        disc,
        guard,
        trace,
        cand_cu,
    };
    let (lock, cvar) = &*worker_pool().queue;
    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
    if st.t2.len() >= MAX_T2_QUEUE {
        let new_roi = new_job.live_roi();
        if let Some((worst_idx, worst_roi)) = PriorityQueueState::worst_index(&st.t2) {
            if new_roi > worst_roi {
                let evicted = st.t2.swap_remove(worst_idx);
                if let CompileJob::Tier2 {
                    slot: ev_slot,
                    disc: ev_disc,
                    ..
                } = evicted
                {
                    ev_slot.peregrine.revert_attempted(&ev_disc);
                }
                st.t2.push(new_job);
                cvar.notify_one();
                return true;
            }
        }
        STAT_QUEUE_DROPPED.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    STAT_T2_QUEUED.fetch_add(1, Ordering::Relaxed);
    st.t2.push(new_job);
    cvar.notify_one();
    true
}
