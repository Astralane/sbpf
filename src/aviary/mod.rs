//! Aviary — Multi-tier optimizing sBPF compiler & live A/B runtime.
//!
//! - **Tier 0 (Parrot / Legacy JIT)**: fast template/baseline JIT in `solana-sbpf`
//! - **Tier 1 (`condor`)**: LLVM `-O2` whole-program AOT/JIT compiler (asynchronous background pool)
//! - **Tier 2 (`peregrine`)**: PGO + input-shape-specialized LLVM `-O3` compiler (asynchronous background pool)
//!
//! # Environment Variables
//! - `AVIARY=1` (or `AVIARY_MODE=condor|peregrine|off`, or `AVIARY_AB_DIR=/path`):
//!   Enables Aviary tiering automatically (defaults to `peregrine`, i.e., T0 → T1 → T2).
//! - `AVIARY_ASYNC=1` (default `1`; set `0` for deterministic synchronous compilation in tests/benches).
//! - `AVIARY_COMPILE_THREADS=4` (background compiler worker thread count, default `4`).
//! - `AVIARY_MAX_T1_PROGRAMS=0` (optional hard Tier-1 program count cap; `0` = unlimited, governed by `AVIARY_MAX_CODE_MB`).
//! - `AVIARY_MAX_CODE_MB=2048` (soft compiled `.text` byte budget in MiB across Tier-1 & Tier-2; `0` = unlimited).
//! - `AVIARY_PROMOTE_CU=2000000` / `AVIARY_PROMOTE_CU_PER_INSN=100` / `AVIARY_PROMOTE_CALLS` (size-scaled Tier-1 promotion thresholds).
//! - `AVIARY_T2_PROMOTE_CU=1000000` / `AVIARY_T2_PROMOTE_CALLS=32` / `AVIARY_T2_MAX_SPECS=8`.
//! - `AVIARY_AB_MODE=off|call|window` (default `call` if `AVIARY_AB_DIR` is set, else `off`).
//! - `AVIARY_AB_TIERS=0,1,2` (tiers rotated in A/B mode: `0`=Parrot/Legacy T0, `1`=Condor T1, `2`=Peregrine T2).
//! - `AVIARY_AB_WINDOW_SECS=10` (rotation period in seconds when `AVIARY_AB_MODE=window`).

#![allow(missing_docs)]

pub mod condor;
pub mod peregrine;

use std::cell::Cell;
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Condvar, Mutex, OnceLock,
};
use std::time::Instant;

/// Actual execution tier recorded for the most recent `EbpfVm::execute_program` call.
pub const TIER_T0_PARROT: u8 = 0;
pub const TIER_T0_LEGACY: u8 = 1;
pub const TIER_T1_CONDOR: u8 = 2;
pub const TIER_T2_PEREGRINE: u8 = 3;
pub const TIER_PGO_SAMPLE: u8 = 4;
pub const TIER_INTERPRETED: u8 = 5;

/// A/B target bucket (`0` = T0, `1` = T1, `2` = T2, `255` = A/B disabled / unassigned).
pub const AB_TARGET_NONE: u8 = 255;

/// Live A/B routing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AviaryAbMode {
    /// Normal production tiering (always run the highest ready tier).
    Off,
    /// Per-invocation round-robin across `ab_tiers` for every Tier-1-ready program.
    Call,
    /// Wall-clock window rotation every `ab_window_secs` across `ab_tiers`.
    Window,
}

/// Snapshot of runtime Aviary configuration resolved once from environment variables.
#[derive(Clone, Debug)]
pub struct AviaryConfig {
    pub condor_enabled: bool,
    pub peregrine_enabled: bool,
    pub async_compile: bool,
    pub compile_threads: usize,
    /// Optional hard program-count cap (`0` = unlimited, V8-style; bounded by `max_code_bytes`).
    pub max_t1_programs: usize,
    /// Compiled `.text` byte budget across Tier 1 & Tier 2 (`0` = unlimited; default 2048 MiB).
    pub max_code_bytes: usize,
    pub ab_mode: AviaryAbMode,
    pub ab_tiers: Vec<u8>,
    pub ab_window_secs: u64,
}

static AVIARY_CONFIG: OnceLock<AviaryConfig> = OnceLock::new();
static START_INSTANT: OnceLock<Instant> = OnceLock::new();

fn env_flag(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|v| {
        let s = v.trim().to_ascii_lowercase();
        !matches!(s.as_str(), "" | "0" | "false" | "off" | "no")
    })
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Lazily initializes and returns global Aviary configuration from environment variables.
pub fn config() -> &'static AviaryConfig {
    AVIARY_CONFIG.get_or_init(|| {
        let _ = START_INSTANT.set(Instant::now());

        let ab_dir_set = std::env::var("AVIARY_AB_DIR")
            .ok()
            .is_some_and(|s| !s.trim().is_empty());
        let mode_str = std::env::var("AVIARY_MODE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        let aviary_env = env_flag("AVIARY");
        let condor_env = env_flag("CONDOR_ENABLE");
        let peregrine_env = env_flag("PEREGRINE_ENABLE");

        let (condor_enabled, peregrine_enabled) = match mode_str.as_deref() {
            Some("off") | Some("none") | Some("0") => (false, false),
            Some("condor") | Some("t1") => (true, false),
            Some("peregrine") | Some("t2") | Some("all") | Some("ab") => (true, true),
            _ => {
                let c = aviary_env
                    .or(condor_env)
                    .unwrap_or(ab_dir_set);
                let p = if !c {
                    false
                } else {
                    peregrine_env.unwrap_or(true)
                };
                (c, p)
            }
        };

        let async_compile = env_flag("AVIARY_ASYNC").unwrap_or(true);
        let compile_threads = env_u64("AVIARY_COMPILE_THREADS")
            .map(|v| (v as usize).clamp(1, 16))
            .unwrap_or(4);
        // Default 0 = unlimited program count (V8-style: bounded by code-byte budget + size-scaled
        // promotion thresholds + Agave ProgramCache lifetime, never permanent FCFS lockout).
        let max_t1_programs = env_u64("AVIARY_MAX_T1_PROGRAMS")
            .map(|v| v as usize)
            .unwrap_or(0);
        let max_code_bytes = env_u64("AVIARY_MAX_CODE_MB")
            .map(|mb| (mb as usize).saturating_mul(1024 * 1024))
            .unwrap_or(2048 * 1024 * 1024);

        let ab_mode = match std::env::var("AVIARY_AB_MODE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("call") | Some("per_call") | Some("interleaved") => AviaryAbMode::Call,
            Some("window") | Some("slot") => AviaryAbMode::Window,
            Some("off") | Some("none") | Some("0") => AviaryAbMode::Off,
            _ => {
                if ab_dir_set {
                    AviaryAbMode::Call
                } else {
                    AviaryAbMode::Off
                }
            }
        };

        let ab_tiers: Vec<u8> = std::env::var("AVIARY_AB_TIERS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|p| p.trim().parse::<u8>().ok())
                    .filter(|&t| t <= 2)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                if peregrine_enabled {
                    vec![0, 1, 2]
                } else {
                    vec![0, 1]
                }
            });

        let ab_window_secs = env_u64("AVIARY_AB_WINDOW_SECS")
            .unwrap_or(10)
            .max(1);

        // Apply promotion thresholds to Condor & Peregrine atomics.
        if let Some(cu) = env_u64("AVIARY_PROMOTE_CU") {
            condor::set_promote_cu(cu);
        }
        if let Some(cu_per_insn) = env_u64("AVIARY_PROMOTE_CU_PER_INSN") {
            condor::set_promote_cu_per_insn(cu_per_insn);
        }
        if let Some(calls) = env_u64("AVIARY_PROMOTE_CALLS") {
            condor::set_promote_calls(calls);
        }
        if let Some(cu) = env_u64("AVIARY_T2_PROMOTE_CU") {
            peregrine::set_promote_cu(cu);
        }
        if let Some(calls) = env_u64("AVIARY_T2_PROMOTE_CALLS") {
            peregrine::set_promote_calls(calls);
        }
        if let Some(max_specs) = env_u64("AVIARY_T2_MAX_SPECS") {
            peregrine::set_max_specs(max_specs);
        }
        if let Some(samples) = env_u64("AVIARY_T2_SAMPLE_CALLS") {
            peregrine::set_sample_calls(samples);
        }

        if condor_enabled {
            condor::set_enabled(true);
            condor::set_telemetry_enabled(true);
            if async_compile {
                // Off-thread compiles never block replay; allow up to 180s for giant 500k+ insn V3 ELFs
                // running concurrently across multiple compiler workers.
                let timeout_ms = env_u64("AVIARY_COMPILE_TIMEOUT_MS").unwrap_or(180_000);
                condor::set_compile_timeout_ms(timeout_ms);
            }
        }
        if peregrine_enabled {
            peregrine::set_enabled(true);
        }

        if condor_enabled {
            eprintln!(
                "[AVIARY] initialized: condor={} peregrine={} async={} threads={} max_t1={} max_code_mb={} ab_mode={:?} ab_tiers={:?} ab_window={}s",
                condor_enabled,
                peregrine_enabled,
                async_compile,
                compile_threads,
                max_t1_programs,
                max_code_bytes / (1024 * 1024),
                ab_mode,
                ab_tiers,
                ab_window_secs,
            );
        }

        AviaryConfig {
            condor_enabled,
            peregrine_enabled,
            async_compile,
            compile_threads,
            max_t1_programs,
            max_code_bytes,
            ab_mode,
            ab_tiers,
            ab_window_secs,
        }
    })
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
            let target = cfg.ab_tiers[(seq % n) as usize];
            (target, target)
        }
        AviaryAbMode::Window => {
            let n = cfg.ab_tiers.len() as u64;
            let elapsed = START_INSTANT
                .get()
                .map(|t| t.elapsed().as_secs())
                .unwrap_or(0);
            let slot_idx = (elapsed / cfg.ab_window_secs) % n;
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
            cur + 1,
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

pub(crate) enum CompileJob {
    Tier1 {
        exec_ptr: usize,
        slot: Arc<condor::CondorSlot>,
        snapshot: condor::ProgramSnapshot,
        sbpf_insns: usize,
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
                slot, sbpf_insns, ..
            } => {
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
            let _ = std::thread::Builder::new()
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
                });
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
) -> bool {
    let sbpf_insns = (snapshot.text_bytes.len() / 8).max(1);
    let new_job = CompileJob::Tier1 {
        exec_ptr,
        slot,
        snapshot,
        sbpf_insns,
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
