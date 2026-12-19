//! Condor: sBPF -> LLVM IR -> x86-64 optimizing JIT (Tier 1 + online elevation).
//!
//! Lifts verified sBPF (v0..v4) bytecode into compact textual LLVM 18 IR with:
//! - Function discovery + CFG lifting
//! - Non-escaping stack frame promotion (`r10` escape analysis -> private `alloca` -> LLVM SROA/mem2reg)
//! - Direct host-stack addressing for escaping fixed-frame functions (`[host_r10 + const_off]`)
//! - Compact software MMU helpers (flat region table + 1-entry software TLB + Rust slow-path fallback
//!   supporting UnalignedMemoryMapping, gapped v0 stack, and direct-mapping CoW AccessViolationHandler)
//! - Pre-resolved direct syscall table (zero runtime HashMap lookup)
//! - Consensus-exact CU metering with pre-store / pre-syscall / pre-fault precedence
//! - Zero-UB wrapping integer lowering matching SBPF v0..v4 semantics

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::ptr_as_ptr)]
#![allow(missing_docs)]

use super::peregrine;

use     crate::{
    ebpf,
    elf::Executable,
    error::{EbpfError, ProgramResult},
    memory_region::HostBuffer,
    program::SBPFVersion,
    vm::{ContextObject, EbpfVm},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    convert::TryInto,
    ffi::{c_void, CString},
    fmt::Write as FmtWrite,
    fs,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

/// Maximum number of canonical virtual address space buckets indexed by `vaddr >> 32` (0..5:
/// rodata, bytecode, stack, heap, input0). Multi-region direct-mapped accounts miss bucket 4 and
/// hit `MemoryMapping::cache` (16 sets x 4 ways) probed inline in LLVM IR.
pub const CONDOR_MAX_REGIONS: usize = 5;

/// Exit codes returned by compiled Condor functions.
pub const EXIT_OK: i32 = 0;
pub const EXIT_EXCEEDED_MAX_INSNS: i32 = -1;
pub const EXIT_PROGRAM_RESULT: i32 = -2;
pub const EXIT_DIVIDE_BY_ZERO: i32 = -3;
pub const EXIT_DIVIDE_OVERFLOW: i32 = -4;
pub const EXIT_CALL_DEPTH_EXCEEDED: i32 = -5;
pub const EXIT_UNSUPPORTED_INSN: i32 = -6;
pub const EXIT_CALL_OUTSIDE_TEXT: i32 = -7;
pub const EXIT_EXECUTION_OVERRUN: i32 = -8;

const SLOT_COLD: u8 = 0;
const SLOT_READY: u8 = 1;
const SLOT_FAILED: u8 = 2;
const SLOT_COMPILING: u8 = 3;

static CONDOR_ENABLED: AtomicBool = AtomicBool::new(false);
pub(crate) static TELEMETRY_ENABLED: AtomicBool = AtomicBool::new(true);
/// Base Tier-0 -> Tier-1 CU threshold. Effective threshold is
/// `max(PROMOTE_CU_THRESHOLD, sbpf_insns * PROMOTE_CU_PER_INSN)` (V8 `ScaleInterruptBudget`-style).
static PROMOTE_CU_THRESHOLD: AtomicU64 = AtomicU64::new(2_000_000);
static PROMOTE_CU_PER_INSN: AtomicU64 = AtomicU64::new(100);
static PROMOTE_CALLS_THRESHOLD: AtomicU64 = AtomicU64::new(u64::MAX);
pub(crate) static COMPILE_TIMEOUT_MS: AtomicU64 = AtomicU64::new(30_000);

/// Enable or disable Condor online elevation inside `ExecutionMode::Jit`.
pub fn set_enabled(enabled: bool) {
    CONDOR_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Enable or disable per-call telemetry map updates (disable during steady-state benchmarking).
pub fn set_telemetry_enabled(enabled: bool) {
    TELEMETRY_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Whether Condor online elevation is currently enabled.
pub fn is_enabled() -> bool {
    CONDOR_ENABLED.load(Ordering::Relaxed)
}

/// Configure Tier 0 -> Tier 1 promotion CU threshold.
pub fn set_promote_cu(cu_threshold: u64) {
    PROMOTE_CU_THRESHOLD.store(cu_threshold, Ordering::Relaxed);
    if cu_threshold < 1_000_000 {
        PROMOTE_CU_PER_INSN.store(0, Ordering::Relaxed);
    }
}

/// Configure Tier 0 -> Tier 1 size-scaled CU-per-sBPF-instruction factor (`0` disables scaling).
pub fn set_promote_cu_per_insn(cu_per_insn: u64) {
    PROMOTE_CU_PER_INSN.store(cu_per_insn, Ordering::Relaxed);
}

/// Configure Tier 0 -> Tier 1 promotion call count threshold.
pub fn set_promote_calls(calls_threshold: u64) {
    PROMOTE_CALLS_THRESHOLD.store(calls_threshold, Ordering::Relaxed);
}

/// Configure Tier 0 -> Tier 1 promotion thresholds (CU threshold and/or call threshold).
pub fn set_promotion_thresholds(cu_threshold: u64, calls_threshold: u64) {
    PROMOTE_CU_THRESHOLD.store(cu_threshold, Ordering::Relaxed);
    if cu_threshold < 1_000_000 {
        PROMOTE_CU_PER_INSN.store(0, Ordering::Relaxed);
    }
    PROMOTE_CALLS_THRESHOLD.store(calls_threshold, Ordering::Relaxed);
}

/// `Send + 'static` snapshot of an `Executable<C>` sufficient to lift & compile
/// Condor Tier 1 and Peregrine Tier 2 completely off-thread without holding `&Executable<C>`.
#[derive(Clone)]
pub struct ProgramSnapshot {
    pub version: SBPFVersion,
    pub config: crate::vm::Config,
    pub text_vm_addr: u64,
    pub text_bytes: Vec<u8>,
    pub ro_vm_start: u64,
    pub ro_bytes: Vec<u8>,
    pub entry_pc: usize,
    pub func_registry: HashMap<u32, usize>,
    pub syscall_registry: HashMap<u32, (usize, bool)>,
}

impl ProgramSnapshot {
    pub fn from_executable<C: ContextObject>(executable: &Executable<C>) -> Self {
        let version = executable.get_sbpf_version();
        let config = executable.get_config().clone();
        let (text_vm_addr, text_slice) = executable.get_text_bytes();
        let ro_vm_start = executable.get_ro_region().vm_addr_range().start;
        let ro_bytes = executable.get_ro_section().to_vec();
        let entry_pc = executable.get_entrypoint_instruction_offset();
        let mut func_registry = HashMap::new();
        for (key, (_name, pc)) in executable.get_function_registry().iter() {
            func_registry.insert(key, pc);
        }
        let mut syscall_registry = HashMap::new();
        for (key, (name, (cb, _))) in executable.get_loader().get_function_registry().iter() {
            let noreturn = name == b"abort" || name == b"sol_panic_";
            syscall_registry.insert(key, (cb as usize, noreturn));
        }
        Self {
            version,
            config,
            text_vm_addr,
            text_bytes: text_slice.to_vec(),
            ro_vm_start,
            ro_bytes,
            entry_pc,
            func_registry,
            syscall_registry,
        }
    }
}

/// Pin the calling thread to a specific Linux CPU core (used to keep benchmark timing single-core
/// pinned while allowing cold-start parallel LLVM compilation to use all available cores).
#[cfg(target_os = "linux")]
pub fn pin_current_thread_to_core(core_id: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core_id, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Configure per-program compilation timeout in milliseconds.
pub fn set_compile_timeout_ms(timeout_ms: u64) {
    COMPILE_TIMEOUT_MS.store(timeout_ms, Ordering::Relaxed);
}

static FORCE_SLOW_MMU_FAST: AtomicBool = AtomicBool::new(false);

#[inline(always)]
fn force_slow_mmu() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        let v = std::env::var("CONDOR_FORCE_SLOW_MMU").is_ok();
        FORCE_SLOW_MMU_FAST.store(v, Ordering::Relaxed);
        v
    })
}

#[inline(always)]
fn force_slow_mmu_fast() -> bool {
    FORCE_SLOW_MMU_FAST.load(Ordering::Relaxed)
}

#[inline(always)]
fn no_direct_stack_flag() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("CONDOR_NO_DIRECT_STACK").is_ok())
}

#[inline(always)]
fn profile_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("CONDOR_PROFILE").is_ok())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MmuMode {
    FastccNoinline,
    Auto,
    InlineHint,
    AlwaysInline,
}

#[inline(always)]
fn mmu_mode() -> MmuMode {
    static MODE: OnceLock<MmuMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("CONDOR_MMU_MODE").as_deref() {
        Ok("fastcc") => MmuMode::FastccNoinline,
        Ok("auto") => MmuMode::Auto,
        Ok("hint") => MmuMode::InlineHint,
        Ok("always") => MmuMode::AlwaysInline,
        _ => MmuMode::FastccNoinline,
    })
}

static PROF_INVOKES: AtomicU64 = AtomicU64::new(0);
static PROF_SETUP_NS: AtomicU64 = AtomicU64::new(0);
static PROF_SLOW_LOADS: AtomicU64 = AtomicU64::new(0);
static PROF_SLOW_LOAD_NS: AtomicU64 = AtomicU64::new(0);
static PROF_SLOW_STORES: AtomicU64 = AtomicU64::new(0);
static PROF_SLOW_STORE_NS: AtomicU64 = AtomicU64::new(0);
static PROF_SYSCALLS: AtomicU64 = AtomicU64::new(0);
static PROF_SYSCALL_RESYNCS: AtomicU64 = AtomicU64::new(0);

pub fn prof_reset() {
    PROF_INVOKES.store(0, Ordering::Relaxed);
    PROF_SETUP_NS.store(0, Ordering::Relaxed);
    PROF_SLOW_LOADS.store(0, Ordering::Relaxed);
    PROF_SLOW_LOAD_NS.store(0, Ordering::Relaxed);
    PROF_SLOW_STORES.store(0, Ordering::Relaxed);
    PROF_SLOW_STORE_NS.store(0, Ordering::Relaxed);
    PROF_SYSCALLS.store(0, Ordering::Relaxed);
    PROF_SYSCALL_RESYNCS.store(0, Ordering::Relaxed);
}

pub fn prof_print() {
    if !profile_enabled() {
        return;
    }
    let inv = PROF_INVOKES.load(Ordering::Relaxed);
    let setup_ms = PROF_SETUP_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let sl = PROF_SLOW_LOADS.load(Ordering::Relaxed);
    let sl_ms = PROF_SLOW_LOAD_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let ss = PROF_SLOW_STORES.load(Ordering::Relaxed);
    let ss_ms = PROF_SLOW_STORE_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let sc = PROF_SYSCALLS.load(Ordering::Relaxed);
    let sr = PROF_SYSCALL_RESYNCS.load(Ordering::Relaxed);
    println!(
        "\n=== Condor Tier 1 Internal Profile (1 timed pass) ===\n  invokes      : {} (setup/sync_regions: {:.2} ms, {:.1} ns/call)\n  slow_loads   : {} ({:.2} ms, {:.1} ns/miss)\n  slow_stores  : {} ({:.2} ms, {:.1} ns/miss)\n  syscalls     : {} (mem_gen resyncs: {})",
        inv,
        setup_ms,
        setup_ms * 1e6 / inv.max(1) as f64,
        sl,
        sl_ms,
        sl_ms * 1e6 / sl.max(1) as f64,
        ss,
        ss_ms,
        ss_ms * 1e6 / ss.max(1) as f64,
        sc,
        sr,
    );
}

fn opt_level_from_env() -> String {
    std::env::var("CONDOR_OPT_LEVEL").unwrap_or_else(|_| "O2".to_string())
}

fn llc_opt_flag(opt_level: &str) -> &'static str {
    match opt_level {
        "O0" => "-O0",
        "O1" => "-O1",
        "O3" => "-O3",
        _ => "-O2",
    }
}

/// Global telemetry record for one executable observed while Condor is enabled.
#[derive(Clone, Debug)]
pub struct ProgramTelemetry {
    pub executable_ptr: usize,
    pub sbpf_version: SBPFVersion,
    pub sbpf_insns: usize,
    pub num_functions: usize,
    pub non_escaping_funcs: usize,
    pub direct_stack_ops: usize,
    pub general_mem_ops: usize,
    pub promoted: bool,
    pub failed_reason: Option<String>,
    pub parrot_calls: u64,
    pub parrot_cu: u64,
    pub condor_calls: u64,
    pub condor_cu: u64,
    pub promoted_at_call: u64,
    pub promoted_at_cu: u64,
    pub lift_ms: f64,
    pub opt_ms: f64,
    pub llc_ms: f64,
    pub link_ms: f64,
    pub text_bytes: usize,
}

fn telemetry_map() -> &'static Mutex<HashMap<usize, ProgramTelemetry>> {
    static MAP: OnceLock<Mutex<HashMap<usize, ProgramTelemetry>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Snapshot all recorded Condor telemetry entries (sorted by total CU descending).
pub fn telemetry_snapshot() -> Vec<ProgramTelemetry> {
    let guard = telemetry_map().lock().unwrap_or_else(|e| e.into_inner());
    let mut rows: Vec<ProgramTelemetry> = guard.values().cloned().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.parrot_cu.saturating_add(r.condor_cu)));
    rows
}

/// Reset recorded Condor telemetry counters.
pub fn reset_telemetry() {
    let mut guard = telemetry_map().lock().unwrap_or_else(|e| e.into_inner());
    guard.clear();
}

/// Cache-line-aligned wrapper to prevent cross-core false sharing between read-mostly
/// dispatch pointers and mutable telemetry/heat counters.
#[repr(C, align(64))]
#[derive(Debug)]
pub(crate) struct CachePadded<T>(pub(crate) T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for CachePadded<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

#[derive(Debug)]
struct CondorCounters {
    state: AtomicU8,
    cum_cu: AtomicU64,
    calls: AtomicU64,
    condor_calls: AtomicU64,
    condor_cu: AtomicU64,
}

/// Per-`Executable` Condor state (Tier 0 heat counters + Tier 1 compiled artifact).
/// Read-mostly dispatch pointers (`compiled_ptr` and `peregrine` hot line) are
/// cache-line-isolated from mutable atomic counters to prevent cross-core MESI bounce.
#[derive(Debug)]
pub struct CondorSlot {
    compiled_ptr: CachePadded<AtomicPtr<CondorCompiled>>,
    /// Peregrine Tier 2 speculative specialization slot.
    pub peregrine: peregrine::PeregrineSlot,
    counters: CachePadded<CondorCounters>,
    compiled: Mutex<Option<Arc<CondorCompiled>>>,
}

impl Default for CondorSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl CondorSlot {
    pub fn new() -> Self {
        Self {
            compiled_ptr: CachePadded(AtomicPtr::new(std::ptr::null_mut())),
            peregrine: peregrine::PeregrineSlot::new(),
            counters: CachePadded(CondorCounters {
                state: AtomicU8::new(SLOT_COLD),
                cum_cu: AtomicU64::new(0),
                calls: AtomicU64::new(0),
                condor_calls: AtomicU64::new(0),
                condor_cu: AtomicU64::new(0),
            }),
            compiled: Mutex::new(None),
        }
    }

    /// Clear compiled Tier 1 + Tier 2 artifacts and reset heat counters back to cold Tier 0.
    pub fn reset(&self) {
        self.peregrine.reset();
        self.compiled_ptr
            .store(std::ptr::null_mut(), Ordering::Release);
        self.counters.state.store(SLOT_COLD, Ordering::Release);
        self.counters.cum_cu.store(0, Ordering::Relaxed);
        self.counters.calls.store(0, Ordering::Relaxed);
        self.counters.condor_calls.store(0, Ordering::Relaxed);
        self.counters.condor_cu.store(0, Ordering::Relaxed);
        let mut guard = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    #[inline(always)]
    pub fn get_compiled_ref(&self) -> Option<&CondorCompiled> {
        let ptr = self.compiled_ptr.load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `ptr` points to the `Arc<CondorCompiled>` owned by `self.compiled`
            // and is never cleared while execution is active.
            Some(unsafe { &*ptr })
        }
    }

    #[inline(always)]
    pub fn is_ready(&self) -> bool {
        self.counters.state.load(Ordering::Acquire) == SLOT_READY
    }

    #[inline(always)]
    pub(crate) fn live_cum_cu(&self) -> u64 {
        self.counters.cum_cu.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn live_condor_cu(&self) -> u64 {
        self.counters.condor_cu.load(Ordering::Relaxed)
    }

    /// Called if a queued Tier-1 job is displaced by a higher-ROI job before compilation starts.
    #[inline]
    pub(crate) fn revert_queued_to_cold(&self) {
        let _ = self.counters.state.compare_exchange(
            SLOT_COMPILING,
            SLOT_COLD,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
    }

    #[inline(always)]
    pub fn get_compiled(&self) -> Option<Arc<CondorCompiled>> {
        if self.counters.state.load(Ordering::Acquire) != SLOT_READY {
            return None;
        }
        let guard = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(Arc::clone)
    }

    /// Publish a freshly compiled Tier-1 artifact (called by async worker or sync path).
    pub(crate) fn publish_compiled(
        &self,
        exec_ptr: usize,
        compiled: CondorCompiled,
        _total_ms: u64,
    ) {
        if TELEMETRY_ENABLED.load(Ordering::Relaxed) {
            let calls = self.counters.calls.load(Ordering::Relaxed);
            let cum_cu = self.counters.cum_cu.load(Ordering::Relaxed);
            if let Ok(mut map) = telemetry_map().lock() {
                if let Some(entry) = map.get_mut(&exec_ptr) {
                    entry.promoted = true;
                    entry.num_functions = compiled.stats.num_functions;
                    entry.non_escaping_funcs = compiled.stats.non_escaping_stack_funcs;
                    entry.direct_stack_ops = compiled.stats.direct_stack_ops;
                    entry.general_mem_ops = compiled.stats.general_mem_ops;
                    entry.promoted_at_call = calls;
                    entry.promoted_at_cu = cum_cu;
                    entry.lift_ms = compiled.lift_ms;
                    entry.opt_ms = compiled.opt_ms;
                    entry.llc_ms = compiled.llc_ms;
                    entry.link_ms = compiled.link_ms;
                    entry.text_bytes = compiled.text_bytes;
                }
            }
        }
        if compiled.budget_counted {
            super::record_code_bytes_added(compiled.text_bytes);
        }
        let mut guard = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        let arc = Arc::new(compiled);
        let raw = Arc::as_ptr(&arc) as *mut CondorCompiled;
        *guard = Some(arc);
        self.compiled_ptr.store(raw, Ordering::Release);
        self.counters.state.store(SLOT_READY, Ordering::Release);
    }

    /// Mark Tier-1 compilation as permanently failed for this executable.
    pub(crate) fn mark_failed(&self, exec_ptr: usize, err: &str) {
        if std::env::var("CONDOR_DIAG").is_ok() {
            eprintln!("[CONDOR] Tier 1 compile failed: {}", err);
        }
        if TELEMETRY_ENABLED.load(Ordering::Relaxed) {
            if let Ok(mut map) = telemetry_map().lock() {
                if let Some(entry) = map.get_mut(&exec_ptr) {
                    entry.failed_reason = Some(err.to_string());
                }
            }
        }
        self.counters.state.store(SLOT_FAILED, Ordering::Release);
    }

    /// Record a Tier 1 Condor execution (thread-local batched every 64 calls to avoid
    /// hot-path `lock xadd` and cross-core cacheline bouncing).
    #[inline(always)]
    pub fn record_condor_run(&self, exec_ptr: usize, cu: u64) {
        if !TELEMETRY_ENABLED.load(Ordering::Relaxed) {
            return;
        }
        thread_local! {
            static TL_CONDOR_TEL: std::cell::Cell<(usize, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
        }
        let flush = TL_CONDOR_TEL.with(|cell| {
            let (ep, cnt, sum_cu) = cell.get();
            if ep == exec_ptr || cnt == 0 {
                let nc = cnt + 1;
                let ncu = sum_cu.wrapping_add(cu);
                if nc >= 64 {
                    cell.set((exec_ptr, 0, 0));
                    Some((nc, ncu))
                } else {
                    cell.set((exec_ptr, nc, ncu));
                    None
                }
            } else {
                Some((1, cu))
            }
        });
        if let Some((dc, dcu)) = flush {
            let c_calls = self.counters.condor_calls.fetch_add(dc, Ordering::Relaxed) + dc;
            let c_cu = self.counters.condor_cu.fetch_add(dcu, Ordering::Relaxed) + dcu;
            if let Ok(mut map) = telemetry_map().try_lock() {
                if let Some(entry) = map.get_mut(&exec_ptr) {
                    entry.condor_calls = c_calls;
                    entry.condor_cu = c_cu;
                }
            }
        }
    }

    /// Record a Tier 0 execution and promote to Tier 1 Condor if thresholds are met.
    #[inline(always)]
    pub fn record_parrot_and_maybe_promote<C: ContextObject>(
        slot: &Arc<CondorSlot>,
        executable: &Executable<C>,
        cu: u64,
    ) {
        let track_tel = TELEMETRY_ENABLED.load(Ordering::Relaxed);
        let state = slot.counters.state.load(Ordering::Acquire);
        // Keep tracking `cum_cu` while COLD or queued/COMPILING so live ROI priority
        // ("front-running", V8-style) always reflects current mainnet CU demand.
        if !track_tel && state != SLOT_COLD && state != SLOT_COMPILING {
            return;
        }
        let calls = slot.counters.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let cum_cu = slot.counters.cum_cu.fetch_add(cu, Ordering::Relaxed) + cu;
        let exec_ptr = std::ptr::from_ref(executable) as usize;
        let sbpf_insns = (executable.get_text_bytes().1.len() / ebpf::INSN_SIZE).max(1) as u64;

        if track_tel && (calls == 1 || (calls & 0x3f) == 0) {
            if let Ok(mut map) = telemetry_map().try_lock() {
                let entry = map.entry(exec_ptr).or_insert_with(|| ProgramTelemetry {
                    executable_ptr: exec_ptr,
                    sbpf_version: executable.get_sbpf_version(),
                    sbpf_insns: sbpf_insns as usize,
                    num_functions: 0,
                    non_escaping_funcs: 0,
                    direct_stack_ops: 0,
                    general_mem_ops: 0,
                    promoted: false,
                    failed_reason: None,
                    parrot_calls: 0,
                    parrot_cu: 0,
                    condor_calls: 0,
                    condor_cu: 0,
                    promoted_at_call: 0,
                    promoted_at_cu: 0,
                    lift_ms: 0.0,
                    opt_ms: 0.0,
                    llc_ms: 0.0,
                    link_ms: 0.0,
                    text_bytes: 0,
                });
                entry.parrot_calls = calls;
                entry.parrot_cu = cum_cu;
            }
        }

        if state != SLOT_COLD {
            return;
        }
        let base_cu_thresh = PROMOTE_CU_THRESHOLD.load(Ordering::Relaxed);
        let cu_per_insn = PROMOTE_CU_PER_INSN.load(Ordering::Relaxed);
        // V8-style size-scaled interrupt budget: larger programs must prove proportionally
        // higher CU demand before claiming an LLVM compile slot.
        let effective_cu_thresh = base_cu_thresh.max(sbpf_insns.saturating_mul(cu_per_insn));
        let calls_thresh = PROMOTE_CALLS_THRESHOLD.load(Ordering::Relaxed);
        if cum_cu < effective_cu_thresh && calls < calls_thresh {
            return;
        }

        // Fast pre-check before taking CAS/snapshot: if code budget is temporarily full,
        // stay SLOT_COLD (NEVER permanently SLOT_FAILED!) and retry periodically as memory frees.
        if !super::has_code_byte_headroom() {
            return;
        }

        // Atomically claim compilation so only one thread lifts/enqueues.
        if slot
            .counters
            .state
            .compare_exchange(
                SLOT_COLD,
                SLOT_COMPILING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }

        if !super::try_claim_t1_budget() {
            // Budget temporarily full — revert to SLOT_COLD (V8-style: retry later, never permanent lockout).
            slot.counters.state.store(SLOT_COLD, Ordering::Release);
            return;
        }

        let snapshot = ProgramSnapshot::from_executable(executable);
        if super::config().async_compile {
            if !super::submit_tier1(exec_ptr, Arc::clone(slot), snapshot) {
                // Queue temporarily full with strictly higher-ROI jobs — revert to COLD so we retry later.
                super::release_t1_budget();
                slot.counters.state.store(SLOT_COLD, Ordering::Release);
            }
            return;
        }

        let t0 = Instant::now();
        match compile_snapshot(&snapshot) {
            Ok(mut compiled) => {
                compiled.budget_counted = true;
                slot.publish_compiled(exec_ptr, compiled, t0.elapsed().as_millis() as u64);
            }
            Err(err) => {
                super::release_t1_budget();
                slot.mark_failed(exec_ptr, &err);
            }
        }
    }
}

/// One flat virtual memory region entry in the fast region table (32 bytes = power-of-2 stride).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CondorRegion {
    pub vm_start: u64,
    /// Readable byte length (0 if region is empty, gapped, or bucket has multiple regions).
    pub len_r: u64,
    /// Writable byte length (0 if read-only, empty, gapped, or bucket has multiple regions).
    pub len_w: u64,
    pub host_addr: u64,
}

/// Return value from slow load trampoline (16 bytes -> returned in RAX + RDX on SysV x86-64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SlowLoadRet {
    pub val: u64,
    pub rc: i64,
}

pub type SlowLoadFn =
    extern "C" fn(ctx: *mut CondorCtx, vaddr: u64, width: u64, cu_rem: i64) -> SlowLoadRet;
pub type SlowStoreFn = extern "C" fn(
    ctx: *mut CondorCtx,
    vaddr: u64,
    val: u64,
    width: u64,
    cu_rem: i64,
) -> i32;
pub type ResyncFn = extern "C" fn(ctx: *mut CondorCtx);

/// Runtime context passed as the sole pointer argument to `condor_entry`.
/// Compact layout: `regions[0..5]` at offset 0 keeps `rodata`/`stack`/`heap` within x86-64
/// 1-byte `disp8` addressing (`0..128`), `regions[4]` shares CL2 (`128..192`) with the 4
/// hottest execution scalars (`memory_ptr`, `cu_rem`, `r0_out`, `r10_init`), syscall scalars
/// sit in CL3 (`192..224`), cold function pointers follow, and `ret_regs`/`extra_in` are
/// uninitialized on entry (`MaybeUninit`).
#[repr(C)]
pub struct CondorCtx {
    /// 0 (+0..160): Fast flat region table indexed by `vaddr >> 32` (slabs 0..5).
    /// In direct-mapped mode, `regions[4]` also acts as a dynamic MRU bucket-4 account cache.
    pub regions: [CondorRegion; CONDOR_MAX_REGIONS],
    /// 1 (+160): Active `MemoryMapping` pointer for inline 16x4 cache probing & generation check.
    pub memory_ptr: *mut u8,
    /// 2 (+168): Remaining compute units (`cu_rem`).
    pub cu_rem: i64,
    /// 3 (+176): Return register `r0` on exit.
    pub r0_out: u64,
    /// 4 (+184): Initial virtual frame pointer `r10`.
    pub r10_init: u64,
    /// 5 (+192): Raw pointer to `EbpfVm<C>` for direct inline `BuiltinFunction` syscalls & slow paths.
    pub vm_ptr: *mut u8,
    /// 6 (+200): Precomputed `vm.encrypted_host_address().0` for direct `BuiltinFunction` syscalls.
    pub encrypted_vm: u64,
    /// 7 (+208): Pointer to resolved syscall function-pointer table (`*const usize`).
    pub syscalls_ptr: *const usize,
    /// 8 (+216): Cached `MemoryMapping::generation()` for inline post-syscall resync check.
    pub mem_gen: u64,
    /// 9 (+224): Slow-path load trampoline.
    pub slow_load_fn: SlowLoadFn,
    /// 10 (+232): Slow-path store trampoline.
    pub slow_store_fn: SlowStoreFn,
    /// 11 (+240): Cold post-syscall region resync callback (called only if `generation` changed).
    pub resync_fn: ResyncFn,
    /// 12 (+248): Tier 1 `@sbpf_fn_*` pointer table (for Peregrine Tier 2 cold calls).
    pub tier1_fn_ptrs: *const *const c_void,
    /// 13 (+256): Tier 1 `@condor_call_reg` function pointer (for Peregrine Tier 2 unseen `CALL_REG`).
    pub tier1_call_reg_fn: *const c_void,
    /// 14 (+264): Multi-register return slots (`r1..r5` -> indices `0..5`).
    pub ret_regs: [u64; 5],
    /// 15 (+304): Rare extra input registers (`r0, r6, r7, r8, r9` -> indices `0..5`).
    pub extra_in: [u64; 5],
}

#[inline(always)]
fn populate_regions_fast<C: ContextObject>(
    ctx: &mut CondorCtx,
    vm: &mut EbpfVm<C>,
    stack_needed: u64,
) -> bool {
    if force_slow_mmu() {
        return stack_needed == 0;
    }

    let regions = vm.memory().get_regions();
    let mut stack_found = false;
    // O(1) fast path: inspect at most the first `CONDOR_MAX_REGIONS` (5) canonical slabs
    // instead of scanning 60+ Agave 5.0 direct-mapped account regions on every call!
    let check_n = regions.len().min(CONDOR_MAX_REGIONS);
    for r in &regions[..check_n] {
        let len = r.len() as u64;
        if len == 0 {
            continue;
        }
        let range = r.vm_addr_range();
        let b0 = (range.start >> 32) as usize;
        let b1 = ((range.end.saturating_sub(1)) >> 32) as usize;
        if b0 != b1 || b0 >= CONDOR_MAX_REGIONS {
            continue;
        }
        let canonical_start_ok = match b0 {
            2 => range.start == ebpf::MM_STACK_START,
            3 => range.start == ebpf::MM_HEAP_START,
            4 => range.start == ebpf::MM_INPUT_START,
            _ => true,
        };
        if !canonical_start_ok || ctx.regions[b0].len_r != 0 {
            continue;
        }
        let (host_addr, len_w) = match r.host_buffer() {
            HostBuffer::Mutable(p) => (p.addr() as u64, len),
            HostBuffer::Immutable(p) => (p.addr() as u64, 0),
        };
        if stack_needed != 0 && b0 == 2 && len >= stack_needed && len_w != 0 {
            stack_found = true;
        }
        ctx.regions[b0] = CondorRegion {
            vm_start: range.start,
            len_r: len,
            len_w,
            host_addr,
        };
    }
    // Rare fallback if a custom layout placed stack after region index 4.
    if ctx.regions[2].len_r == 0 && regions.len() > CONDOR_MAX_REGIONS {
        if let Some((_, r)) = vm.memory().find_region(ebpf::MM_STACK_START) {
            let len = r.len() as u64;
            let range = r.vm_addr_range();
            if range.start == ebpf::MM_STACK_START
                && ((range.end.saturating_sub(1)) >> 32) == 2
            {
                let (host_addr, len_w) = match r.host_buffer() {
                    HostBuffer::Mutable(p) => (p.addr() as u64, len),
                    HostBuffer::Immutable(p) => (p.addr() as u64, 0),
                };
                if stack_needed != 0 && len >= stack_needed && len_w != 0 {
                    stack_found = true;
                }
                ctx.regions[2] = CondorRegion {
                    vm_start: range.start,
                    len_r: len,
                    len_w,
                    host_addr,
                };
            }
        }
    }
    stack_needed == 0 || stack_found
}

#[cold]
#[inline(never)]
fn update_mru_bucket4_lookup<C: ContextObject>(
    ctx: &mut CondorCtx,
    vm: &mut EbpfVm<C>,
    vaddr: u64,
) {
    if force_slow_mmu() || (vaddr >> 32) != 4 {
        return;
    }
    if let Some((_, r)) = vm.memory().find_region(vaddr) {
        let len = r.len() as u64;
        if len == 0 {
            return;
        }
        let range = r.vm_addr_range();
        if (range.start >> 32) == 4 && ((range.end.saturating_sub(1)) >> 32) == 4 {
            let (host_addr, len_w) = match r.host_buffer() {
                HostBuffer::Mutable(p) => (p.addr() as u64, len),
                HostBuffer::Immutable(p) => (p.addr() as u64, 0),
            };
            ctx.regions[4] = CondorRegion {
                vm_start: range.start,
                len_r: len,
                len_w,
                host_addr,
            };
        }
    }
}

#[cold]
#[inline(never)]
fn sync_regions<C: ContextObject>(ctx: &mut CondorCtx, vm: &mut EbpfVm<C>) {
    ctx.regions = [CondorRegion::default(); CONDOR_MAX_REGIONS];
    populate_regions_fast(ctx, vm, 0);
    let mem = vm.memory();
    ctx.memory_ptr = (mem as *mut crate::memory_region::MemoryMapping).cast::<u8>();
    ctx.mem_gen = mem.generation();
}

#[cold]
extern "C" fn condor_resync_regions_trampoline<C: ContextObject>(ctx_ptr: *mut CondorCtx) {
    let ctx = unsafe { &mut *ctx_ptr };
    let vm = unsafe { &mut *ctx.vm_ptr.cast::<EbpfVm<C>>() };
    if profile_enabled() {
        PROF_SYSCALL_RESYNCS.fetch_add(1, Ordering::Relaxed);
    }
    sync_regions(ctx, vm);
}

#[cold]
#[inline(never)]
fn do_slow_load_second_attempt_width<C: ContextObject>(
    ctx: &mut CondorCtx,
    vaddr: u64,
    width: u64,
    cu_rem: i64,
) -> SlowLoadRet {
    let mem = unsafe { &mut *ctx.memory_ptr.cast::<crate::memory_region::MemoryMapping>() };
    if let Some(val) = mem.load_first_attempt_aviary_uncommon(vaddr, width) {
        return SlowLoadRet {
            val,
            rc: EXIT_OK as i64,
        };
    }
    if cu_rem < 0 {
        ctx.cu_rem = cu_rem;
        return SlowLoadRet {
            val: 0,
            rc: EXIT_EXCEEDED_MAX_INSNS as i64,
        };
    }
    let vm = unsafe { &mut *ctx.vm_ptr.cast::<EbpfVm<C>>() };
    vm.due_insn_count = vm.previous_instruction_meter.saturating_sub(cu_rem as u64);
    let encrypted_vm = vm.encrypted_host_address();
    match width {
        8 => crate::memory_region::MemoryMapping::load_second_attempt::<u64, C>(vaddr, encrypted_vm),
        4 => crate::memory_region::MemoryMapping::load_second_attempt::<u32, C>(vaddr, encrypted_vm),
        1 => crate::memory_region::MemoryMapping::load_second_attempt::<u8, C>(vaddr, encrypted_vm),
        _ => crate::memory_region::MemoryMapping::load_second_attempt::<u16, C>(vaddr, encrypted_vm),
    }
    ctx.cu_rem = vm.previous_instruction_meter as i64;
    vm.due_insn_count = 0;

    match vm.program_result {
        ProgramResult::Ok(val) => {
            sync_regions(ctx, vm);
            update_mru_bucket4_lookup(ctx, vm, vaddr);
            SlowLoadRet {
                val,
                rc: EXIT_OK as i64,
            }
        }
        ProgramResult::Err(_) => SlowLoadRet {
            val: 0,
            rc: EXIT_PROGRAM_RESULT as i64,
        },
    }
}

#[inline(always)]
fn region4_as_words_mut(ctx: &mut CondorCtx) -> &mut [u64; 4] {
    const _: () = assert!(
        std::mem::size_of::<CondorRegion>() == 32 && std::mem::align_of::<CondorRegion>() == 8
    );
    unsafe { &mut *(&mut ctx.regions[4] as *mut CondorRegion as *mut [u64; 4]) }
}

extern "C" fn condor_slow_load_trampoline<C: ContextObject>(
    ctx_ptr: *mut CondorCtx,
    vaddr: u64,
    width: u64,
    cu_rem: i64,
) -> SlowLoadRet {
    let ctx = unsafe { &mut *ctx_ptr };
    let mem = unsafe { &mut *ctx.memory_ptr.cast::<crate::memory_region::MemoryMapping>() };
    let mru_arg = if (vaddr >> 32) == 4 && !force_slow_mmu_fast() {
        Some(region4_as_words_mut(ctx))
    } else {
        None
    };
    if let Some(val) = mem.load_first_attempt_aviary_slab(vaddr, width, mru_arg) {
        return SlowLoadRet {
            val,
            rc: EXIT_OK as i64,
        };
    }
    do_slow_load_second_attempt_width::<C>(ctx, vaddr, width, cu_rem)
}

#[cold]
#[inline(never)]
fn do_slow_store_second_attempt_width<C: ContextObject>(
    ctx: &mut CondorCtx,
    vaddr: u64,
    val: u64,
    width: u64,
    cu_rem: i64,
) -> i32 {
    let mem = unsafe { &mut *ctx.memory_ptr.cast::<crate::memory_region::MemoryMapping>() };
    if mem.store_first_attempt_aviary_uncommon(val, vaddr, width) {
        return EXIT_OK;
    }
    let vm = unsafe { &mut *ctx.vm_ptr.cast::<EbpfVm<C>>() };
    vm.due_insn_count = vm.previous_instruction_meter.saturating_sub(cu_rem as u64);
    let encrypted_vm = vm.encrypted_host_address();
    match width {
        8 => crate::memory_region::MemoryMapping::store_second_attempt::<u64, C>(
            val,
            vaddr,
            encrypted_vm,
        ),
        4 => crate::memory_region::MemoryMapping::store_second_attempt::<u32, C>(
            val as u32,
            vaddr,
            encrypted_vm,
        ),
        1 => crate::memory_region::MemoryMapping::store_second_attempt::<u8, C>(
            val as u8,
            vaddr,
            encrypted_vm,
        ),
        _ => crate::memory_region::MemoryMapping::store_second_attempt::<u16, C>(
            val as u16,
            vaddr,
            encrypted_vm,
        ),
    }
    ctx.cu_rem = vm.previous_instruction_meter as i64;
    vm.due_insn_count = 0;

    match vm.program_result {
        ProgramResult::Ok(_) => {
            sync_regions(ctx, vm);
            update_mru_bucket4_lookup(ctx, vm, vaddr);
            EXIT_OK
        }
        ProgramResult::Err(_) => EXIT_PROGRAM_RESULT,
    }
}

extern "C" fn condor_slow_store_trampoline<C: ContextObject>(
    ctx_ptr: *mut CondorCtx,
    vaddr: u64,
    val: u64,
    width: u64,
    cu_rem: i64,
) -> i32 {
    let ctx = unsafe { &mut *ctx_ptr };
    if cu_rem < 0 {
        ctx.cu_rem = cu_rem;
        return EXIT_EXCEEDED_MAX_INSNS;
    }
    let mem = unsafe { &mut *ctx.memory_ptr.cast::<crate::memory_region::MemoryMapping>() };
    let mru_arg = if (vaddr >> 32) == 4 && !force_slow_mmu_fast() {
        Some(region4_as_words_mut(ctx))
    } else {
        None
    };
    if mem.store_first_attempt_aviary_slab(val, vaddr, width, mru_arg) {
        return EXIT_OK;
    }
    do_slow_store_second_attempt_width::<C>(ctx, vaddr, val, width, cu_rem)
}

/// Statistics about the lifted program.
#[derive(Clone, Debug, Default)]
pub struct LiftStats {
    pub sbpf_insns: usize,
    pub num_functions: usize,
    pub non_escaping_stack_funcs: usize,
    pub escaping_stack_funcs: usize,
    pub direct_stack_ops: usize,
    pub general_mem_ops: usize,
    pub internal_calls: usize,
    pub syscalls: usize,
    pub indirect_calls: usize,
}

/// Reusable static analysis metadata saved on `CondorCompiled` so Peregrine Tier 2 can lift
/// hot subsets without re-decoding or re-analyzing the ELF.
pub(crate) struct LiftedMeta {
    pub version: SBPFVersion,
    pub text_vm_addr: u64,
    pub ro_vm_start: u64,
    pub ro_bytes: Vec<u8>,
    pub entry_pc: usize,
    pub has_call_reg: bool,
    pub insns: Vec<Option<DecodedInsn>>,
    pub func_entries: BTreeSet<usize>,
    pub func_index: HashMap<usize, usize>,
    pub noreturn_fns: BTreeSet<usize>,
    pub cfgs: BTreeMap<usize, FunctionCfg>,
    pub cc_info: CallingConvInfo,
    pub syscall_index_by_key: HashMap<u32, u32>,
}

/// Output of lifting an `Executable` to textual LLVM IR (single or multi-shard for parallel compilation).
pub struct LiftedProgram {
    pub llvm_ir: String,
    pub llvm_ir_shards: Vec<String>,
    pub stats: LiftStats,
    pub entry_pc: usize,
    pub function_pcs: Vec<usize>,
    pub syscalls: Vec<usize>,
    pub(crate) meta: LiftedMeta,
}

/// Compiled native x86-64 artifact produced by LLVM `opt` + `llc` + `clang -shared`.
pub struct CondorCompiled {
    pub stats: LiftStats,
    pub lift_ms: f64,
    pub opt_ms: f64,
    pub llc_ms: f64,
    pub link_ms: f64,
    pub text_bytes: usize,
    pub(crate) syscalls: Vec<usize>,
    pub(crate) tier1_fn_ptrs: Vec<*const c_void>,
    pub(crate) tier1_call_reg_ptr: *const c_void,
    pub(crate) meta: LiftedMeta,
    pub(crate) budget_counted: bool,
    lib_handle: *mut c_void,
    entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32,
    temp_dir: PathBuf,
}

unsafe impl Send for CondorCompiled {}
unsafe impl Sync for CondorCompiled {}

impl std::fmt::Debug for CondorCompiled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CondorCompiled")
            .field("text_bytes", &self.text_bytes)
            .field("stats", &self.stats)
            .finish()
    }
}

impl Drop for CondorCompiled {
    fn drop(&mut self) {
        if self.budget_counted {
            super::record_code_bytes_freed(self.text_bytes);
            super::release_t1_budget();
        }
        if !self.lib_handle.is_null() {
            unsafe {
                libc::dlclose(self.lib_handle);
            }
        }
        let _ = fs::remove_dir_all(&self.temp_dir);
    }
}

impl CondorCompiled {
    /// Execute this compiled Condor Tier 1 program directly against `EbpfVm`.
    pub fn invoke<C: ContextObject>(&self, executable: &Executable<C>, vm: &mut EbpfVm<C>) {
        invoke_condor_entry(
            self.entry_fn,
            &self.syscalls,
            self.tier1_fn_ptrs.as_ptr(),
            self.tier1_call_reg_ptr,
            executable,
            vm,
        );
    }
}

pub(crate) fn invoke_condor_entry<C: ContextObject>(
    entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32,
    syscalls: &[usize],
    tier1_fn_ptrs: *const *const c_void,
    tier1_call_reg_fn: *const c_void,
    executable: &Executable<C>,
    vm: &mut EbpfVm<C>,
) {
    let _ = invoke_condor_entry_inner(
        entry_fn,
        syscalls,
        tier1_fn_ptrs,
        tier1_call_reg_fn,
        executable,
        vm,
        false,
    );
}

/// Fused Peregrine Tier 2 entry: verifies fixed-frame stack invariants inside the same
/// single `populate_regions_fast` pass over `regions[..5]` so T2 dispatch never scans
/// `MemoryMapping::regions` twice. Returns `false` without executing if stack invariants fail.
#[inline(always)]
pub(crate) fn invoke_condor_entry_verified<C: ContextObject>(
    entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32,
    syscalls: &[usize],
    tier1_fn_ptrs: *const *const c_void,
    tier1_call_reg_fn: *const c_void,
    executable: &Executable<C>,
    vm: &mut EbpfVm<C>,
) -> bool {
    invoke_condor_entry_inner(
        entry_fn,
        syscalls,
        tier1_fn_ptrs,
        tier1_call_reg_fn,
        executable,
        vm,
        true,
    )
}

#[inline(always)]
fn invoke_condor_entry_inner<C: ContextObject>(
    entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32,
    syscalls: &[usize],
    tier1_fn_ptrs: *const *const c_void,
    tier1_call_reg_fn: *const c_void,
    executable: &Executable<C>,
    vm: &mut EbpfVm<C>,
    require_verified_stack: bool,
) -> bool {
    let t_setup = if profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let version = executable.get_sbpf_version();
    let config = executable.get_config();
    let stack_frame_size = config.stack_frame_size as u64;
    let stack_needed = if !version.manual_stack_frame_bump() {
        if require_verified_stack
            && vm.registers[10] != ebpf::MM_STACK_START.saturating_add(stack_frame_size)
        {
            return false;
        }
        (config.max_call_depth as u64) * stack_frame_size
    } else {
        0
    };

    let r1 = vm.registers[1];
    let r2 = vm.registers[2];
    let r3 = vm.registers[3];
    let r4 = vm.registers[4];
    let r5 = vm.registers[5];
    let r10 = vm.registers[10];
    let initial_meter = vm.previous_instruction_meter;

    let vm_ptr = (vm as *mut EbpfVm<C>).cast::<u8>();
    let encrypted_vm = vm.encrypted_host_address().0;
    let mem_ptr = (vm.memory() as *mut crate::memory_region::MemoryMapping).cast::<u8>();
    let mem_gen = vm.memory().generation();

    let mut ctx = CondorCtx {
        regions: [CondorRegion::default(); CONDOR_MAX_REGIONS],
        memory_ptr: mem_ptr,
        cu_rem: initial_meter as i64,
        r0_out: 0,
        r10_init: r10,
        vm_ptr,
        encrypted_vm,
        syscalls_ptr: syscalls.as_ptr(),
        mem_gen,
        slow_load_fn: condor_slow_load_trampoline::<C>,
        slow_store_fn: condor_slow_store_trampoline::<C>,
        resync_fn: condor_resync_regions_trampoline::<C>,
        tier1_fn_ptrs,
        tier1_call_reg_fn,
        ret_regs: [0u64; 5],
        extra_in: [0u64; 5],
    };
    let stack_ok = populate_regions_fast(&mut ctx, vm, stack_needed);
    if require_verified_stack && !stack_ok {
        return false;
    }

    if let Some(t) = t_setup {
        PROF_INVOKES.fetch_add(1, Ordering::Relaxed);
        PROF_SETUP_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    let rc = (entry_fn)(&mut ctx as *mut CondorCtx, r1, r2, r3, r4, r5);

    if rc == EXIT_EXCEEDED_MAX_INSNS || ctx.cu_rem < 0 {
        vm.due_insn_count = vm.previous_instruction_meter;
        vm.program_result = ProgramResult::Err(EbpfError::ExceededMaxInstructions);
    } else {
        vm.due_insn_count = vm
            .previous_instruction_meter
            .saturating_sub(ctx.cu_rem as u64);
        match rc {
            EXIT_OK => {
                vm.program_result = ProgramResult::Ok(ctx.r0_out);
            }
            EXIT_PROGRAM_RESULT => {
                // `vm.program_result` already populated by syscall or slow-path MMU.
            }
            EXIT_DIVIDE_BY_ZERO => {
                vm.program_result = ProgramResult::Err(EbpfError::DivideByZero);
            }
            EXIT_DIVIDE_OVERFLOW => {
                vm.program_result = ProgramResult::Err(EbpfError::DivideOverflow);
            }
            EXIT_CALL_DEPTH_EXCEEDED => {
                vm.program_result = ProgramResult::Err(EbpfError::CallDepthExceeded);
            }
            EXIT_UNSUPPORTED_INSN => {
                vm.program_result = ProgramResult::Err(EbpfError::UnsupportedInstruction);
            }
            EXIT_CALL_OUTSIDE_TEXT => {
                vm.program_result = ProgramResult::Err(EbpfError::CallOutsideTextSegment);
            }
            EXIT_EXECUTION_OVERRUN => {
                vm.program_result = ProgramResult::Err(EbpfError::ExecutionOverrun);
            }
            _ => {
                vm.program_result = ProgramResult::Err(EbpfError::UnsupportedInstruction);
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodedInsn {
    pub pc: usize,
    pub op: u8,
    pub dst: u8,
    pub src: u8,
    pub off: i16,
    pub imm: i64,
    pub slots: usize,
}

fn decode_program(text: &[u8], version: SBPFVersion) -> Vec<Option<DecodedInsn>> {
    let n = text.len() / ebpf::INSN_SIZE;
    let mut out = vec![None; n];
    let mut pc = 0usize;
    while pc < n {
        let insn = ebpf::get_insn_unchecked(text, pc);
        let is_lddw = insn.opc == ebpf::LD_DW_IMM && !version.disable_lddw();
        if is_lddw && pc + 1 < n {
            let next = ebpf::get_insn_unchecked(text, pc + 1);
            let imm64 = ((insn.imm as u32) as u64) | (((next.imm as u32) as u64) << 32);
            out[pc] = Some(DecodedInsn {
                pc,
                op: insn.opc,
                dst: insn.dst,
                src: insn.src,
                off: insn.off,
                imm: imm64 as i64,
                slots: 2,
            });
            pc += 2;
        } else {
            out[pc] = Some(DecodedInsn {
                pc,
                op: insn.opc,
                dst: insn.dst,
                src: insn.src,
                off: insn.off,
                imm: insn.imm,
                slots: 1,
            });
            pc += 1;
        }
    }
    out
}

pub(crate) fn is_cond_jmp(op: u8, version: SBPFVersion) -> bool {
    let cls = op & 0x07;
    let hi = op & 0xf0;
    if cls == ebpf::BPF_JMP64 {
        matches!(
            hi,
            0x10 | 0x20 | 0x30 | 0x40 | 0x50 | 0x60 | 0x70 | 0xa0 | 0xb0 | 0xc0 | 0xd0
        )
    } else if cls == ebpf::BPF_JMP32 && version.enable_jmp32() {
        matches!(
            hi,
            0x10 | 0x20 | 0x30 | 0x40 | 0x50 | 0x60 | 0x70 | 0xa0 | 0xb0 | 0xc0 | 0xd0
        )
    } else {
        false
    }
}

pub(crate) fn is_load_op(op: u8, version: SBPFVersion) -> Option<u8> {
    if version.move_memory_instruction_classes() {
        match op {
            ebpf::LD_1B_REG => Some(1),
            ebpf::LD_2B_REG => Some(2),
            ebpf::LD_4B_REG => Some(4),
            ebpf::LD_8B_REG => Some(8),
            _ => None,
        }
    } else {
        match op {
            ebpf::LD_B_REG => Some(1),
            ebpf::LD_H_REG => Some(2),
            ebpf::LD_W_REG => Some(4),
            ebpf::LD_DW_REG => Some(8),
            _ => None,
        }
    }
}

pub(crate) fn is_store_op(op: u8, version: SBPFVersion) -> Option<(u8, bool)> {
    if version.move_memory_instruction_classes() {
        match op {
            ebpf::ST_1B_IMM => Some((1, false)),
            ebpf::ST_2B_IMM => Some((2, false)),
            ebpf::ST_4B_IMM => Some((4, false)),
            ebpf::ST_8B_IMM => Some((8, false)),
            ebpf::ST_1B_REG => Some((1, true)),
            ebpf::ST_2B_REG => Some((2, true)),
            ebpf::ST_4B_REG => Some((4, true)),
            ebpf::ST_8B_REG => Some((8, true)),
            _ => None,
        }
    } else {
        match op {
            ebpf::ST_B_IMM => Some((1, false)),
            ebpf::ST_H_IMM => Some((2, false)),
            ebpf::ST_W_IMM => Some((4, false)),
            ebpf::ST_DW_IMM => Some((8, false)),
            ebpf::ST_B_REG => Some((1, true)),
            ebpf::ST_H_REG => Some((2, true)),
            ebpf::ST_W_REG => Some((4, true)),
            ebpf::ST_DW_REG => Some((8, true)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CallTarget {
    Internal(usize),
    Syscall(u32, usize, bool),
    Unsupported,
}

fn resolve_call_imm(
    insn: &DecodedInsn,
    version: SBPFVersion,
    snapshot: &ProgramSnapshot,
    num_insns: usize,
) -> CallTarget {
    if version.static_syscalls() {
        if insn.src == 0 {
            let key = insn.imm as u32;
            if let Some(&(cb, noreturn)) = snapshot.syscall_registry.get(&key) {
                CallTarget::Syscall(key, cb, noreturn)
            } else {
                CallTarget::Unsupported
            }
        } else if insn.src == 1 {
            let target = (insn.pc as i64).saturating_add(1).saturating_add(insn.imm);
            if target >= 0 && (target as usize) < num_insns {
                CallTarget::Internal(target as usize)
            } else {
                CallTarget::Unsupported
            }
        } else {
            CallTarget::Unsupported
        }
    } else {
        let key = insn.imm as u32;
        if let Some(&(cb, noreturn)) = snapshot.syscall_registry.get(&key) {
            CallTarget::Syscall(key, cb, noreturn)
        } else if let Some(&target_pc) = snapshot.func_registry.get(&key) {
            if target_pc < num_insns {
                CallTarget::Internal(target_pc)
            } else {
                CallTarget::Unsupported
            }
        } else {
            CallTarget::Unsupported
        }
    }
}

pub(crate) struct FunctionCfg {
    pub entry_pc: usize,
    pub block_starts: BTreeSet<usize>,
    pub r10_escapes: bool,
    pub min_stack_off: i32,
}

fn analyze_function(
    entry_pc: usize,
    insns: &[Option<DecodedInsn>],
    version: SBPFVersion,
    snapshot: &ProgramSnapshot,
    noreturn_fns: &BTreeSet<usize>,
) -> FunctionCfg {
    let num_insns = insns.len();
    let mut reachable = BTreeSet::new();
    let mut block_starts = BTreeSet::new();
    let mut worklist = VecDeque::new();
    let no_direct_stack = no_direct_stack_flag();
    let mut r10_escapes = version.manual_stack_frame_bump() || no_direct_stack;
    let mut min_stack_off: i32 = 0;

    block_starts.insert(entry_pc);
    worklist.push_back(entry_pc);

    while let Some(pc) = worklist.pop_front() {
        if pc >= insns.len() || !reachable.insert(pc) {
            continue;
        }
        let Some(insn) = insns[pc] else {
            continue;
        };

        if !r10_escapes {
            if let Some(w) = is_load_op(insn.op, version) {
                if insn.dst == 10 {
                    r10_escapes = true;
                }
                if insn.src == 10 {
                    let off = insn.off as i32;
                    if !(-4096 <= off && off + (w as i32) <= 0) {
                        r10_escapes = true;
                    } else if off < min_stack_off {
                        min_stack_off = off;
                    }
                }
            } else if let Some((w, is_reg)) = is_store_op(insn.op, version) {
                if is_reg && insn.src == 10 {
                    r10_escapes = true;
                }
                if insn.dst == 10 {
                    let off = insn.off as i32;
                    if !(-4096 <= off && off + (w as i32) <= 0) {
                        r10_escapes = true;
                    } else if off < min_stack_off {
                        min_stack_off = off;
                    }
                }
            } else if insn.dst == 10
                || insn.src == 10
                || (insn.op == ebpf::CALL_REG && ((insn.imm as u8) & 0x0f) == 10)
            {
                r10_escapes = true;
            }
        }

        let next_pc = pc + insn.slots;
        if insn.op == ebpf::EXIT {
            continue;
        }
        if insn.op == ebpf::CALL_IMM {
            match resolve_call_imm(&insn, version, snapshot, num_insns) {
                CallTarget::Syscall(_, _, true) => continue,
                CallTarget::Internal(t) => {
                    // Callee may read caller-frame stack arguments (e.g. >5 args ABI),
                    // so only leaf functions (no internal/indirect calls) may use a private
                    // LLVM `alloca` `%local_frame` instead of `%host_r10`.
                    r10_escapes = true;
                    if noreturn_fns.contains(&t) {
                        continue;
                    }
                }
                _ => {}
            }
        }
        if insn.op == ebpf::CALL_REG {
            r10_escapes = true;
        }
        if insn.op == ebpf::JA {
            let target = (pc as isize + 1 + insn.off as isize) as usize;
            if target < insns.len() {
                block_starts.insert(target);
                worklist.push_back(target);
            }
            continue;
        }
        if is_cond_jmp(insn.op, version) {
            let target = (pc as isize + 1 + insn.off as isize) as usize;
            if target < insns.len() {
                block_starts.insert(target);
                worklist.push_back(target);
            }
            if next_pc < insns.len() {
                block_starts.insert(next_pc);
                worklist.push_back(next_pc);
            }
            continue;
        }
        if next_pc < insns.len() {
            worklist.push_back(next_pc);
        }
    }

    // Soundness check for private `alloca` promotion:
    // Every byte loaded from `[r10 + off]` must be definitely written earlier in THIS
    // function on ALL paths from `entry_pc`. Otherwise the function may be reading an
    // incoming stack argument placed by the caller at `[caller_r10 + 0]` (V3) /
    // `[caller_r10 + 4096]` (V0) or leftover bytes from a prior call at the same depth.
    if !r10_escapes && min_stack_off < 0 {
        let blocks: Vec<usize> = block_starts.iter().copied().collect();
        let idx_of: HashMap<usize, usize> = blocks
            .iter()
            .enumerate()
            .map(|(i, &pc)| (pc, i))
            .collect();
        let nb = blocks.len();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut block_ops: Vec<Vec<(bool, usize, usize)>> = vec![Vec::new(); nb];

        for (bi, &start_pc) in blocks.iter().enumerate() {
            let next_block_start = blocks.get(bi + 1).copied().unwrap_or(usize::MAX);
            let mut pc = start_pc;
            while pc < insns.len() {
                if pc != start_pc && pc >= next_block_start {
                    if let Some(&si) = idx_of.get(&pc) {
                        succs[bi].push(si);
                    }
                    break;
                }
                let Some(insn) = insns[pc] else { break };
                if let Some(w) = is_load_op(insn.op, version) {
                    if insn.src == 10 {
                        let base = (4096i32 + insn.off as i32) as usize;
                        block_ops[bi].push((false, base, w as usize));
                    }
                } else if let Some((w, _)) = is_store_op(insn.op, version) {
                    if insn.dst == 10 {
                        let base = (4096i32 + insn.off as i32) as usize;
                        block_ops[bi].push((true, base, w as usize));
                    }
                }
                let next_pc = pc + insn.slots;
                if insn.op == ebpf::EXIT {
                    break;
                }
                if insn.op == ebpf::CALL_IMM {
                    match resolve_call_imm(&insn, version, snapshot, num_insns) {
                        CallTarget::Syscall(_, _, true) => break,
                        CallTarget::Internal(t) if noreturn_fns.contains(&t) => break,
                        _ => {}
                    }
                }
                if insn.op == ebpf::JA {
                    let target = (pc as isize + 1 + insn.off as isize) as usize;
                    if let Some(&si) = idx_of.get(&target) {
                        succs[bi].push(si);
                    }
                    break;
                }
                if is_cond_jmp(insn.op, version) {
                    let target = (pc as isize + 1 + insn.off as isize) as usize;
                    if let Some(&si) = idx_of.get(&target) {
                        succs[bi].push(si);
                    }
                    if let Some(&si) = idx_of.get(&next_pc) {
                        succs[bi].push(si);
                    }
                    break;
                }
                pc = next_pc;
            }
        }

        let mut in_state: Vec<Option<[u64; 64]>> = vec![None; nb];
        let entry_bi = idx_of[&entry_pc];
        in_state[entry_bi] = Some([0u64; 64]);
        let mut wl: VecDeque<usize> = VecDeque::new();
        wl.push_back(entry_bi);

        while let Some(bi) = wl.pop_front() {
            let mut cur = in_state[bi].unwrap();
            for &(is_store, base, w) in &block_ops[bi] {
                if is_store {
                    for b in base..base + w {
                        cur[b >> 6] |= 1u64 << (b & 63);
                    }
                }
            }
            for &si in &succs[bi] {
                match &mut in_state[si] {
                    None => {
                        in_state[si] = Some(cur);
                        wl.push_back(si);
                    }
                    Some(prev) => {
                        let mut changed = false;
                        for k in 0..64 {
                            let new_v = prev[k] & cur[k];
                            if new_v != prev[k] {
                                prev[k] = new_v;
                                changed = true;
                            }
                        }
                        if changed {
                            wl.push_back(si);
                        }
                    }
                }
            }
        }

        'verify: for bi in 0..nb {
            let Some(mut cur) = in_state[bi] else { continue };
            for &(is_store, base, w) in &block_ops[bi] {
                if is_store {
                    for b in base..base + w {
                        cur[b >> 6] |= 1u64 << (b & 63);
                    }
                } else {
                    for b in base..base + w {
                        if (cur[b >> 6] & (1u64 << (b & 63))) == 0 {
                            r10_escapes = true;
                            break 'verify;
                        }
                    }
                }
            }
        }
    }

    FunctionCfg {
        entry_pc,
        block_starts,
        r10_escapes,
        min_stack_off,
    }
}

/// Compute the set of internal functions that can never return normally (`EXIT_OK`), e.g.
/// Rust panic wrappers (`core::panicking::panic*`) whose paths all terminate in `abort`/`sol_panic_`.
fn find_noreturn_functions(
    func_entries: &BTreeSet<usize>,
    insns: &[Option<DecodedInsn>],
    version: SBPFVersion,
    snapshot: &ProgramSnapshot,
) -> BTreeSet<usize> {
    let num_insns = insns.len();
    let mut noreturn = BTreeSet::new();
    loop {
        let mut changed = false;
        for &entry_pc in func_entries {
            if noreturn.contains(&entry_pc) {
                continue;
            }
            let mut visited = BTreeSet::new();
            let mut wl = VecDeque::new();
            wl.push_back(entry_pc);
            let mut can_return = false;
            while let Some(pc) = wl.pop_front() {
                if pc >= num_insns || !visited.insert(pc) {
                    continue;
                }
                let Some(insn) = insns[pc] else { continue };
                if insn.op == ebpf::EXIT {
                    can_return = true;
                    break;
                }
                if insn.op == ebpf::CALL_IMM {
                    match resolve_call_imm(&insn, version, snapshot, num_insns) {
                        CallTarget::Syscall(_, _, true) => continue,
                        CallTarget::Internal(t) if noreturn.contains(&t) => continue,
                        _ => {}
                    }
                }
                let next_pc = pc + insn.slots;
                if insn.op == ebpf::JA {
                    let target = (pc as isize + 1 + insn.off as isize) as usize;
                    if target < num_insns {
                        wl.push_back(target);
                    }
                    continue;
                }
                if is_cond_jmp(insn.op, version) {
                    let target = (pc as isize + 1 + insn.off as isize) as usize;
                    if target < num_insns {
                        wl.push_back(target);
                    }
                    if next_pc < num_insns {
                        wl.push_back(next_pc);
                    }
                    continue;
                }
                if next_pc < num_insns {
                    wl.push_back(next_pc);
                }
            }
            if !can_return {
                noreturn.insert(entry_pc);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    noreturn
}

/// Lift a verified `Executable` into compact LLVM 18 textual IR.
pub fn lift_executable<C: ContextObject>(executable: &Executable<C>) -> LiftedProgram {
    let snapshot = ProgramSnapshot::from_executable(executable);
    lift_snapshot(&snapshot)
}

/// Lift a `ProgramSnapshot` into compact LLVM 18 textual IR (fully `Send + 'static`).
pub fn lift_snapshot(snapshot: &ProgramSnapshot) -> LiftedProgram {
    let version = snapshot.version;
    let text_vm_addr = snapshot.text_vm_addr;
    let text_bytes = snapshot.text_bytes.as_slice();
    let entry_pc = snapshot.entry_pc;
    let insns = decode_program(text_bytes, version);
    let num_insns = insns.len();
    let total_insns = insns.iter().filter(|x| x.is_some()).count();

    let mut has_call_reg = false;
    let mut func_entries = BTreeSet::new();
    func_entries.insert(entry_pc);
    let n_reg = func_entries.len();
    for maybe in &insns {
        let Some(insn) = maybe else { continue };
        if insn.op == ebpf::CALL_IMM {
            if let CallTarget::Internal(target) =
                resolve_call_imm(insn, version, snapshot, num_insns)
            {
                if target < num_insns && insns[target].is_some() {
                    func_entries.insert(target);
                }
            }
        } else if insn.op == ebpf::CALL_REG {
            has_call_reg = true;
        }
    }
    let n_call = func_entries.len();

    // If program uses CALL_REG, scan LDDW / SBPF V2 MOV+HOR64 immediates, func_registry,
    // and VM-8-byte-aligned .rodata pointers into .text.
    let mut call_reg_targets = BTreeSet::new();
    let mut n_lddw = n_call;
    if has_call_reg {
        let text_end = text_vm_addr.saturating_add(text_bytes.len() as u64);
        let try_add = |addr: u64, set: &mut BTreeSet<usize>, cr: &mut BTreeSet<usize>| {
            if addr >= text_vm_addr && addr < text_end && ((addr - text_vm_addr) & 7) == 0 {
                let pc = ((addr - text_vm_addr) / 8) as usize;
                if pc < num_insns && insns[pc].is_some() {
                    set.insert(pc);
                    cr.insert(pc);
                }
            }
        };
        for &pc in snapshot.func_registry.values() {
            if pc < num_insns && insns[pc].is_some() {
                func_entries.insert(pc);
                call_reg_targets.insert(pc);
            }
        }
        if !version.disable_lddw() {
            for maybe in &insns {
                let Some(insn) = maybe else { continue };
                if insn.op == ebpf::LD_DW_IMM {
                    try_add(insn.imm as u64, &mut func_entries, &mut call_reg_targets);
                }
            }
        } else {
            // In SBPF V2+, LDDW is disabled and 64-bit .text addresses are materialized
            // via MOV32_IMM (or MOV64_IMM) + HOR64_IMM.
            let mut reg_lo: [Option<u64>; 11] = [None; 11];
            for maybe in &insns {
                let Some(insn) = maybe else { continue };
                let dst = insn.dst as usize;
                let src = insn.src as usize;
                match insn.op {
                    ebpf::MOV32_IMM if dst < 11 => {
                        reg_lo[dst] = Some((insn.imm as u32) as u64);
                    }
                    ebpf::MOV64_IMM if dst < 11 => {
                        reg_lo[dst] = Some(insn.imm as u64);
                    }
                    ebpf::MOV64_REG if dst < 11 && src < 11 => {
                        reg_lo[dst] = reg_lo[src];
                    }
                    ebpf::HOR64_IMM if dst < 11 => {
                        if let Some(lo) = reg_lo[dst] {
                            let val = lo | (((insn.imm as u32) as u64) << 32);
                            try_add(val, &mut func_entries, &mut call_reg_targets);
                            reg_lo[dst] = Some(val);
                        } else {
                            reg_lo[dst] = None;
                        }
                    }
                    ebpf::JA | ebpf::EXIT => {
                        reg_lo = [None; 11];
                    }
                    ebpf::CALL_IMM | ebpf::CALL_REG => {
                        for r in 0..=5 {
                            reg_lo[r] = None;
                        }
                    }
                    op if is_cond_jmp(op, version) || is_store_op(op, version).is_some() => {}
                    _ => {
                        if dst < 11 {
                            reg_lo[dst] = None;
                        }
                    }
                }
            }
        }
        n_lddw = func_entries.len();
        let ro = snapshot.ro_bytes.as_slice();
        let align_off = ((8 - (snapshot.ro_vm_start & 7)) & 7) as usize;
        if ro.len() > align_off {
            for chunk in ro[align_off..].chunks_exact(8) {
                let val = u64::from_le_bytes(chunk.try_into().unwrap());
                try_add(val, &mut func_entries, &mut call_reg_targets);
            }
        }
        if version.disable_lddw() {
            for &pc in &func_entries {
                call_reg_targets.insert(pc);
            }
        }
    }
    let n_ro = func_entries.len();

    let noreturn_fns = find_noreturn_functions(&func_entries, &insns, version, snapshot);

    let mut stats = LiftStats {
        sbpf_insns: total_insns,
        num_functions: func_entries.len(),
        ..Default::default()
    };

    let mut cfgs: BTreeMap<usize, FunctionCfg> = BTreeMap::new();
    let mut sum_bbs = 0usize;
    let mut max_fn_bbs = 0usize;
    for &fpc in &func_entries {
        let cfg = analyze_function(fpc, &insns, version, snapshot, &noreturn_fns);
        sum_bbs += cfg.block_starts.len();
        if cfg.block_starts.len() > max_fn_bbs {
            max_fn_bbs = cfg.block_starts.len();
        }
        if cfg.r10_escapes {
            stats.escaping_stack_funcs += 1;
        } else {
            stats.non_escaping_stack_funcs += 1;
        }
        cfgs.insert(fpc, cfg);
    }
    if std::env::var("CONDOR_DIAG").is_ok() {
        let mut unique_bbs = BTreeSet::new();
        for cfg in cfgs.values() {
            for &b in &cfg.block_starts {
                unique_bbs.insert(b);
            }
        }
        eprintln!(
            "[CONDOR DIAG] insns={} fns={} (reg={} +call={} +lddw={} +ro={} cr_tgts={} noret={}) unique_bbs={} sum_bbs={} dup_ratio={:.2}x max_fn_bbs={}",
            total_insns,
            cfgs.len(),
            n_reg,
            n_call - n_reg,
            n_lddw - n_call,
            n_ro - n_lddw,
            call_reg_targets.len(),
            noreturn_fns.len(),
            unique_bbs.len(),
            sum_bbs,
            sum_bbs as f64 / unique_bbs.len().max(1) as f64,
            max_fn_bbs,
        );
    }

    // Exact interprocedural backward liveness for multi-reg returns (r1..r5) and rare
    // extra inputs (r0, r6..r9), so 99.5%+ of functions use a pure 3-register return
    // `{ i64 r0, i64 cu, i32 ec }` and 9-arg `(ctx, r1..r5, r10, cu, depth)` signature!
    let cc_info = analyze_calling_conventions(
        &cfgs,
        &insns,
        version,
        snapshot,
        &func_entries,
        &call_reg_targets,
        &noreturn_fns,
    );

    // Collect pre-resolved syscalls into dense index table
    let mut syscall_index_by_key: HashMap<u32, u32> = HashMap::new();
    let mut syscalls: Vec<usize> = Vec::new();
    for maybe in &insns {
        let Some(insn) = maybe else { continue };
        if insn.op == ebpf::CALL_IMM {
            if let CallTarget::Syscall(key, addr, _) =
                resolve_call_imm(insn, version, snapshot, num_insns)
            {
                syscall_index_by_key.entry(key).or_insert_with(|| {
                    let idx = syscalls.len() as u32;
                    syscalls.push(addr);
                    idx
                });
            }
        }
    }

    let max_shards = std::env::var("CONDOR_SHARDS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            if super::config().async_compile {
                let workers = super::config().compile_threads.max(1);
                (avail / (workers * 2)).clamp(2, 6)
            } else {
                avail.min(24)
            }
        });
    let num_shards = if total_insns > 20_000 && cfgs.len() >= 16 && max_shards > 1 {
        (total_insns / 16_000).clamp(2, max_shards).min(cfgs.len())
    } else {
        1
    };
    let is_sharded = num_shards > 1;

    // Contiguous PC-order partitioning weighted by basic-block count so callers and their
    // nearby helper callees stay in the same shard (enabling intra-shard LLVM inlining and
    // preserving `.text` spatial locality) while keeping parallel opt/llc shards balanced.
    let mut shard_fns: Vec<Vec<usize>> = vec![Vec::new(); num_shards];
    if !is_sharded {
        shard_fns[0] = cfgs.keys().copied().collect();
    } else {
        let ordered: Vec<(usize, usize)> = cfgs
            .iter()
            .map(|(&fpc, cfg)| (fpc, cfg.block_starts.len().max(1)))
            .collect();
        let total_w: usize = ordered.iter().map(|&(_, w)| w).sum();
        let mut rem_w = total_w;
        let mut cur_shard = 0usize;
        let mut cur_w = 0usize;
        for (idx, &(fpc, w)) in ordered.iter().enumerate() {
            let rem_fns = ordered.len() - idx;
            let rem_shards = num_shards - cur_shard;
            if cur_shard + 1 < num_shards
                && !shard_fns[cur_shard].is_empty()
                && (rem_fns <= rem_shards - 1
                    || cur_w + w / 2 >= (rem_w + rem_shards - 1) / rem_shards)
            {
                rem_w = rem_w.saturating_sub(cur_w);
                cur_shard += 1;
                cur_w = 0;
            }
            shard_fns[cur_shard].push(fpc);
            cur_w += w;
        }
    }

    let has_arg10 = version.manual_stack_frame_bump();
    let mut llvm_ir_shards = Vec::with_capacity(num_shards);
    let mut tmp_counter: usize = 0;
    let fn_linkage = if is_sharded { "hidden" } else { "internal" };

    for (si, fns_in_shard) in shard_fns.iter().enumerate() {
        let is_primary = si == 0;
        let mut ir = String::with_capacity((total_insns * 90) / num_shards + 8192);
        emit_ir_preamble(
            &mut ir,
            snapshot,
            &func_entries,
            &cc_info,
            has_call_reg,
            is_primary,
            is_sharded,
        );
        if is_sharded {
            let owned: BTreeSet<usize> = fns_in_shard.iter().copied().collect();
            for &fpc in &func_entries {
                if !owned.contains(&fpc) {
                    let arg_mask = cc_info.live_args.get(&fpc).copied().unwrap_or(0);
                    let params = format_fn_decl_params(arg_mask, has_arg10);
                    let _ = writeln!(
                        ir,
                        "declare hidden fastcc %FnRet @sbpf_fn_{}({})",
                        fpc, params
                    );
                }
            }
            let _ = writeln!(ir);
        }
        for &fpc in fns_in_shard {
            let cfg = &cfgs[&fpc];
            emit_function(
                &mut ir,
                cfg,
                &insns,
                version,
                snapshot,
                &func_entries,
                &noreturn_fns,
                &cc_info,
                &syscall_index_by_key,
                fn_linkage,
                &mut stats,
                &mut tmp_counter,
                None,
            );
        }
        if is_primary {
            emit_entry_wrapper(
                &mut ir,
                entry_pc,
                &cc_info,
                has_arg10,
                &func_entries,
                has_call_reg,
            );
        }
        let _ = writeln!(ir, "\n!0 = !{{!\"branch_weights\", i32 1, i32 100000}}");
        let _ = writeln!(ir, "!1 = !{{!\"branch_weights\", i32 100000, i32 1}}");
        let _ = writeln!(ir, "!9 = distinct !{{!9, !\"condor_mem\"}}");
        let _ = writeln!(ir, "!100 = distinct !{{!100, !9, !\"ctx\"}}");
        let _ = writeln!(ir, "!101 = distinct !{{!101, !9, !\"ro\"}}");
        let _ = writeln!(ir, "!102 = distinct !{{!102, !9, !\"stk\"}}");
        let _ = writeln!(ir, "!103 = distinct !{{!103, !9, !\"heap\"}}");
        let _ = writeln!(ir, "!104 = distinct !{{!104, !9, !\"inp\"}}");
        let _ = writeln!(ir, "!105 = distinct !{{!105, !9, !\"other\"}}");
        let _ = writeln!(ir, "!10 = !{{!100}}");
        let _ = writeln!(ir, "!20 = !{{!101, !102, !103, !104, !105}}");
        let _ = writeln!(ir, "!30 = !{{}}");
        llvm_ir_shards.push(ir);
    }

    let llvm_ir = if llvm_ir_shards.len() == 1 {
        llvm_ir_shards[0].clone()
    } else {
        String::new()
    };

    let function_pcs: Vec<usize> = func_entries.iter().copied().collect();
    let func_index: HashMap<usize, usize> = function_pcs
        .iter()
        .enumerate()
        .map(|(i, &pc)| (pc, i))
        .collect();
    let ro_vm_start = snapshot.ro_vm_start;
    let ro_bytes = snapshot.ro_bytes.clone();
    let meta = LiftedMeta {
        version,
        text_vm_addr,
        ro_vm_start,
        ro_bytes,
        entry_pc,
        has_call_reg,
        insns,
        func_entries,
        func_index,
        noreturn_fns,
        cfgs,
        cc_info,
        syscall_index_by_key,
    };

    LiftedProgram {
        llvm_ir,
        llvm_ir_shards,
        stats,
        entry_pc,
        function_pcs,
        syscalls,
        meta,
    }
}

pub(crate) struct CallingConvInfo {
    /// Bitmask of `r1..r5` (`1 << r`) that callers may read after calling `fpc`.
    pub multi_ret: HashMap<usize, u8>,
    /// Bitmask of `r0, r6..r9` (`1 << r`) that `fpc` may read on entry before writing.
    pub extra_in: HashMap<usize, u16>,
    /// Bitmask of `r1..r5` (and `r10` when `has_arg10`) that `fpc` may read on entry before writing.
    pub live_args: HashMap<usize, u16>,
    /// Union of `multi_ret` required across all `CALL_REG` sites.
    pub call_reg_multi_ret: u8,
    /// Union of `extra_in` across `call_reg_targets`.
    pub any_extra_in: u16,
}

pub(crate) const EXTRA_IN_REGS: [u8; 5] = [0, 6, 7, 8, 9];
const EXTRA_IN_ALL_MASK: u16 = (1 << 0) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9);
const LIVE_ARGS_R1_R5_MASK: u16 = 0b0011_1110;

pub(crate) fn fn_param_regs(arg_mask: u16, has_arg10: bool) -> Vec<u8> {
    let mut regs = Vec::with_capacity(6);
    for r in 1u8..=5 {
        if (arg_mask & (1u16 << r)) != 0 {
            regs.push(r);
        }
    }
    if has_arg10 && (arg_mask & (1u16 << 10)) != 0 {
        regs.push(10);
    }
    regs
}

pub(crate) fn format_fn_decl_params(arg_mask: u16, has_arg10: bool) -> String {
    let mut s = String::from("ptr noalias nocapture, i64, i64");
    for _ in fn_param_regs(arg_mask, has_arg10) {
        s.push_str(", i64");
    }
    s
}

pub(crate) fn format_fn_def_params(arg_mask: u16, has_arg10: bool) -> String {
    let mut s = String::from("ptr noalias nocapture %ctx, i64 %cu_in, i64 %depth");
    for r in fn_param_regs(arg_mask, has_arg10) {
        let _ = write!(s, ", i64 %arg{}", r);
    }
    s
}

fn analyze_calling_conventions(
    cfgs: &BTreeMap<usize, FunctionCfg>,
    insns: &[Option<DecodedInsn>],
    version: SBPFVersion,
    snapshot: &ProgramSnapshot,
    func_entries: &BTreeSet<usize>,
    call_reg_targets: &BTreeSet<usize>,
    noreturn_fns: &BTreeSet<usize>,
) -> CallingConvInfo {
    let num_insns = insns.len();
    let has_arg10 = version.manual_stack_frame_bump();
    let live_arg_mask: u16 = if has_arg10 {
        LIVE_ARGS_R1_R5_MASK | (1u16 << 10)
    } else {
        LIVE_ARGS_R1_R5_MASK
    };
    let mut multi_ret: HashMap<usize, u8> = func_entries.iter().map(|&pc| (pc, 0u8)).collect();
    let mut extra_in: HashMap<usize, u16> = func_entries.iter().map(|&pc| (pc, 0u16)).collect();
    let mut live_args: HashMap<usize, u16> = func_entries.iter().map(|&pc| (pc, 0u16)).collect();
    let mut call_reg_multi_ret: u8 = 0;
    let mut any_extra_in: u16 = 0;

    // Pre-build block successor lists and instruction slices per function.
    struct FnBlocks {
        entry_pc: usize,
        blocks: Vec<usize>,
        succs: Vec<Vec<usize>>,
        ops: Vec<Vec<DecodedInsn>>,
    }
    let mut fn_blocks: Vec<FnBlocks> = Vec::with_capacity(cfgs.len());
    for (&fpc, cfg) in cfgs {
        let blocks: Vec<usize> = cfg.block_starts.iter().copied().collect();
        let idx_of: HashMap<usize, usize> =
            blocks.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let nb = blocks.len();
        let mut succs = vec![Vec::new(); nb];
        let mut ops = vec![Vec::new(); nb];
        for (bi, &start_pc) in blocks.iter().enumerate() {
            let next_start = blocks.get(bi + 1).copied().unwrap_or(usize::MAX);
            let mut pc = start_pc;
            while pc < num_insns {
                if pc != start_pc && pc >= next_start {
                    if let Some(&si) = idx_of.get(&pc) {
                        succs[bi].push(si);
                    }
                    break;
                }
                let Some(insn) = insns[pc] else { break };
                ops[bi].push(insn);
                let next_pc = pc + insn.slots;
                if insn.op == ebpf::EXIT {
                    break;
                }
                if insn.op == ebpf::CALL_IMM {
                    match resolve_call_imm(&insn, version, snapshot, num_insns) {
                        CallTarget::Syscall(_, _, true) => break,
                        CallTarget::Internal(t) if noreturn_fns.contains(&t) => break,
                        _ => {}
                    }
                }
                if insn.op == ebpf::JA {
                    let target = (pc as isize + 1 + insn.off as isize) as usize;
                    if let Some(&si) = idx_of.get(&target) {
                        succs[bi].push(si);
                    }
                    break;
                }
                if is_cond_jmp(insn.op, version) {
                    let target = (pc as isize + 1 + insn.off as isize) as usize;
                    if let Some(&si) = idx_of.get(&target) {
                        succs[bi].push(si);
                    }
                    if let Some(&si) = idx_of.get(&next_pc) {
                        succs[bi].push(si);
                    }
                    break;
                }
                pc = next_pc;
            }
        }
        fn_blocks.push(FnBlocks {
            entry_pc: fpc,
            blocks,
            succs,
            ops,
        });
    }

    // Iterate interprocedural backward liveness to fixed point (monotone bitmasks).
    loop {
        let mut changed = false;
        for fb in &fn_blocks {
            let nb = fb.blocks.len();
            let mut live_in = vec![0u16; nb];
            let mut live_out = vec![0u16; nb];
            let fn_ret_mask = 1u16 | (multi_ret[&fb.entry_pc] as u16);

            loop {
                let mut fn_changed = false;
                for bi in (0..nb).rev() {
                    let mut out_m = 0u16;
                    for &si in &fb.succs[bi] {
                        out_m |= live_in[si];
                    }
                    live_out[bi] = out_m;
                    let mut cur = out_m;
                    for insn in fb.ops[bi].iter().rev() {
                        if insn.op == ebpf::EXIT {
                            cur = fn_ret_mask;
                        } else if insn.op == ebpf::JA {
                            // no reg reads/writes
                        } else if is_cond_jmp(insn.op, version) {
                            cur |= 1u16 << insn.dst;
                            if (insn.op & ebpf::BPF_X) != 0 {
                                cur |= 1u16 << insn.src;
                            }
                        } else if is_load_op(insn.op, version).is_some() {
                            cur &= !(1u16 << insn.dst);
                            cur |= 1u16 << insn.src;
                        } else if let Some((_, is_reg)) = is_store_op(insn.op, version) {
                            cur |= 1u16 << insn.dst;
                            if is_reg {
                                cur |= 1u16 << insn.src;
                            }
                        } else if insn.op == ebpf::LD_DW_IMM
                            || insn.op == ebpf::MOV64_IMM
                            || insn.op == ebpf::MOV32_IMM
                        {
                            cur &= !(1u16 << insn.dst);
                        } else if insn.op == ebpf::MOV64_REG || insn.op == ebpf::MOV32_REG {
                            cur &= !(1u16 << insn.dst);
                            cur |= 1u16 << insn.src;
                        } else if insn.op == ebpf::CALL_IMM {
                            match resolve_call_imm(insn, version, snapshot, num_insns) {
                                CallTarget::Syscall(_, _, noreturn) => {
                                    if noreturn {
                                        cur = 0b0011_1110;
                                    } else {
                                        cur &= !1u16; // r0 written by syscall
                                        cur |= 0b0011_1110; // r1..r5 read
                                    }
                                }
                                CallTarget::Internal(tpc) => {
                                    let t_args = live_args
                                        .get(&tpc)
                                        .copied()
                                        .unwrap_or(live_arg_mask);
                                    let t_ex = extra_in.get(&tpc).copied().unwrap_or(0);
                                    if noreturn_fns.contains(&tpc) {
                                        cur = t_args | t_ex;
                                    } else {
                                        let need_ret = (cur & 0b0011_1110) as u8;
                                        if let Some(m) = multi_ret.get_mut(&tpc) {
                                            if (*m | need_ret) != *m {
                                                *m |= need_ret;
                                                changed = true;
                                            }
                                        }
                                        let t_ret =
                                            multi_ret.get(&tpc).copied().unwrap_or(0) as u16;
                                        cur &= !(1u16 | t_ret);
                                        cur |= t_args | t_ex;
                                    }
                                }
                                CallTarget::Unsupported => {}
                            }
                        } else if insn.op == ebpf::CALL_REG {
                            let need_ret = (cur & 0b0011_1110) as u8;
                            if (call_reg_multi_ret | need_ret) != call_reg_multi_ret {
                                call_reg_multi_ret |= need_ret;
                                for &tpc in call_reg_targets {
                                    if let Some(m) = multi_ret.get_mut(&tpc) {
                                        *m |= call_reg_multi_ret;
                                    }
                                }
                                changed = true;
                            }
                            let reg_idx = if version.callx_uses_src_reg() {
                                insn.src
                            } else if version.callx_uses_dst_reg() {
                                insn.dst
                            } else {
                                (insn.imm as u8) & 0x0f
                            };
                            cur &= !(1u16 | (call_reg_multi_ret as u16));
                            cur |= (1u16 << reg_idx) | live_arg_mask | any_extra_in;
                        } else {
                            // General ALU / PQR / Endianness: conservatively reads dst (and src if X)
                            cur |= 1u16 << insn.dst;
                            if (insn.op & ebpf::BPF_X) != 0 {
                                cur |= 1u16 << insn.src;
                            }
                        }
                    }
                    if cur != live_in[bi] {
                        live_in[bi] = cur;
                        fn_changed = true;
                    }
                }
                if !fn_changed {
                    break;
                }
            }

            if let Some(entry_bi) = fb.blocks.iter().position(|&p| p == fb.entry_pc) {
                let ex = live_in[entry_bi] & EXTRA_IN_ALL_MASK;
                let slot = extra_in.get_mut(&fb.entry_pc).unwrap();
                if (*slot | ex) != *slot {
                    *slot |= ex;
                    if call_reg_targets.contains(&fb.entry_pc) {
                        any_extra_in |= ex;
                    }
                    changed = true;
                }
                let la = live_in[entry_bi] & live_arg_mask;
                let la_slot = live_args.get_mut(&fb.entry_pc).unwrap();
                if (*la_slot | la) != *la_slot {
                    *la_slot |= la;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    CallingConvInfo {
        multi_ret,
        extra_in,
        live_args,
        call_reg_multi_ret,
        any_extra_in,
    }
}

/// Shared `%CondorCtx` LLVM IR type definition (used by both Condor Tier 1 & Peregrine Tier 2).
/// Field 0 is `[5 x %CondorRegion]` (`0..160`, keeping rodata/stack/heap within x86-64 `disp8`),
/// fields 1..4 share CL2 with `regions[4]`, fields 5..8 are syscall scalars, fields 9..13 are
/// cold function/table pointers, and fields 14..15 are `ret_regs`/`extra_in`.
pub(crate) fn emit_condor_ctx_type_ir(ir: &mut String) {
    let _ = writeln!(
        ir,
        "%CondorCtx = type {{ [{} x %CondorRegion], ptr, i64, i64, i64, ptr, i64, ptr, i64, ptr, ptr, ptr, ptr, ptr, [5 x i64], [5 x i64] }}",
        CONDOR_MAX_REGIONS
    );
}

/// Shared LLVM IR miss helpers that probe `MemoryMapping::cache` (16 sets x 4 ways, 8 KiB chunks)
/// directly inline before falling back to the Rust slow-path trampoline.
/// - Early-exits to `%slow` when an empty way (`eln == 0`) is encountered (since `MappingCache`
///   fills sets strictly front-to-back `0..3`), avoiding touching the 2nd cache line on cold maps.
/// - On a bucket-4 (`(vaddr >> 32) == 4`) cache hit, updates `ctx.regions[4]` as an MRU account
///   cache so subsequent loads/stores to the same account hit inline with zero calls/probes.
pub(crate) fn emit_cache_probe_miss_helpers(ir: &mut String) {
    use crate::memory_region::{CacheEntryLayout, MemoryMapping};

    let sets_off = MemoryMapping::CACHE_SETS_OFFSET;
    let set_shift = MemoryMapping::CACHE_SET_SHIFT;
    let set_mask = MemoryMapping::CACHE_SETS - 1;
    let ways = MemoryMapping::CACHE_WAYS;
    let entry_size = CacheEntryLayout::SIZE;
    let set_bytes = ways * entry_size;
    let off_vm = CacheEntryLayout::VM_ADDR;
    let off_len = CacheEntryLayout::LEN;
    let off_host = CacheEntryLayout::HOST;
    let off_wr = CacheEntryLayout::WRITABLE;

    // Load miss helpers: probe up to 4 ways of MemoryMapping::cache inline with early-empty exit
    // and dynamic MRU `ctx.regions[4]` update on bucket-4 hits!
    for (w, lty) in [(1u8, "i8"), (2, "i16"), (4, "i32"), (8, "i64")] {
        let _ = writeln!(
            ir,
            "define internal fastcc {{ i64, i32 }} @condor_load_miss_{}(ptr noalias nocapture %ctx, i64 %vaddr, i64 %cu_rem) noinline {{",
            w
        );
        let _ = writeln!(ir, "entry:");
        let _ = writeln!(ir, "  %p_mem = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 1");
        let _ = writeln!(ir, "  %mem = load ptr, ptr %p_mem, align 8");
        let _ = writeln!(ir, "  %sh = lshr i64 %vaddr, {}", set_shift);
        let _ = writeln!(ir, "  %sidx = and i64 %sh, {}", set_mask);
        let _ = writeln!(ir, "  %soff = mul nuw nsw i64 %sidx, {}", set_bytes);
        let _ = writeln!(ir, "  %cbase = getelementptr inbounds i8, ptr %mem, i64 {}", sets_off);
        let _ = writeln!(ir, "  %setp = getelementptr inbounds i8, ptr %cbase, i64 %soff");
        let _ = writeln!(ir, "  br label %way_0");
        for way in 0..ways {
            let miss_lbl = if way + 1 < ways {
                format!("chk_empty_{}", way)
            } else {
                "slow".to_string()
            };
            let hit_lbl = format!("hit_{}", way);
            let ld_lbl = if w > 1 {
                format!("ld_{}", way)
            } else {
                hit_lbl.clone()
            };
            let eoff = way * entry_size;
            let _ = writeln!(ir, "way_{}:", way);
            let _ = writeln!(ir, "  %ep_{} = getelementptr inbounds i8, ptr %setp, i64 {}", way, eoff);
            let _ = writeln!(ir, "  %pvm_{} = getelementptr inbounds i8, ptr %ep_{}, i64 {}", way, way, off_vm);
            let _ = writeln!(ir, "  %evm_{} = load i64, ptr %pvm_{}, align 8", way, way);
            let _ = writeln!(ir, "  %pln_{} = getelementptr inbounds i8, ptr %ep_{}, i64 {}", way, way, off_len);
            let _ = writeln!(ir, "  %eln_{} = load i64, ptr %pln_{}, align 8", way, way);
            let _ = writeln!(ir, "  %off_{} = sub i64 %vaddr, %evm_{}", way, way);
            let _ = writeln!(ir, "  %in_{} = icmp ult i64 %off_{}, %eln_{}", way, way, way);
            let _ = writeln!(ir, "  br i1 %in_{}, label %{}, label %{}, !prof !1", way, hit_lbl, miss_lbl);
            if way + 1 < ways {
                let _ = writeln!(ir, "{}:", miss_lbl);
                let _ = writeln!(ir, "  %emp_{} = icmp eq i64 %eln_{}, 0", way, way);
                let _ = writeln!(ir, "  br i1 %emp_{}, label %slow, label %way_{}", way, way + 1);
            }
            let _ = writeln!(ir, "{}:", hit_lbl);
            if w > 1 {
                // Cached entries satisfy eln <= isize::MAX so off + (w - 1) cannot overflow.
                let _ = writeln!(ir, "  %end_{} = add i64 %off_{}, {}", way, way, (w - 1) as u64);
                let _ = writeln!(ir, "  %ok_{} = icmp ult i64 %end_{}, %eln_{}", way, way, way);
                let _ = writeln!(ir, "  br i1 %ok_{}, label %{}, label %slow, !prof !1", way, ld_lbl);
                let _ = writeln!(ir, "{}:", ld_lbl);
            }
            let _ = writeln!(ir, "  %pha_{} = getelementptr inbounds i8, ptr %ep_{}, i64 {}", way, way, off_host);
            let _ = writeln!(ir, "  %ha_{} = load ptr, ptr %pha_{}, align 8", way, way);
            let _ = writeln!(ir, "  %hp_{} = getelementptr i8, ptr %ha_{}, i64 %off_{}", way, way, way);
            let _ = writeln!(ir, "  %v_{} = load {}, ptr %hp_{}, align 1", way, lty, way);
            if w == 8 {
                let _ = writeln!(ir, "  %r_{} = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %v_{}, 0", way, way);
                let _ = writeln!(ir, "  ret {{ i64, i32 }} %r_{}", way);
            } else {
                let _ = writeln!(ir, "  %ve_{} = zext {} %v_{} to i64", way, lty, way);
                let _ = writeln!(ir, "  %r_{} = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %ve_{}, 0", way, way);
                let _ = writeln!(ir, "  ret {{ i64, i32 }} %r_{}", way);
            }
        }
        let _ = writeln!(ir, "slow:");
        let _ = writeln!(ir, "  %p_fn = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 9");
        let _ = writeln!(ir, "  %fn = load ptr, ptr %p_fn, align 8");
        let _ = writeln!(ir, "  %sr = call {{ i64, i64 }} %fn(ptr %ctx, i64 %vaddr, i64 {}, i64 %cu_rem)", w);
        let _ = writeln!(ir, "  %sv = extractvalue {{ i64, i64 }} %sr, 0");
        let _ = writeln!(ir, "  %src64 = extractvalue {{ i64, i64 }} %sr, 1");
        let _ = writeln!(ir, "  %src = trunc i64 %src64 to i32");
        let _ = writeln!(ir, "  %s1 = insertvalue {{ i64, i32 }} poison, i64 %sv, 0");
        let _ = writeln!(ir, "  %s2 = insertvalue {{ i64, i32 }} %s1, i32 %src, 1");
        let _ = writeln!(ir, "  ret {{ i64, i32 }} %s2");
        let _ = writeln!(ir, "}}\n");
    }

    // Store miss helpers: OOM-safe entry, early-empty exit, and dynamic MRU `ctx.regions[4]` update!
    for (w, sty) in [(1u8, "i8"), (2, "i16"), (4, "i32"), (8, "i64")] {
        let _ = writeln!(
            ir,
            "define internal fastcc i32 @condor_store_miss_{}(ptr noalias nocapture %ctx, i64 %vaddr, i64 %val, i64 %cu_rem) noinline {{",
            w
        );
        let _ = writeln!(ir, "entry:");
        let _ = writeln!(ir, "  %oom = icmp slt i64 %cu_rem, 0");
        let _ = writeln!(ir, "  br i1 %oom, label %ret_oom, label %probe, !prof !0");
        let _ = writeln!(ir, "ret_oom:");
        let _ = writeln!(ir, "  ret i32 {}", EXIT_EXCEEDED_MAX_INSNS);
        let _ = writeln!(ir, "probe:");
        let _ = writeln!(ir, "  %p_mem = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 1");
        let _ = writeln!(ir, "  %mem = load ptr, ptr %p_mem, align 8");
        let _ = writeln!(ir, "  %sh = lshr i64 %vaddr, {}", set_shift);
        let _ = writeln!(ir, "  %sidx = and i64 %sh, {}", set_mask);
        let _ = writeln!(ir, "  %soff = mul nuw nsw i64 %sidx, {}", set_bytes);
        let _ = writeln!(ir, "  %cbase = getelementptr inbounds i8, ptr %mem, i64 {}", sets_off);
        let _ = writeln!(ir, "  %setp = getelementptr inbounds i8, ptr %cbase, i64 %soff");
        let _ = writeln!(ir, "  br label %way_0");
        for way in 0..ways {
            let miss_lbl = if way + 1 < ways {
                format!("chk_empty_{}", way)
            } else {
                "slow".to_string()
            };
            let hit_lbl = format!("hit_{}", way);
            let eoff = way * entry_size;
            let _ = writeln!(ir, "way_{}:", way);
            let _ = writeln!(ir, "  %ep_{} = getelementptr inbounds i8, ptr %setp, i64 {}", way, eoff);
            let _ = writeln!(ir, "  %pvm_{} = getelementptr inbounds i8, ptr %ep_{}, i64 {}", way, way, off_vm);
            let _ = writeln!(ir, "  %evm_{} = load i64, ptr %pvm_{}, align 8", way, way);
            let _ = writeln!(ir, "  %pln_{} = getelementptr inbounds i8, ptr %ep_{}, i64 {}", way, way, off_len);
            let _ = writeln!(ir, "  %eln_{} = load i64, ptr %pln_{}, align 8", way, way);
            let _ = writeln!(ir, "  %off_{} = sub i64 %vaddr, %evm_{}", way, way);
            let _ = writeln!(ir, "  %in_{} = icmp ult i64 %off_{}, %eln_{}", way, way, way);
            let _ = writeln!(ir, "  br i1 %in_{}, label %{}, label %{}, !prof !1", way, hit_lbl, miss_lbl);
            if way + 1 < ways {
                let _ = writeln!(ir, "{}:", miss_lbl);
                let _ = writeln!(ir, "  %emp_{} = icmp eq i64 %eln_{}, 0", way, way);
                let _ = writeln!(ir, "  br i1 %emp_{}, label %slow, label %way_{}", way, way + 1);
            }
            let _ = writeln!(ir, "{}:", hit_lbl);
            let _ = writeln!(ir, "  %pwr_{} = getelementptr inbounds i8, ptr %ep_{}, i64 {}", way, way, off_wr);
            let _ = writeln!(ir, "  %wr_{} = load i8, ptr %pwr_{}, align 1", way, way);
            let _ = writeln!(ir, "  %isw_{} = icmp ne i8 %wr_{}, 0", way, way);
            if w > 1 {
                let _ = writeln!(ir, "  %end_{} = add i64 %off_{}, {}", way, way, (w - 1) as u64);
                let _ = writeln!(ir, "  %bok_{} = icmp ult i64 %end_{}, %eln_{}", way, way, way);
                let _ = writeln!(ir, "  %ok_{} = and i1 %isw_{}, %bok_{}", way, way, way);
            } else {
                let _ = writeln!(ir, "  %ok_{} = select i1 %isw_{}, i1 true, i1 false", way, way);
            }
            let _ = writeln!(ir, "  br i1 %ok_{}, label %st_{}, label %slow, !prof !1", way, way);
            let _ = writeln!(ir, "st_{}:", way);
            let _ = writeln!(ir, "  %pha_{} = getelementptr inbounds i8, ptr %ep_{}, i64 {}", way, way, off_host);
            let _ = writeln!(ir, "  %ha_{} = load ptr, ptr %pha_{}, align 8", way, way);
            let _ = writeln!(ir, "  %hp_{} = getelementptr i8, ptr %ha_{}, i64 %off_{}", way, way, way);
            if w == 8 {
                let _ = writeln!(ir, "  store i64 %val, ptr %hp_{}, align 1", way);
            } else {
                let _ = writeln!(ir, "  %vt_{} = trunc i64 %val to {}", way, sty);
                let _ = writeln!(ir, "  store {} %vt_{}, ptr %hp_{}, align 1", sty, way, way);
            }
            let _ = writeln!(ir, "  ret i32 0");
        }
        let _ = writeln!(ir, "slow:");
        let _ = writeln!(ir, "  %p_fn = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 10");
        let _ = writeln!(ir, "  %fn = load ptr, ptr %p_fn, align 8");
        let _ = writeln!(ir, "  %rc = tail call i32 %fn(ptr %ctx, i64 %vaddr, i64 %val, i64 {}, i64 %cu_rem)", w);
        let _ = writeln!(ir, "  ret i32 %rc");
        let _ = writeln!(ir, "}}\n");
    }
}

/// Shared LLVM IR direct syscall helper: calls `BuiltinFunction<C>` directly in 6 SysV64
/// registers (`encrypted_vm, r1, r2, r3, r4, r5`), updating `EbpfVm` meter fields and checking
/// `MemoryMapping::generation()` inline — zero Rust trampoline overhead on the hot path!
pub(crate) fn emit_direct_syscall_helper(ir: &mut String) {
    type DummyVm = EbpfVm<'static, crate::static_analysis::DummyContextObject>;
    let off_prev_meter = std::mem::offset_of!(DummyVm, previous_instruction_meter);
    let off_due_insn = std::mem::offset_of!(DummyVm, due_insn_count);
    let off_prog_res = std::mem::offset_of!(DummyVm, program_result);
    let off_prog_res_ok = off_prog_res + 8;
    let off_mem_gen = crate::memory_region::MemoryMapping::GENERATION_OFFSET;

    let _ = writeln!(
        ir,
        "define internal fastcc {{ i64, i64, i32 }} @condor_syscall(ptr noalias nocapture %ctx, i32 %idx, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5, i64 %cu_rem) noinline {{"
    );
    let _ = writeln!(ir, "entry:");
    let _ = writeln!(ir, "  %oom = icmp slt i64 %cu_rem, 0");
    let _ = writeln!(ir, "  br i1 %oom, label %ret_oom, label %lookup, !prof !0");
    let _ = writeln!(ir, "ret_oom:");
    let _ = writeln!(
        ir,
        "  ret {{ i64, i64, i32 }} {{ i64 0, i64 -1, i32 {} }}",
        EXIT_EXCEEDED_MAX_INSNS
    );
    let _ = writeln!(ir, "lookup:");
    let _ = writeln!(ir, "  %p_stbl = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 7");
    let _ = writeln!(ir, "  %stbl = load ptr, ptr %p_stbl, align 8");
    let _ = writeln!(ir, "  %idx64 = zext i32 %idx to i64");
    let _ = writeln!(ir, "  %p_fn = getelementptr inbounds i64, ptr %stbl, i64 %idx64");
    let _ = writeln!(ir, "  %fn_i = load i64, ptr %p_fn, align 8");
    let _ = writeln!(ir, "  %is_null = icmp eq i64 %fn_i, 0");
    let _ = writeln!(ir, "  br i1 %is_null, label %ret_unsup, label %do_call, !prof !0");
    let _ = writeln!(ir, "ret_unsup:");
    let _ = writeln!(
        ir,
        "  %u1 = insertvalue {{ i64, i64, i32 }} {{ i64 0, i64 0, i32 {} }}, i64 %cu_rem, 1",
        EXIT_UNSUPPORTED_INSN
    );
    let _ = writeln!(ir, "  ret {{ i64, i64, i32 }} %u1");
    let _ = writeln!(ir, "do_call:");
    let _ = writeln!(ir, "  %p_vm = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 5");
    let _ = writeln!(ir, "  %vm = load ptr, ptr %p_vm, align 8");
    let _ = writeln!(ir, "  %p_prev = getelementptr inbounds i8, ptr %vm, i64 {}", off_prev_meter);
    let _ = writeln!(ir, "  %prev = load i64, ptr %p_prev, align 8");
    let _ = writeln!(ir, "  %due = call i64 @llvm.usub.sat.i64(i64 %prev, i64 %cu_rem)");
    let _ = writeln!(ir, "  %p_due = getelementptr inbounds i8, ptr %vm, i64 {}", off_due_insn);
    let _ = writeln!(ir, "  store i64 %due, ptr %p_due, align 8");
    let _ = writeln!(ir, "  %p_evm = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 6");
    let _ = writeln!(ir, "  %evm = load i64, ptr %p_evm, align 8");
    let _ = writeln!(ir, "  %fn = inttoptr i64 %fn_i to ptr");
    let _ = writeln!(ir, "  call void %fn(i64 %evm, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5)");
    let _ = writeln!(ir, "  store i64 0, ptr %p_due, align 8");
    let _ = writeln!(ir, "  %cu_after = load i64, ptr %p_prev, align 8");
    let _ = writeln!(ir, "  %p_mem = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 1");
    let _ = writeln!(ir, "  %mem = load ptr, ptr %p_mem, align 8");
    let _ = writeln!(ir, "  %p_mgen = getelementptr inbounds i8, ptr %mem, i64 {}", off_mem_gen);
    let _ = writeln!(ir, "  %new_gen = load i64, ptr %p_mgen, align 8");
    let _ = writeln!(ir, "  %p_cgen = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 8");
    let _ = writeln!(ir, "  %old_gen = load i64, ptr %p_cgen, align 8");
    let _ = writeln!(ir, "  %gen_chg = icmp ne i64 %new_gen, %old_gen");
    let _ = writeln!(ir, "  br i1 %gen_chg, label %do_resync, label %check_res, !prof !0");
    let _ = writeln!(ir, "do_resync:");
    let _ = writeln!(ir, "  %p_rs = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 11");
    let _ = writeln!(ir, "  %rs_fn = load ptr, ptr %p_rs, align 8");
    let _ = writeln!(ir, "  call void %rs_fn(ptr %ctx) cold");
    let _ = writeln!(ir, "  br label %check_res");
    let _ = writeln!(ir, "check_res:");
    let _ = writeln!(ir, "  %p_pr = getelementptr inbounds i8, ptr %vm, i64 {}", off_prog_res);
    let _ = writeln!(ir, "  %disc = load i64, ptr %p_pr, align 8");
    let _ = writeln!(ir, "  %is_err = icmp ne i64 %disc, 0");
    let _ = writeln!(ir, "  br i1 %is_err, label %ret_err, label %ret_ok, !prof !0");
    let _ = writeln!(ir, "ret_ok:");
    let _ = writeln!(ir, "  %p_ok = getelementptr inbounds i8, ptr %vm, i64 {}", off_prog_res_ok);
    let _ = writeln!(ir, "  %r0 = load i64, ptr %p_ok, align 8");
    let _ = writeln!(ir, "  %v1 = insertvalue {{ i64, i64, i32 }} poison, i64 %r0, 0");
    let _ = writeln!(ir, "  %v2 = insertvalue {{ i64, i64, i32 }} %v1, i64 %cu_after, 1");
    let _ = writeln!(ir, "  %v3 = insertvalue {{ i64, i64, i32 }} %v2, i32 {}, 2", EXIT_OK);
    let _ = writeln!(ir, "  ret {{ i64, i64, i32 }} %v3");
    let _ = writeln!(ir, "ret_err:");
    let _ = writeln!(
        ir,
        "  %e1 = insertvalue {{ i64, i64, i32 }} {{ i64 0, i64 0, i32 {} }}, i64 %cu_after, 1",
        EXIT_PROGRAM_RESULT
    );
    let _ = writeln!(ir, "  ret {{ i64, i64, i32 }} %e1");
    let _ = writeln!(ir, "}}\n");
}

fn emit_ir_preamble(
    ir: &mut String,
    snapshot: &ProgramSnapshot,
    func_entries: &BTreeSet<usize>,
    cc_info: &CallingConvInfo,
    has_call_reg: bool,
    is_primary: bool,
    is_sharded: bool,
) {
    let text_vm_addr = snapshot.text_vm_addr;
    let version = snapshot.version;
    let _config = &snapshot.config;
    let has_arg10 = version.manual_stack_frame_bump();
    // In solana-sbpf 0.32.0, stack frame gaps have been removed across all SBPF versions.
    let has_v0_stack_gaps = false;
    let mode = mmu_mode();
    let mmu_attr = match mode {
        MmuMode::FastccNoinline => "noinline",
        MmuMode::Auto => "",
        MmuMode::InlineHint => "inlinehint",
        MmuMode::AlwaysInline => "alwaysinline",
    };

    let _ = writeln!(ir, "; ModuleID = 'condor_sbpf'");
    let _ = writeln!(
        ir,
        "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
    );
    let _ = writeln!(ir, "target triple = \"x86_64-unknown-linux-gnu\"\n");

    let _ = writeln!(ir, "%CondorRegion = type {{ i64, i64, i64, ptr }}");
    emit_condor_ctx_type_ir(ir);
    let _ = writeln!(ir, "%FnRet = type {{ i64, i64, i32 }}\n");

    let _ = writeln!(ir, "declare i16 @llvm.bswap.i16(i16)");
    let _ = writeln!(ir, "declare i32 @llvm.bswap.i32(i32)");
    let _ = writeln!(ir, "declare i64 @llvm.bswap.i64(i64)");
    let _ = writeln!(ir, "declare i64 @llvm.usub.sat.i64(i64, i64)");
    let _ = writeln!(ir, "declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)");
    let _ = writeln!(ir, "declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)\n");

    emit_cache_probe_miss_helpers(ir);

    // Compact fast-path load helpers for widths 1, 2, 4, 8
    for (w, lty) in [(1u8, "i8"), (2, "i16"), (4, "i32"), (8, "i64")] {
        let _ = writeln!(
            ir,
            "define internal fastcc {{ i64, i32 }} @condor_load_{}(ptr noalias nocapture %ctx, i64 %vaddr, i64 %cu_rem) {} {{",
            w, mmu_attr
        );
        let _ = writeln!(ir, "entry:");
        let _ = writeln!(ir, "  %ridx = lshr i64 %vaddr, 32");
        if has_v0_stack_gaps {
            let _ = writeln!(ir, "  %is_stk = icmp eq i64 %ridx, 2");
            let _ = writeln!(ir, "  br i1 %is_stk, label %v0_stk, label %check_idx");
            let _ = writeln!(ir, "v0_stk:");
            let _ = writeln!(ir, "  %soff = and i64 %vaddr, 4294967295");
            let _ = writeln!(ir, "  %sf = and i64 %soff, 8191");
            let _ = writeln!(ir, "  %ngap = icmp ule i64 %sf, {}", 4096u64 - (w as u64));
            let _ = writeln!(ir, "  %sp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 2");
            let _ = writeln!(ir, "  %p_slr = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 1");
            let _ = writeln!(ir, "  %slr = load i64, ptr %p_slr, align 8");
            let _ = writeln!(ir, "  %slr2 = shl i64 %slr, 1");
            let _ = writeln!(ir, "  %slok = icmp ult i64 %soff, %slr2");
            let _ = writeln!(ir, "  %sok = and i1 %ngap, %slok");
            let _ = writeln!(ir, "  br i1 %sok, label %v0_stk_hit, label %miss, !prof !1");
            let _ = writeln!(ir, "v0_stk_hit:");
            let _ = writeln!(ir, "  %shi = lshr i64 %soff, 1");
            let _ = writeln!(ir, "  %shim = and i64 %shi, -4096");
            let _ = writeln!(ir, "  %goff = or i64 %shim, %sf");
            let _ = writeln!(ir, "  %p_sha = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 3");
            let _ = writeln!(ir, "  %sha = load ptr, ptr %p_sha, align 8, !alias.scope !10, !noalias !20");
            let _ = writeln!(ir, "  %shptr = getelementptr i8, ptr %sha, i64 %goff");
            let _ = writeln!(ir, "  %sv_raw = load {}, ptr %shptr, align 1, !noalias !10", lty);
            if w == 8 {
                let _ = writeln!(ir, "  %sret1 = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %sv_raw, 0");
                let _ = writeln!(ir, "  ret {{ i64, i32 }} %sret1");
            } else {
                let _ = writeln!(ir, "  %sv_ext = zext {} %sv_raw to i64", lty);
                let _ = writeln!(ir, "  %sret1 = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %sv_ext, 0");
                let _ = writeln!(ir, "  ret {{ i64, i32 }} %sret1");
            }
            let _ = writeln!(ir, "check_idx:");
        }
        let _ = writeln!(ir, "  %ridx_ok = icmp ult i64 %ridx, {}", CONDOR_MAX_REGIONS);
        let _ = writeln!(ir, "  br i1 %ridx_ok, label %check_reg, label %miss, !prof !1");
        let _ = writeln!(ir, "check_reg:");
        let _ = writeln!(ir, "  %rp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 %ridx");
        let _ = writeln!(ir, "  %vs = load i64, ptr %rp, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %p_lr = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 1");
        let _ = writeln!(ir, "  %lr = load i64, ptr %p_lr, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %off = sub i64 %vaddr, %vs");
        if w == 1 {
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lr");
        } else {
            let _ = writeln!(ir, "  %lim = call i64 @llvm.usub.sat.i64(i64 %lr, i64 {})", w - 1);
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lim");
        }
        let _ = writeln!(ir, "  br i1 %ok, label %reg_hit, label %miss, !prof !1");
        let _ = writeln!(ir, "reg_hit:");
        let _ = writeln!(ir, "  %p_ha = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 3");
        let _ = writeln!(ir, "  %ha = load ptr, ptr %p_ha, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %hptr = getelementptr i8, ptr %ha, i64 %off");
        let _ = writeln!(ir, "  %v_raw = load {}, ptr %hptr, align 1, !noalias !10", lty);
        if w == 8 {
            let _ = writeln!(ir, "  %ret1 = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %v_raw, 0");
            let _ = writeln!(ir, "  ret {{ i64, i32 }} %ret1");
        } else {
            let _ = writeln!(ir, "  %v_ext = zext {} %v_raw to i64", lty);
            let _ = writeln!(ir, "  %ret1 = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %v_ext, 0");
            let _ = writeln!(ir, "  ret {{ i64, i32 }} %ret1");
        }
        let _ = writeln!(ir, "miss:");
        let _ = writeln!(ir, "  %mres = tail call fastcc {{ i64, i32 }} @condor_load_miss_{}(ptr %ctx, i64 %vaddr, i64 %cu_rem)", w);
        let _ = writeln!(ir, "  ret {{ i64, i32 }} %mres");
        let _ = writeln!(ir, "}}\n");
    }

    // Compact fast-path store helpers for widths 1, 2, 4, 8 (with pre-store CU check!)
    for (w, sty) in [(1u8, "i8"), (2, "i16"), (4, "i32"), (8, "i64")] {
        let _ = writeln!(
            ir,
            "define internal fastcc i32 @condor_store_{}(ptr noalias nocapture %ctx, i64 %vaddr, i64 %val, i64 %cu_rem) {} {{",
            w, mmu_attr
        );
        let _ = writeln!(ir, "entry:");
        let _ = writeln!(ir, "  %oom = icmp slt i64 %cu_rem, 0");
        let _ = writeln!(ir, "  br i1 %oom, label %ret_oom, label %check_idx, !prof !0");
        let _ = writeln!(ir, "ret_oom:");
        let _ = writeln!(ir, "  ret i32 {}", EXIT_EXCEEDED_MAX_INSNS);
        let _ = writeln!(ir, "check_idx:");
        let _ = writeln!(ir, "  %ridx = lshr i64 %vaddr, 32");
        if has_v0_stack_gaps {
            let _ = writeln!(ir, "  %is_stk = icmp eq i64 %ridx, 2");
            let _ = writeln!(ir, "  br i1 %is_stk, label %v0_stk, label %check_idx2");
            let _ = writeln!(ir, "v0_stk:");
            let _ = writeln!(ir, "  %soff = and i64 %vaddr, 4294967295");
            let _ = writeln!(ir, "  %sf = and i64 %soff, 8191");
            let _ = writeln!(ir, "  %ngap = icmp ule i64 %sf, {}", 4096u64 - (w as u64));
            let _ = writeln!(ir, "  %sp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 2");
            let _ = writeln!(ir, "  %p_slw = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 2");
            let _ = writeln!(ir, "  %slw = load i64, ptr %p_slw, align 8");
            let _ = writeln!(ir, "  %slw2 = shl i64 %slw, 1");
            let _ = writeln!(ir, "  %slok = icmp ult i64 %soff, %slw2");
            let _ = writeln!(ir, "  %sok = and i1 %ngap, %slok");
            let _ = writeln!(ir, "  br i1 %sok, label %v0_stk_hit, label %miss, !prof !1");
            let _ = writeln!(ir, "v0_stk_hit:");
            let _ = writeln!(ir, "  %shi = lshr i64 %soff, 1");
            let _ = writeln!(ir, "  %shim = and i64 %shi, -4096");
            let _ = writeln!(ir, "  %goff = or i64 %shim, %sf");
            let _ = writeln!(ir, "  %p_sha = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 3");
            let _ = writeln!(ir, "  %sha = load ptr, ptr %p_sha, align 8, !alias.scope !10, !noalias !20");
            let _ = writeln!(ir, "  %shptr = getelementptr i8, ptr %sha, i64 %goff");
            if w == 8 {
                let _ = writeln!(ir, "  store i64 %val, ptr %shptr, align 1, !noalias !10");
            } else {
                let _ = writeln!(ir, "  %svt = trunc i64 %val to {}", sty);
                let _ = writeln!(ir, "  store {} %svt, ptr %shptr, align 1, !noalias !10", sty);
            }
            let _ = writeln!(ir, "  ret i32 0");
            let _ = writeln!(ir, "check_idx2:");
        }
        let _ = writeln!(ir, "  %ridx_ok = icmp ult i64 %ridx, {}", CONDOR_MAX_REGIONS);
        let _ = writeln!(ir, "  br i1 %ridx_ok, label %check_reg, label %miss, !prof !1");
        let _ = writeln!(ir, "check_reg:");
        let _ = writeln!(ir, "  %rp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 %ridx");
        let _ = writeln!(ir, "  %vs = load i64, ptr %rp, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %p_lw = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 2");
        let _ = writeln!(ir, "  %lw = load i64, ptr %p_lw, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %off = sub i64 %vaddr, %vs");
        if w == 1 {
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lw");
        } else {
            let _ = writeln!(ir, "  %lim = call i64 @llvm.usub.sat.i64(i64 %lw, i64 {})", w - 1);
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lim");
        }
        let _ = writeln!(ir, "  br i1 %ok, label %reg_hit, label %miss, !prof !1");
        let _ = writeln!(ir, "reg_hit:");
        let _ = writeln!(ir, "  %p_ha = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 3");
        let _ = writeln!(ir, "  %ha = load ptr, ptr %p_ha, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %hptr = getelementptr i8, ptr %ha, i64 %off");
        if w == 8 {
            let _ = writeln!(ir, "  store i64 %val, ptr %hptr, align 1, !noalias !10");
        } else {
            let _ = writeln!(ir, "  %vt = trunc i64 %val to {}", sty);
            let _ = writeln!(ir, "  store {} %vt, ptr %hptr, align 1, !noalias !10", sty);
        }
        let _ = writeln!(ir, "  ret i32 0");
        let _ = writeln!(ir, "miss:");
        let _ = writeln!(ir, "  %mrc = tail call fastcc i32 @condor_store_miss_{}(ptr %ctx, i64 %vaddr, i64 %val, i64 %cu_rem)", w);
        let _ = writeln!(ir, "  ret i32 %mrc");
        let _ = writeln!(ir, "}}\n");
    }

    emit_direct_syscall_helper(ir);

    if has_call_reg {
        let cr_sig = if has_arg10 {
            "ptr noalias nocapture %ctx, i64 %target_vm_addr, i64 %cu_rem, i64 %depth, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5, i64 %r10"
        } else {
            "ptr noalias nocapture %ctx, i64 %target_vm_addr, i64 %cu_rem, i64 %depth, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5"
        };
        let cr_decl = if has_arg10 {
            "ptr noalias nocapture, i64, i64, i64, i64, i64, i64, i64, i64, i64"
        } else {
            "ptr noalias nocapture, i64, i64, i64, i64, i64, i64, i64, i64"
        };
        if is_primary {
            let linkage = if is_sharded { "hidden" } else { "internal" };
            let _ = writeln!(
                ir,
                "define {} fastcc %FnRet @condor_call_reg({}) noinline {{",
                linkage, cr_sig
            );
            let _ = writeln!(ir, "entry:");
            let _ = writeln!(ir, "  %rel = sub i64 %target_vm_addr, {}", text_vm_addr);
            let _ = writeln!(ir, "  %pc = lshr i64 %rel, 3");
            let _ = writeln!(ir, "  switch i64 %pc, label %bad [");
            for &fpc in func_entries {
                let _ = writeln!(ir, "    i64 {}, label %call_{}", fpc, fpc);
            }
            let _ = writeln!(ir, "  ]");
            for &fpc in func_entries {
                let arg_mask = cc_info.live_args.get(&fpc).copied().unwrap_or(0);
                let mut call_args = String::from("ptr %ctx, i64 %cu_rem, i64 %depth");
                for r in fn_param_regs(arg_mask, has_arg10) {
                    let _ = write!(call_args, ", i64 %r{}", r);
                }
                let _ = writeln!(ir, "call_{}:", fpc);
                let _ = writeln!(
                    ir,
                    "  %res_{} = tail call fastcc %FnRet @sbpf_fn_{}({})",
                    fpc, fpc, call_args
                );
                let _ = writeln!(ir, "  ret %FnRet %res_{}", fpc);
            }
            let _ = writeln!(ir, "bad:");
            let _ = writeln!(
                ir,
                "  %ret_bad = insertvalue %FnRet {{ i64 0, i64 0, i32 {} }}, i64 %cu_rem, 1",
                EXIT_CALL_OUTSIDE_TEXT
            );
            let _ = writeln!(ir, "  ret %FnRet %ret_bad");
            let _ = writeln!(ir, "}}\n");
        } else {
            let _ = writeln!(
                ir,
                "declare hidden fastcc %FnRet @condor_call_reg({})\n",
                cr_decl
            );
        }
    }
}

fn next_tmp(c: &mut usize) -> String {
    let v = *c;
    *c += 1;
    format!("%t{}", v)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_function(
    ir: &mut String,
    cfg: &FunctionCfg,
    insns: &[Option<DecodedInsn>],
    version: SBPFVersion,
    snapshot: &ProgramSnapshot,
    func_entries: &BTreeSet<usize>,
    noreturn_fns: &BTreeSet<usize>,
    cc_info: &CallingConvInfo,
    syscall_index_by_key: &HashMap<u32, u32>,
    fn_linkage: &str,
    stats: &mut LiftStats,
    tmp: &mut usize,
    mut peregrine: Option<&mut peregrine::PeregrineEmitCtx>,
) {
    let num_insns = insns.len();
    let config = &snapshot.config;
    let stack_frame_size = config.stack_frame_size as u64;
    let stack_frame_bump: u64 = if version.manual_stack_frame_bump() {
        0
    } else {
        stack_frame_size
    };
    let max_call_depth = config.max_call_depth as u64;
    let has_arg10 = version.manual_stack_frame_bump();

    let my_ret_mask = cc_info.multi_ret.get(&cfg.entry_pc).copied().unwrap_or(0);
    let my_extra_in = cc_info.extra_in.get(&cfg.entry_pc).copied().unwrap_or(0);
    let my_arg_mask = cc_info.live_args.get(&cfg.entry_pc).copied().unwrap_or(0);
    let def_params = format_fn_def_params(my_arg_mask, has_arg10);
    // In Peregrine Tier 2, hint LLVM to inline small hot helper functions (<= 10 basic blocks)
    // so stack-pointer arguments (`r1 = r10 - K`) collapse directly to caller `%host_r10 - K`
    // and promote to registers with zero call/CU/bounds-check overhead.
    let fn_attr = if peregrine.is_some() && cfg.block_starts.len() <= 10 && cfg.entry_pc != snapshot.entry_pc {
        " inlinehint"
    } else {
        ""
    };
    let _ = writeln!(
        ir,
        "define {} fastcc %FnRet @sbpf_fn_{}({}){} {{",
        fn_linkage, cfg.entry_pc, def_params, fn_attr
    );
    let _ = writeln!(ir, "entry:");

    for r in 0..=10 {
        let _ = writeln!(ir, "  %reg_{} = alloca i64, align 8", r);
    }
    let _ = writeln!(ir, "  %cu_slot = alloca i64, align 8");
    let _ = writeln!(ir, "  %err_code = alloca i32, align 4");
    let _ = writeln!(ir, "  %err_cu = alloca i64, align 8");
    for r in 1..=5 {
        if (my_arg_mask & (1u16 << r)) != 0 {
            let _ = writeln!(ir, "  store i64 %arg{}, ptr %reg_{}, align 8", r, r);
        } else {
            let _ = writeln!(ir, "  store i64 0, ptr %reg_{}, align 8", r);
        }
    }
    let no_direct_stack = no_direct_stack_flag();
    if peregrine.is_some() && !version.manual_stack_frame_bump() && !no_direct_stack {
        let _ = writeln!(ir, "  %depth_ok = icmp ult i64 %depth, {}", max_call_depth);
        let _ = writeln!(ir, "  call void @llvm.assume(i1 %depth_ok)");
    }
    let has_unified_hoff = !version.manual_stack_frame_bump()
        && !no_direct_stack
        && cfg.r10_escapes;
    if has_unified_hoff {
        let _ = writeln!(ir, "  %dp1 = add nuw nsw i64 %depth, 1");
        let _ = writeln!(ir, "  %hoff = mul nuw nsw i64 %dp1, {}", stack_frame_size);
    }
    if has_arg10 {
        if (my_arg_mask & (1u16 << 10)) != 0 {
            let _ = writeln!(ir, "  store i64 %arg10, ptr %reg_10, align 8");
        } else {
            let _ = writeln!(ir, "  store i64 0, ptr %reg_10, align 8");
        }
    } else if cfg.r10_escapes {
        if peregrine.is_some() && has_unified_hoff && stack_frame_bump == stack_frame_size {
            // Express `%r10v = MM_STACK_START + %hoff` using the exact same `%hoff` as `%host_r10`
            // so LLVM cancels `MM_STACK_START` in O(1) across inlined stack-pointer callees!
            let _ = writeln!(ir, "  %r10v = add nuw nsw i64 {}, %hoff", ebpf::MM_STACK_START);
            let _ = writeln!(ir, "  store i64 %r10v, ptr %reg_10, align 8");
        } else if peregrine.is_some() {
            let r10_const = ebpf::MM_STACK_START.saturating_add(stack_frame_size);
            if stack_frame_bump == 0 {
                let _ = writeln!(ir, "  store i64 {}, ptr %reg_10, align 8", r10_const);
            } else {
                let _ = writeln!(ir, "  %r10b = mul nuw nsw i64 %depth, {}", stack_frame_bump);
                let _ = writeln!(ir, "  %r10v = add nuw nsw i64 {}, %r10b", r10_const);
                let _ = writeln!(ir, "  store i64 %r10v, ptr %reg_10, align 8");
            }
        } else {
            let _ = writeln!(ir, "  %p_r10i = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 4");
            let _ = writeln!(ir, "  %r10i = load i64, ptr %p_r10i, align 8");
            if stack_frame_bump == 0 {
                let _ = writeln!(ir, "  store i64 %r10i, ptr %reg_10, align 8");
            } else {
                let _ = writeln!(ir, "  %r10b = mul i64 %depth, {}", stack_frame_bump);
                let _ = writeln!(ir, "  %r10v = add i64 %r10i, %r10b");
                let _ = writeln!(ir, "  store i64 %r10v, ptr %reg_10, align 8");
            }
        }
    } else {
        let _ = writeln!(ir, "  store i64 0, ptr %reg_10, align 8");
    }
    for (slot_i, &r) in EXTRA_IN_REGS.iter().enumerate() {
        if (my_extra_in & (1u16 << r)) != 0 {
            let p = next_tmp(tmp);
            let v = next_tmp(tmp);
            let _ = writeln!(
                ir,
                "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 15, i64 {}",
                p, slot_i
            );
            let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8", v, p);
            let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", v, r);
        } else {
            let _ = writeln!(ir, "  store i64 0, ptr %reg_{}, align 8", r);
        }
    }
    let _ = writeln!(ir, "  store i64 %cu_in, ptr %cu_slot, align 8");

    let mut local_frame_bytes = 0usize;
    if !cfg.r10_escapes {
        if cfg.min_stack_off < 0 {
            local_frame_bytes = ((-cfg.min_stack_off) as usize + 7) & !7;
            let _ = writeln!(ir, "  %local_frame = alloca [{} x i8], align 16", local_frame_bytes);
            let _ = writeln!(
                ir,
                "  call void @llvm.lifetime.start.p0(i64 {}, ptr %local_frame)",
                local_frame_bytes
            );
        }
    } else if has_unified_hoff {
        // Pure `ptr` GEP from `ctx.regions[2].host_addr` (zero inttoptr, identical base ptr
        // to monomorphic bucket-2 accesses -> enables cross-call store-to-load forwarding
        // in both Condor T1 and Peregrine T2!).
        let _ = writeln!(ir, "  %p_s2p = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 2, i32 3");
        if peregrine.is_some() {
            let _ = writeln!(ir, "  %s2_ha = load ptr, ptr %p_s2p, align 8, !alias.scope !10, !noalias !20, !invariant.load !30");
        } else {
            let _ = writeln!(ir, "  %s2_ha = load ptr, ptr %p_s2p, align 8, !alias.scope !10, !noalias !20");
        }
        let _ = writeln!(ir, "  %host_r10 = getelementptr inbounds i8, ptr %s2_ha, i64 %hoff");
    }

    let _ = writeln!(ir, "  br label %bb_{}", cfg.entry_pc);

    let block_list: Vec<usize> = cfg.block_starts.iter().copied().collect();
    let use_scoped_stk = peregrine.is_some();
    let fn_is_large = cfg.block_starts.len() > 40;
    for (bi, &start_pc) in block_list.iter().enumerate() {
        let _ = writeln!(ir, "bb_{}:", start_pc);
        let mut pc = start_pc;
        let mut pending_insns: i64 = 0;
        let mut terminated = false;
        let mut const_regs: [Option<u64>; 11] = [None; 11];
        let mut r10_off_regs: [Option<i32>; 11] = [None; 11];
        if !no_direct_stack && !version.manual_stack_frame_bump() {
            r10_off_regs[10] = Some(0);
        }

        let next_block_start = block_list.get(bi + 1).copied().unwrap_or(usize::MAX);

        while pc < num_insns {
            if pc != start_pc && pc >= next_block_start {
                emit_cu_deduct_only(ir, pending_insns, tmp);
                let _ = writeln!(ir, "  br label %bb_{}", pc);
                terminated = true;
                break;
            }
            let Some(insn) = insns[pc] else {
                emit_jump_err_check_cu(ir, EXIT_UNSUPPORTED_INSN, pending_insns, tmp);
                terminated = true;
                break;
            };

            pending_insns += 1;

            // 1. Loads
            if let Some(width) = is_load_op(insn.op, version) {
                let direct_stack_off = if !no_direct_stack && !version.manual_stack_frame_bump() {
                    r10_off_regs[insn.src as usize]
                        .and_then(|base_off| base_off.checked_add(insn.off as i32))
                        .filter(|&tot| {
                            tot >= -(stack_frame_size as i32)
                                && tot.checked_add(width as i32).is_some_and(|end| end <= 0)
                        })
                } else {
                    None
                };
                let lty = width_to_llvm_ty(width);
                if let Some(stk_off) = direct_stack_off {
                    stats.direct_stack_ops += 1;
                    let ptr_v = next_tmp(tmp);
                    if !cfg.r10_escapes {
                        let idx = (local_frame_bytes as i32) + stk_off;
                        let _ = writeln!(
                            ir,
                            "  {} = getelementptr inbounds [{} x i8], ptr %local_frame, i64 0, i64 {}",
                            ptr_v, local_frame_bytes, idx
                        );
                        let val_v = next_tmp(tmp);
                        let _ = writeln!(ir, "  {} = load {}, ptr {}, align 1", val_v, lty, ptr_v);
                        let ext_v = zext_to_i64(ir, &val_v, width, tmp);
                        let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", ext_v, insn.dst);
                    } else {
                        let _ = writeln!(
                            ir,
                            "  {} = getelementptr i8, ptr %host_r10, i64 {}",
                            ptr_v, stk_off
                        );
                        let val_v = next_tmp(tmp);
                        if use_scoped_stk {
                            let _ = writeln!(
                                ir,
                                "  {} = load {}, ptr {}, align 1, !alias.scope !12, !noalias !22",
                                val_v, lty, ptr_v
                            );
                        } else {
                            let _ = writeln!(ir, "  {} = load {}, ptr {}, align 1", val_v, lty, ptr_v);
                        }
                        let ext_v = zext_to_i64(ir, &val_v, width, tmp);
                        let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", ext_v, insn.dst);
                    }
                    const_regs[insn.dst as usize] = None;
                    r10_off_regs[insn.dst as usize] = None;
                } else if let Some(folded_val) = peregrine.as_deref().and_then(|p| {
                    let base = const_regs[insn.src as usize]?;
                    let addr = base.wrapping_add(insn.off as i64 as u64);
                    p.try_const_rodata_load(addr, width)
                }) {
                    let _ = writeln!(
                        ir,
                        "  store i64 {}, ptr %reg_{}, align 8",
                        folded_val as i64, insn.dst
                    );
                    const_regs[insn.dst as usize] = Some(folded_val);
                    r10_off_regs[insn.dst as usize] = None;
                } else if let Some((bucket, scope_id, noalias_id, is_inv, is_gapped, use_const_start)) =
                    peregrine
                        .as_deref()
                        .and_then(|p| p.monomorphic_load_spec(pc, fn_is_large))
                        .or_else(|| {
                            if !no_direct_stack
                                && version.manual_stack_frame_bump()
                                && insn.src == 10
                            {
                                if peregrine.is_some() {
                                    Some((2, 12, 22, false, false, true))
                                } else {
                                    Some((2, 0, 10, false, false, true))
                                }
                            } else {
                                None
                            }
                        })
                {
                    stats.general_mem_ops += 1;
                    let base_v = load_reg(ir, insn.src, tmp);
                    let addr_v = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = add i64 {}, {}", addr_v, base_v, insn.off as i64);
                    let c0 = next_tmp(tmp);
                    let c1 = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
                    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, pending_insns);

                    let rp = next_tmp(tmp);
                    let plr = next_tmp(tmp);
                    let lr = next_tmp(tmp);
                    let off_v = next_tmp(tmp);
                    let ok_v = next_tmp(tmp);
                    let hit_lbl = format!("mlhit_{}_{}", pc, *tmp);
                    let miss_lbl = format!("mlmis_{}_{}", pc, *tmp);
                    let err_lbl = format!("mlerr_{}_{}", pc, *tmp);
                    let mok_lbl = format!("mlmok_{}_{}", pc, *tmp);
                    let done_lbl = format!("mldon_{}_{}", pc, *tmp);
                    let ctx_md = if scope_id != 0 && (is_inv || bucket == 2) {
                        "!alias.scope !10, !noalias !20, !invariant.load !30"
                    } else {
                        "!alias.scope !10, !noalias !20"
                    };

                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 {}",
                        rp, bucket
                    );
                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds %CondorRegion, ptr {}, i32 0, i32 1",
                        plr, rp
                    );
                    let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8, {}", lr, plr, ctx_md);
                    if scope_id != 0
                        && bucket == 2
                        && !version.manual_stack_frame_bump()
                        && !no_direct_stack
                    {
                        let s2_min = max_call_depth.saturating_mul(stack_frame_size);
                        let s2_ok = next_tmp(tmp);
                        let _ = writeln!(ir, "  {} = icmp uge i64 {}, {}", s2_ok, lr, s2_min);
                        let _ = writeln!(ir, "  call void @llvm.assume(i1 {})", s2_ok);
                    }

                    let host_off = if is_gapped {
                        let sf = next_tmp(tmp);
                        let ngap = next_tmp(tmp);
                        let lr2 = next_tmp(tmp);
                        let slok = next_tmp(tmp);
                        let _ = writeln!(ir, "  {} = sub i64 {}, {}", off_v, addr_v, ebpf::MM_STACK_START);
                        let _ = writeln!(ir, "  {} = and i64 {}, 8191", sf, off_v);
                        let _ = writeln!(ir, "  {} = icmp ule i64 {}, {}", ngap, sf, 4096u64 - (width as u64));
                        let _ = writeln!(ir, "  {} = shl i64 {}, 1", lr2, lr);
                        let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", slok, off_v, lr2);
                        let _ = writeln!(ir, "  {} = and i1 {}, {}", ok_v, ngap, slok);
                        let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", ok_v, hit_lbl, miss_lbl);
                        let _ = writeln!(ir, "{}:", hit_lbl);
                        let shi = next_tmp(tmp);
                        let shim = next_tmp(tmp);
                        let goff = next_tmp(tmp);
                        let _ = writeln!(ir, "  {} = lshr i64 {}, 1", shi, off_v);
                        let _ = writeln!(ir, "  {} = and i64 {}, -4096", shim, shi);
                        let _ = writeln!(ir, "  {} = or i64 {}, {}", goff, shim, sf);
                        goff
                    } else {
                        let const_start = if use_const_start {
                            match bucket {
                                2 => Some(ebpf::MM_STACK_START),
                                3 => Some(ebpf::MM_HEAP_START),
                                4 => Some(ebpf::MM_INPUT_START),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(vs_c) = const_start {
                            let _ = writeln!(ir, "  {} = sub i64 {}, {}", off_v, addr_v, vs_c);
                        } else {
                            let vs = next_tmp(tmp);
                            let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8, {}", vs, rp, ctx_md);
                            let _ = writeln!(ir, "  {} = sub i64 {}, {}", off_v, addr_v, vs);
                        }
                        if width == 1 {
                            let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", ok_v, off_v, lr);
                        } else {
                            let lim = next_tmp(tmp);
                            let _ = writeln!(
                                ir,
                                "  {} = call i64 @llvm.usub.sat.i64(i64 {}, i64 {})",
                                lim,
                                lr,
                                width - 1
                            );
                            let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", ok_v, off_v, lim);
                        }
                        let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", ok_v, hit_lbl, miss_lbl);
                        let _ = writeln!(ir, "{}:", hit_lbl);
                        off_v
                    };

                    let pha = next_tmp(tmp);
                    let ha = next_tmp(tmp);
                    let hptr = next_tmp(tmp);
                    let raw_v = next_tmp(tmp);
                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds %CondorRegion, ptr {}, i32 0, i32 3",
                        pha, rp
                    );
                    let _ = writeln!(ir, "  {} = load ptr, ptr {}, align 8, {}", ha, pha, ctx_md);
                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds i8, ptr {}, i64 {}",
                        hptr, ha, host_off
                    );
                    if scope_id == 0 {
                        let _ = writeln!(
                            ir,
                            "  {} = load {}, ptr {}, align 1, !noalias !{}",
                            raw_v, lty, hptr, noalias_id
                        );
                    } else if is_inv {
                        let _ = writeln!(
                            ir,
                            "  {} = load {}, ptr {}, align 1, !alias.scope !{}, !noalias !{}, !invariant.load !30",
                            raw_v, lty, hptr, scope_id, noalias_id
                        );
                    } else {
                        let _ = writeln!(
                            ir,
                            "  {} = load {}, ptr {}, align 1, !alias.scope !{}, !noalias !{}",
                            raw_v, lty, hptr, scope_id, noalias_id
                        );
                    }
                    let ext_v = zext_to_i64(ir, &raw_v, width, tmp);
                    let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", ext_v, insn.dst);
                    let _ = writeln!(ir, "  br label %{}", done_lbl);

                    let _ = writeln!(ir, "{}:", miss_lbl);
                    let res = next_tmp(tmp);
                    let val = next_tmp(tmp);
                    let rc = next_tmp(tmp);
                    let is_err = next_tmp(tmp);
                    let miss_helper = if bucket == 4 && !use_const_start {
                        "condor_load_miss"
                    } else {
                        "condor_load"
                    };
                    let _ = writeln!(
                        ir,
                        "  {} = call fastcc {{ i64, i32 }} @{}_{}(ptr %ctx, i64 {}, i64 {}) cold",
                        res, miss_helper, width, addr_v, c1
                    );
                    let _ = writeln!(ir, "  {} = extractvalue {{ i64, i32 }} {}, 0", val, res);
                    let _ = writeln!(ir, "  {} = extractvalue {{ i64, i32 }} {}, 1", rc, res);
                    let _ = writeln!(ir, "  {} = icmp ne i32 {}, 0", is_err, rc);
                    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !0", is_err, err_lbl, mok_lbl);
                    let _ = writeln!(ir, "{}:", err_lbl);
                    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", rc);
                    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", c1);
                    let _ = writeln!(ir, "  br label %fn_err");
                    let _ = writeln!(ir, "{}:", mok_lbl);
                    let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", val, insn.dst);
                    let _ = writeln!(ir, "  br label %{}", done_lbl);
                    let _ = writeln!(ir, "{}:", done_lbl);
                    const_regs[insn.dst as usize] = None;
                    r10_off_regs[insn.dst as usize] = None;
                } else {
                    stats.general_mem_ops += 1;
                    let base_v = load_reg(ir, insn.src, tmp);
                    let addr_v = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = add i64 {}, {}", addr_v, base_v, insn.off as i64);
                    let c0 = next_tmp(tmp);
                    let c1 = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
                    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, pending_insns);
                    let val = next_tmp(tmp);
                    let rc = next_tmp(tmp);
                    let is_err = next_tmp(tmp);
                    let ok_lbl = format!("ldok_{}_{}", pc, *tmp);
                    let err_lbl = format!("lder_{}_{}", pc, *tmp);
                    let res = next_tmp(tmp);
                    let helper = if peregrine.as_deref().is_some_and(|p| p.is_direct_mapped_input_op(pc)) {
                        "condor_load_miss"
                    } else {
                        "condor_load"
                    };
                    let _ = writeln!(
                        ir,
                        "  {} = call fastcc {{ i64, i32 }} @{}_{}(ptr %ctx, i64 {}, i64 {})",
                        res, helper, width, addr_v, c1
                    );
                    let _ = writeln!(ir, "  {} = extractvalue {{ i64, i32 }} {}, 0", val, res);
                    let _ = writeln!(ir, "  {} = extractvalue {{ i64, i32 }} {}, 1", rc, res);
                    let _ = writeln!(ir, "  {} = icmp ne i32 {}, 0", is_err, rc);
                    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !0", is_err, err_lbl, ok_lbl);
                    let _ = writeln!(ir, "{}:", err_lbl);
                    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", rc);
                    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", c1);
                    let _ = writeln!(ir, "  br label %fn_err");
                    let _ = writeln!(ir, "{}:", ok_lbl);
                    let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", val, insn.dst);
                    const_regs[insn.dst as usize] = None;
                    r10_off_regs[insn.dst as usize] = None;
                }
                pc += insn.slots;
                continue;
            }

            // 2. Stores
            if let Some((width, is_reg)) = is_store_op(insn.op, version) {
                let direct_stack_off = if !no_direct_stack && !version.manual_stack_frame_bump() {
                    r10_off_regs[insn.dst as usize]
                        .and_then(|base_off| base_off.checked_add(insn.off as i32))
                        .filter(|&tot| {
                            tot >= -(stack_frame_size as i32)
                                && tot.checked_add(width as i32).is_some_and(|end| end <= 0)
                        })
                } else {
                    None
                };
                let sty = width_to_llvm_ty(width);
                let val64 = if is_reg {
                    load_reg(ir, insn.src, tmp)
                } else {
                    format!("{}", insn.imm)
                };

                if let Some(stk_off) = direct_stack_off {
                    stats.direct_stack_ops += 1;
                    let val_trunc = trunc_from_i64(ir, &val64, width, tmp);
                    let ptr_v = next_tmp(tmp);
                    if !cfg.r10_escapes {
                        let idx = (local_frame_bytes as i32) + stk_off;
                        let _ = writeln!(
                            ir,
                            "  {} = getelementptr inbounds [{} x i8], ptr %local_frame, i64 0, i64 {}",
                            ptr_v, local_frame_bytes, idx
                        );
                        let _ = writeln!(ir, "  store {} {}, ptr {}, align 1", sty, val_trunc, ptr_v);
                    } else {
                        let _ = writeln!(
                            ir,
                            "  {} = getelementptr i8, ptr %host_r10, i64 {}",
                            ptr_v, stk_off
                        );
                        if use_scoped_stk {
                            let _ = writeln!(
                                ir,
                                "  store {} {}, ptr {}, align 1, !alias.scope !12, !noalias !22",
                                sty, val_trunc, ptr_v
                            );
                        } else {
                            let _ = writeln!(ir, "  store {} {}, ptr {}, align 1", sty, val_trunc, ptr_v);
                        }
                    }
                } else if let Some((bucket, scope_id, noalias_id, is_gapped, use_const_start)) =
                    peregrine
                        .as_deref()
                        .and_then(|p| p.monomorphic_store_spec(pc, fn_is_large))
                        .or_else(|| {
                            if !no_direct_stack
                                && version.manual_stack_frame_bump()
                                && insn.dst == 10
                            {
                                if peregrine.is_some() {
                                    Some((2, 12, 22, false, true))
                                } else {
                                    Some((2, 0, 10, false, true))
                                }
                            } else {
                                None
                            }
                        })
                {
                    stats.general_mem_ops += 1;
                    let c0 = next_tmp(tmp);
                    let c1 = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
                    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, pending_insns);
                    let _ = writeln!(ir, "  store i64 {}, ptr %cu_slot, align 8", c1);
                    pending_insns = 0;

                    let base_v = load_reg(ir, insn.dst, tmp);
                    let addr_v = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = add i64 {}, {}", addr_v, base_v, insn.off as i64);

                    let rp = next_tmp(tmp);
                    let plw = next_tmp(tmp);
                    let lw = next_tmp(tmp);
                    let off_v = next_tmp(tmp);
                    let ok_v = next_tmp(tmp);
                    let not_oom = next_tmp(tmp);
                    let fast_ok = next_tmp(tmp);
                    let hit_lbl = format!("mshit_{}_{}", pc, *tmp);
                    let miss_lbl = format!("msmis_{}_{}", pc, *tmp);
                    let err_lbl = format!("mserr_{}_{}", pc, *tmp);
                    let done_lbl = format!("msdon_{}_{}", pc, *tmp);
                    let ctx_md = if scope_id != 0 && bucket == 2 {
                        "!alias.scope !10, !noalias !20, !invariant.load !30"
                    } else {
                        "!alias.scope !10, !noalias !20"
                    };

                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 {}",
                        rp, bucket
                    );
                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds %CondorRegion, ptr {}, i32 0, i32 2",
                        plw, rp
                    );
                    let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8, {}", lw, plw, ctx_md);
                    if scope_id != 0
                        && bucket == 2
                        && !version.manual_stack_frame_bump()
                        && !no_direct_stack
                    {
                        let s2_min = max_call_depth.saturating_mul(stack_frame_size);
                        let s2_ok = next_tmp(tmp);
                        let _ = writeln!(ir, "  {} = icmp uge i64 {}, {}", s2_ok, lw, s2_min);
                        let _ = writeln!(ir, "  call void @llvm.assume(i1 {})", s2_ok);
                    }
                    let _ = writeln!(ir, "  {} = icmp sge i64 {}, 0", not_oom, c1);

                    let host_off = if is_gapped {
                        let sf = next_tmp(tmp);
                        let ngap = next_tmp(tmp);
                        let lw2 = next_tmp(tmp);
                        let slok = next_tmp(tmp);
                        let _ = writeln!(ir, "  {} = sub i64 {}, {}", off_v, addr_v, ebpf::MM_STACK_START);
                        let _ = writeln!(ir, "  {} = and i64 {}, 8191", sf, off_v);
                        let _ = writeln!(ir, "  {} = icmp ule i64 {}, {}", ngap, sf, 4096u64 - (width as u64));
                        let _ = writeln!(ir, "  {} = shl i64 {}, 1", lw2, lw);
                        let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", slok, off_v, lw2);
                        let _ = writeln!(ir, "  {} = and i1 {}, {}", ok_v, ngap, slok);
                        let _ = writeln!(ir, "  {} = and i1 {}, {}", fast_ok, not_oom, ok_v);
                        let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", fast_ok, hit_lbl, miss_lbl);
                        let _ = writeln!(ir, "{}:", hit_lbl);
                        let shi = next_tmp(tmp);
                        let shim = next_tmp(tmp);
                        let goff = next_tmp(tmp);
                        let _ = writeln!(ir, "  {} = lshr i64 {}, 1", shi, off_v);
                        let _ = writeln!(ir, "  {} = and i64 {}, -4096", shim, shi);
                        let _ = writeln!(ir, "  {} = or i64 {}, {}", goff, shim, sf);
                        goff
                    } else {
                        let const_start = if use_const_start {
                            match bucket {
                                2 => Some(ebpf::MM_STACK_START),
                                3 => Some(ebpf::MM_HEAP_START),
                                4 => Some(ebpf::MM_INPUT_START),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(vs_c) = const_start {
                            let _ = writeln!(ir, "  {} = sub i64 {}, {}", off_v, addr_v, vs_c);
                        } else {
                            let vs = next_tmp(tmp);
                            let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8, {}", vs, rp, ctx_md);
                            let _ = writeln!(ir, "  {} = sub i64 {}, {}", off_v, addr_v, vs);
                        }
                        if width == 1 {
                            let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", ok_v, off_v, lw);
                        } else {
                            let lim = next_tmp(tmp);
                            let _ = writeln!(
                                ir,
                                "  {} = call i64 @llvm.usub.sat.i64(i64 {}, i64 {})",
                                lim,
                                lw,
                                width - 1
                            );
                            let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", ok_v, off_v, lim);
                        }
                        let _ = writeln!(ir, "  {} = and i1 {}, {}", fast_ok, not_oom, ok_v);
                        let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", fast_ok, hit_lbl, miss_lbl);
                        let _ = writeln!(ir, "{}:", hit_lbl);
                        off_v
                    };

                    let pha = next_tmp(tmp);
                    let ha = next_tmp(tmp);
                    let hptr = next_tmp(tmp);
                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds %CondorRegion, ptr {}, i32 0, i32 3",
                        pha, rp
                    );
                    let _ = writeln!(ir, "  {} = load ptr, ptr {}, align 8, {}", ha, pha, ctx_md);
                    let _ = writeln!(
                        ir,
                        "  {} = getelementptr inbounds i8, ptr {}, i64 {}",
                        hptr, ha, host_off
                    );
                    let val_trunc = trunc_from_i64(ir, &val64, width, tmp);
                    if scope_id == 0 {
                        let _ = writeln!(
                            ir,
                            "  store {} {}, ptr {}, align 1, !noalias !{}",
                            sty, val_trunc, hptr, noalias_id
                        );
                    } else {
                        let _ = writeln!(
                            ir,
                            "  store {} {}, ptr {}, align 1, !alias.scope !{}, !noalias !{}",
                            sty, val_trunc, hptr, scope_id, noalias_id
                        );
                    }
                    let _ = writeln!(ir, "  br label %{}", done_lbl);

                    let _ = writeln!(ir, "{}:", miss_lbl);
                    let rc = next_tmp(tmp);
                    let is_err = next_tmp(tmp);
                    let miss_helper = if bucket == 4 && !use_const_start {
                        "condor_store_miss"
                    } else {
                        "condor_store"
                    };
                    let _ = writeln!(
                        ir,
                        "  {} = call fastcc i32 @{}_{}(ptr %ctx, i64 {}, i64 {}, i64 {}) cold",
                        rc, miss_helper, width, addr_v, val64, c1
                    );
                    let _ = writeln!(ir, "  {} = icmp ne i32 {}, 0", is_err, rc);
                    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !0", is_err, err_lbl, done_lbl);
                    let _ = writeln!(ir, "{}:", err_lbl);
                    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", rc);
                    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", c1);
                    let _ = writeln!(ir, "  br label %fn_err");
                    let _ = writeln!(ir, "{}:", done_lbl);
                } else {
                    stats.general_mem_ops += 1;
                    let c0 = next_tmp(tmp);
                    let c1 = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
                    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, pending_insns);
                    let _ = writeln!(ir, "  store i64 {}, ptr %cu_slot, align 8", c1);
                    pending_insns = 0;

                    let base_v = load_reg(ir, insn.dst, tmp);
                    let addr_v = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = add i64 {}, {}", addr_v, base_v, insn.off as i64);
                    let rc = next_tmp(tmp);
                    let is_dm_inp = peregrine
                        .as_deref()
                        .is_some_and(|p| p.is_direct_mapped_input_op(pc));
                    let st_helper = if is_dm_inp {
                        "condor_store_miss"
                    } else {
                        "condor_store"
                    };
                    let _ = writeln!(
                        ir,
                        "  {} = call fastcc i32 @{}_{}(ptr %ctx, i64 {}, i64 {}, i64 {})",
                        rc, st_helper, width, addr_v, val64, c1
                    );
                    let is_err = next_tmp(tmp);
                    let ok_lbl = format!("stok_{}_{}", pc, *tmp);
                    let err_lbl = format!("ster_{}_{}", pc, *tmp);
                    let _ = writeln!(ir, "  {} = icmp ne i32 {}, 0", is_err, rc);
                    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !0", is_err, err_lbl, ok_lbl);
                    let _ = writeln!(ir, "{}:", err_lbl);
                    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", rc);
                    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", c1);
                    let _ = writeln!(ir, "  br label %fn_err");
                    let _ = writeln!(ir, "{}:", ok_lbl);
                }
                pc += insn.slots;
                continue;
            }

            // 3. LDDW / HOR64
            if insn.op == ebpf::LD_DW_IMM && !version.disable_lddw() {
                let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", insn.imm, insn.dst);
                const_regs[insn.dst as usize] = Some(insn.imm as u64);
                r10_off_regs[insn.dst as usize] = None;
                pc += insn.slots;
                continue;
            }
            if insn.op == ebpf::HOR64_IMM && version.disable_lddw() {
                let d = load_reg(ir, insn.dst, tmp);
                let hi = ((insn.imm as u32) as u64) << 32;
                let res = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = or i64 {}, {}", res, d, hi as i64);
                let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", res, insn.dst);
                const_regs[insn.dst as usize] = const_regs[insn.dst as usize].map(|lo| lo | hi);
                r10_off_regs[insn.dst as usize] = None;
                pc += insn.slots;
                continue;
            }

            // 4. Control flow
            if insn.op == ebpf::EXIT {
                emit_cu_check_and_deduct(ir, pending_insns, pc, tmp);
                let r0 = load_reg(ir, 0, tmp);
                if my_ret_mask != 0 {
                    for r in 1u8..=5 {
                        if (my_ret_mask & (1u8 << r)) != 0 {
                            let rv = load_reg(ir, r, tmp);
                            let p = next_tmp(tmp);
                            let _ = writeln!(
                                ir,
                                "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 14, i64 {}",
                                p,
                                r - 1
                            );
                            let _ = writeln!(ir, "  store i64 {}, ptr {}, align 8", rv, p);
                        }
                    }
                }
                if local_frame_bytes > 0 {
                    let _ = writeln!(
                        ir,
                        "  call void @llvm.lifetime.end.p0(i64 {}, ptr %local_frame)",
                        local_frame_bytes
                    );
                }
                let cu = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", cu);
                let v0 = next_tmp(tmp);
                let v1 = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = insertvalue %FnRet {{ i64 0, i64 0, i32 0 }}, i64 {}, 0", v0, r0);
                let _ = writeln!(ir, "  {} = insertvalue %FnRet {}, i64 {}, 1", v1, v0, cu);
                let _ = writeln!(ir, "  ret %FnRet {}", v1);
                terminated = true;
                break;
            }

            if insn.op == ebpf::JA {
                if insn.off < 0 {
                    emit_cu_check_and_deduct(ir, pending_insns, pc, tmp);
                } else {
                    emit_cu_deduct_only(ir, pending_insns, tmp);
                }
                let target = (pc as isize + 1 + insn.off as isize) as usize;
                let _ = writeln!(ir, "  br label %bb_{}", target);
                terminated = true;
                break;
            }

            if is_cond_jmp(insn.op, version) {
                if insn.off < 0 {
                    emit_cu_check_and_deduct(ir, pending_insns, pc, tmp);
                } else {
                    emit_cu_deduct_only(ir, pending_insns, tmp);
                }
                let is_32 = (insn.op & 0x07) == ebpf::BPF_JMP32;
                let is_reg = (insn.op & ebpf::BPF_X) != 0;
                let dst64 = load_reg(ir, insn.dst, tmp);
                let rhs64 = if is_reg {
                    load_reg(ir, insn.src, tmp)
                } else {
                    format!("{}", insn.imm)
                };
                let (lhs, rhs, ty) = if is_32 {
                    let l32 = next_tmp(tmp);
                    let r32 = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = trunc i64 {} to i32", l32, dst64);
                    let _ = writeln!(ir, "  {} = trunc i64 {} to i32", r32, rhs64);
                    (l32, r32, "i32")
                } else {
                    (dst64, rhs64, "i64")
                };
                let cond = next_tmp(tmp);
                let hi = insn.op & 0xf0;
                if hi == ebpf::BPF_JSET {
                    let andv = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = and {} {}, {}", andv, ty, lhs, rhs);
                    let _ = writeln!(ir, "  {} = icmp ne {} {}, 0", cond, ty, andv);
                } else {
                    let pred = match hi {
                        ebpf::BPF_JEQ => "eq",
                        ebpf::BPF_JGT => "ugt",
                        ebpf::BPF_JGE => "uge",
                        ebpf::BPF_JNE => "ne",
                        ebpf::BPF_JSGT => "sgt",
                        ebpf::BPF_JSGE => "sge",
                        ebpf::BPF_JLT => "ult",
                        ebpf::BPF_JLE => "ule",
                        ebpf::BPF_JSLT => "slt",
                        ebpf::BPF_JSLE => "sle",
                        _ => "eq",
                    };
                    let _ = writeln!(ir, "  {} = icmp {} {} {}, {}", cond, pred, ty, lhs, rhs);
                }
                let target = (pc as isize + 1 + insn.off as isize) as usize;
                let fall = pc + insn.slots;
                if let Some(prof_id) = peregrine.as_deref_mut().and_then(|p| p.branch_prof_id(pc)) {
                    let _ = writeln!(
                        ir,
                        "  br i1 {}, label %bb_{}, label %bb_{}, !prof !{}",
                        cond, target, fall, prof_id
                    );
                } else {
                    let _ = writeln!(ir, "  br i1 {}, label %bb_{}, label %bb_{}", cond, target, fall);
                }
                terminated = true;
                break;
            }

            if insn.op == ebpf::CALL_IMM {
                for r in 0..=5 {
                    const_regs[r] = None;
                    r10_off_regs[r] = None;
                }
                match resolve_call_imm(&insn, version, snapshot, num_insns) {
                    CallTarget::Syscall(key, _, noreturn) => {
                        stats.syscalls += 1;
                        let sidx = syscall_index_by_key[&key];
                        emit_syscall_invoke(ir, sidx, pending_insns, pc, tmp);
                        pending_insns = 0;
                        if noreturn {
                            emit_jump_err_check_cu(ir, EXIT_EXECUTION_OVERRUN, 0, tmp);
                            terminated = true;
                            break;
                        }
                    }
                    CallTarget::Internal(target_pc) => {
                        stats.internal_calls += 1;
                        emit_cu_check_and_deduct(ir, pending_insns, pc, tmp);
                        pending_insns = 0;
                        if func_entries.contains(&target_pc) {
                            let cold_tier1_idx = peregrine
                                .as_deref()
                                .and_then(|p| p.cold_tier1_index(target_pc));
                            emit_internal_call(
                                ir,
                                target_pc,
                                cc_info,
                                max_call_depth,
                                has_arg10,
                                pc,
                                tmp,
                                cold_tier1_idx,
                            );
                            if noreturn_fns.contains(&target_pc) {
                                emit_jump_err_check_cu(ir, EXIT_EXECUTION_OVERRUN, 0, tmp);
                                terminated = true;
                                break;
                            }
                        } else {
                            emit_jump_err_check_cu(ir, EXIT_CALL_OUTSIDE_TEXT, 0, tmp);
                            terminated = true;
                            break;
                        }
                    }
                    CallTarget::Unsupported => {
                        emit_jump_err_check_cu(ir, EXIT_UNSUPPORTED_INSN, pending_insns, tmp);
                        terminated = true;
                        break;
                    }
                }
                pc += insn.slots;
                continue;
            }

            if insn.op == ebpf::CALL_REG {
                for r in 0..=5 {
                    const_regs[r] = None;
                    r10_off_regs[r] = None;
                }
                stats.indirect_calls += 1;
                emit_cu_check_and_deduct(ir, pending_insns, pc, tmp);
                pending_insns = 0;
                let reg_idx = if version.callx_uses_src_reg() {
                    insn.src
                } else if version.callx_uses_dst_reg() {
                    insn.dst
                } else {
                    (insn.imm as u8) & 0x0f
                };
                emit_indirect_call(
                    ir,
                    reg_idx,
                    cc_info,
                    max_call_depth,
                    has_arg10,
                    pc,
                    tmp,
                );
                pc += insn.slots;
                continue;
            }

            // 5. ALU / PQR / Endianness
            emit_alu(ir, &insn, version, pc, pending_insns, tmp);
            if insn.op == ebpf::MOV64_IMM {
                const_regs[insn.dst as usize] = Some(insn.imm as u64);
                r10_off_regs[insn.dst as usize] = None;
            } else if insn.op == ebpf::MOV32_IMM {
                const_regs[insn.dst as usize] = Some((insn.imm as u32) as u64);
                r10_off_regs[insn.dst as usize] = None;
            } else if insn.op == ebpf::MOV64_REG {
                const_regs[insn.dst as usize] = const_regs[insn.src as usize];
                r10_off_regs[insn.dst as usize] = r10_off_regs[insn.src as usize];
            } else if insn.op == ebpf::ADD64_IMM {
                const_regs[insn.dst as usize] =
                    const_regs[insn.dst as usize].map(|v| v.wrapping_add(insn.imm as u64));
                r10_off_regs[insn.dst as usize] = r10_off_regs[insn.dst as usize].and_then(|o| {
                    <i32 as std::convert::TryFrom<i64>>::try_from(insn.imm)
                        .ok()
                        .and_then(|d| o.checked_add(d))
                });
            } else if insn.op == ebpf::SUB64_IMM {
                const_regs[insn.dst as usize] =
                    const_regs[insn.dst as usize].map(|v| v.wrapping_sub(insn.imm as u64));
                r10_off_regs[insn.dst as usize] = r10_off_regs[insn.dst as usize].and_then(|o| {
                    <i32 as std::convert::TryFrom<i64>>::try_from(insn.imm)
                        .ok()
                        .and_then(|d| o.checked_sub(d))
                });
            } else if (insn.dst as usize) < 11 {
                const_regs[insn.dst as usize] = None;
                r10_off_regs[insn.dst as usize] = None;
            }
            pc += insn.slots;
        }

        if !terminated {
            emit_jump_err_check_cu(ir, EXIT_EXECUTION_OVERRUN, pending_insns, tmp);
        }
    }

    // Single shared error return block per function
    let _ = writeln!(ir, "fn_err:");
    if local_frame_bytes > 0 {
        let _ = writeln!(
            ir,
            "  call void @llvm.lifetime.end.p0(i64 {}, ptr %local_frame)",
            local_frame_bytes
        );
    }
    let _ = writeln!(ir, "  %ec_final = load i32, ptr %err_code, align 4");
    let _ = writeln!(ir, "  %cu_final = load i64, ptr %err_cu, align 8");
    let _ = writeln!(ir, "  %er1 = insertvalue %FnRet {{ i64 0, i64 0, i32 0 }}, i64 %cu_final, 1");
    let _ = writeln!(ir, "  %er2 = insertvalue %FnRet %er1, i32 %ec_final, 2");
    let _ = writeln!(ir, "  ret %FnRet %er2");
    let _ = writeln!(ir, "}}\n");
}

fn width_to_llvm_ty(width: u8) -> &'static str {
    match width {
        1 => "i8",
        2 => "i16",
        4 => "i32",
        _ => "i64",
    }
}

fn zext_to_i64(ir: &mut String, val: &str, width: u8, tmp: &mut usize) -> String {
    if width == 8 {
        val.to_string()
    } else {
        let out = next_tmp(tmp);
        let _ = writeln!(ir, "  {} = zext {} {} to i64", out, width_to_llvm_ty(width), val);
        out
    }
}

fn trunc_from_i64(ir: &mut String, val: &str, width: u8, tmp: &mut usize) -> String {
    if width == 8 {
        val.to_string()
    } else {
        let out = next_tmp(tmp);
        let _ = writeln!(ir, "  {} = trunc i64 {} to {}", out, val, width_to_llvm_ty(width));
        out
    }
}

fn load_reg(ir: &mut String, reg: u8, tmp: &mut usize) -> String {
    let v = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = load i64, ptr %reg_{}, align 8", v, reg);
    v
}

fn emit_cu_deduct_only(ir: &mut String, insns: i64, tmp: &mut usize) {
    if insns == 0 {
        return;
    }
    let c0 = next_tmp(tmp);
    let c1 = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, insns);
    let _ = writeln!(ir, "  store i64 {}, ptr %cu_slot, align 8", c1);
}

fn emit_cu_check_and_deduct(ir: &mut String, insns: i64, pc: usize, tmp: &mut usize) {
    if insns == 0 {
        return;
    }
    let c0 = next_tmp(tmp);
    let c1 = next_tmp(tmp);
    let oom = next_tmp(tmp);
    let ok_lbl = format!("cuok_{}_{}", pc, *tmp);
    let bad_lbl = format!("cuom_{}_{}", pc, *tmp);
    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, insns);
    let _ = writeln!(ir, "  store i64 {}, ptr %cu_slot, align 8", c1);
    let _ = writeln!(ir, "  {} = icmp slt i64 {}, 0", oom, c1);
    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !0", oom, bad_lbl, ok_lbl);
    let _ = writeln!(ir, "{}:", bad_lbl);
    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", EXIT_EXCEEDED_MAX_INSNS);
    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", c1);
    let _ = writeln!(ir, "  br label %fn_err");
    let _ = writeln!(ir, "{}:", ok_lbl);
}

fn emit_jump_err_check_cu(ir: &mut String, code: i32, pending_insns: i64, tmp: &mut usize) {
    let c0 = next_tmp(tmp);
    let c1 = next_tmp(tmp);
    let oom = next_tmp(tmp);
    let sel = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, pending_insns);
    let _ = writeln!(ir, "  {} = icmp slt i64 {}, 0", oom, c1);
    let _ = writeln!(
        ir,
        "  {} = select i1 {}, i32 {}, i32 {}",
        sel, oom, EXIT_EXCEEDED_MAX_INSNS, code
    );
    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", sel);
    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", c1);
    let _ = writeln!(ir, "  br label %fn_err");
}

#[allow(clippy::too_many_arguments)]
fn emit_internal_call(
    ir: &mut String,
    target_pc: usize,
    cc_info: &CallingConvInfo,
    max_call_depth: u64,
    has_arg10: bool,
    pc: usize,
    tmp: &mut usize,
    cold_tier1_idx: Option<usize>,
) {
    let t_extra_in = cc_info.extra_in.get(&target_pc).copied().unwrap_or(0);
    let t_ret_mask = cc_info.multi_ret.get(&target_pc).copied().unwrap_or(0);
    let t_arg_mask = cc_info.live_args.get(&target_pc).copied().unwrap_or(0);
    let next_d = next_tmp(tmp);
    let ok_d = next_tmp(tmp);
    let ok_lbl = format!("cok_{}_{}", pc, *tmp);
    let bad_lbl = format!("cdp_{}_{}", pc, *tmp);
    let cont_lbl = format!("ccn_{}_{}", pc, *tmp);
    let err_lbl = format!("cer_{}_{}", pc, *tmp);

    let _ = writeln!(ir, "  {} = add i64 %depth, 1", next_d);
    let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", ok_d, next_d, max_call_depth);
    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", ok_d, ok_lbl, bad_lbl);
    let _ = writeln!(ir, "{}:", bad_lbl);
    emit_jump_err_check_cu(ir, EXIT_CALL_DEPTH_EXCEEDED, 0, tmp);

    let _ = writeln!(ir, "{}:", ok_lbl);
    if t_extra_in != 0 {
        for (slot_i, &r) in EXTRA_IN_REGS.iter().enumerate() {
            if (t_extra_in & (1u16 << r)) != 0 {
                let rv = load_reg(ir, r, tmp);
                let p = next_tmp(tmp);
                let _ = writeln!(
                    ir,
                    "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 15, i64 {}",
                    p, slot_i
                );
                let _ = writeln!(ir, "  store i64 {}, ptr {}, align 8", rv, p);
            }
        }
    }
    let cu = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", cu);
    let mut call_args = format!("ptr %ctx, i64 {}, i64 {}", cu, next_d);
    for r in fn_param_regs(t_arg_mask, has_arg10) {
        let rv = load_reg(ir, r, tmp);
        let _ = write!(call_args, ", i64 {}", rv);
    }
    let res = next_tmp(tmp);
    if let Some(t1_idx) = cold_tier1_idx {
        let p_tbl = next_tmp(tmp);
        let tbl = next_tmp(tmp);
        let p_fn = next_tmp(tmp);
        let fn_v = next_tmp(tmp);
        let _ = writeln!(
            ir,
            "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 12",
            p_tbl
        );
        let _ = writeln!(
            ir,
            "  {} = load ptr, ptr {}, align 8, !alias.scope !10, !noalias !20",
            tbl, p_tbl
        );
        let _ = writeln!(
            ir,
            "  {} = getelementptr inbounds ptr, ptr {}, i64 {}",
            p_fn, tbl, t1_idx
        );
        let _ = writeln!(ir, "  {} = load ptr, ptr {}, align 8", fn_v, p_fn);
        let _ = writeln!(
            ir,
            "  {} = call fastcc %FnRet {}({}) cold",
            res, fn_v, call_args
        );
    } else {
        let _ = writeln!(
            ir,
            "  {} = call fastcc %FnRet @sbpf_fn_{}({})",
            res, target_pc, call_args
        );
    }
    let cu_v = next_tmp(tmp);
    let ec_v = next_tmp(tmp);
    let is_ok = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = extractvalue %FnRet {}, 1", cu_v, res);
    let _ = writeln!(ir, "  {} = extractvalue %FnRet {}, 2", ec_v, res);
    let _ = writeln!(ir, "  store i64 {}, ptr %cu_slot, align 8", cu_v);
    let _ = writeln!(ir, "  {} = icmp eq i32 {}, 0", is_ok, ec_v);
    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", is_ok, cont_lbl, err_lbl);
    let _ = writeln!(ir, "{}:", err_lbl);
    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", ec_v);
    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", cu_v);
    let _ = writeln!(ir, "  br label %fn_err");
    let _ = writeln!(ir, "{}:", cont_lbl);
    let rv0 = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = extractvalue %FnRet {}, 0", rv0, res);
    let _ = writeln!(ir, "  store i64 {}, ptr %reg_0, align 8", rv0);
    if t_ret_mask != 0 {
        for r in 1u8..=5 {
            if (t_ret_mask & (1u8 << r)) != 0 {
                let p = next_tmp(tmp);
                let rv = next_tmp(tmp);
                let _ = writeln!(
                    ir,
                    "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 14, i64 {}",
                    p,
                    r - 1
                );
                let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8", rv, p);
                let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", rv, r);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_indirect_call(
    ir: &mut String,
    reg_idx: u8,
    cc_info: &CallingConvInfo,
    max_call_depth: u64,
    has_arg10: bool,
    pc: usize,
    tmp: &mut usize,
) {
    let next_d = next_tmp(tmp);
    let ok_d = next_tmp(tmp);
    let ok_lbl = format!("icok_{}_{}", pc, *tmp);
    let bad_lbl = format!("icdp_{}_{}", pc, *tmp);
    let cont_lbl = format!("iccn_{}_{}", pc, *tmp);
    let err_lbl = format!("icer_{}_{}", pc, *tmp);

    let _ = writeln!(ir, "  {} = add i64 %depth, 1", next_d);
    let _ = writeln!(ir, "  {} = icmp ult i64 {}, {}", ok_d, next_d, max_call_depth);
    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", ok_d, ok_lbl, bad_lbl);
    let _ = writeln!(ir, "{}:", bad_lbl);
    emit_jump_err_check_cu(ir, EXIT_CALL_DEPTH_EXCEEDED, 0, tmp);

    let _ = writeln!(ir, "{}:", ok_lbl);
    let target_v = load_reg(ir, reg_idx, tmp);
    if cc_info.any_extra_in != 0 {
        for (slot_i, &r) in EXTRA_IN_REGS.iter().enumerate() {
            if (cc_info.any_extra_in & (1u16 << r)) != 0 {
                let rv = load_reg(ir, r, tmp);
                let p = next_tmp(tmp);
                let _ = writeln!(
                    ir,
                    "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 15, i64 {}",
                    p, slot_i
                );
                let _ = writeln!(ir, "  store i64 {}, ptr {}, align 8", rv, p);
            }
        }
    }
    let r1 = load_reg(ir, 1, tmp);
    let r2 = load_reg(ir, 2, tmp);
    let r3 = load_reg(ir, 3, tmp);
    let r4 = load_reg(ir, 4, tmp);
    let r5 = load_reg(ir, 5, tmp);
    let cu = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", cu);
    let res = next_tmp(tmp);
    if has_arg10 {
        let r10 = load_reg(ir, 10, tmp);
        let _ = writeln!(
            ir,
            "  {} = call fastcc %FnRet @condor_call_reg(ptr %ctx, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
            res, target_v, cu, next_d, r1, r2, r3, r4, r5, r10
        );
    } else {
        let _ = writeln!(
            ir,
            "  {} = call fastcc %FnRet @condor_call_reg(ptr %ctx, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
            res, target_v, cu, next_d, r1, r2, r3, r4, r5
        );
    }
    let cu_v = next_tmp(tmp);
    let ec_v = next_tmp(tmp);
    let is_ok = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = extractvalue %FnRet {}, 1", cu_v, res);
    let _ = writeln!(ir, "  {} = extractvalue %FnRet {}, 2", ec_v, res);
    let _ = writeln!(ir, "  store i64 {}, ptr %cu_slot, align 8", cu_v);
    let _ = writeln!(ir, "  {} = icmp eq i32 {}, 0", is_ok, ec_v);
    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", is_ok, cont_lbl, err_lbl);
    let _ = writeln!(ir, "{}:", err_lbl);
    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", ec_v);
    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", cu_v);
    let _ = writeln!(ir, "  br label %fn_err");
    let _ = writeln!(ir, "{}:", cont_lbl);
    let rv0 = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = extractvalue %FnRet {}, 0", rv0, res);
    let _ = writeln!(ir, "  store i64 {}, ptr %reg_0, align 8", rv0);
    if cc_info.call_reg_multi_ret != 0 {
        for r in 1u8..=5 {
            if (cc_info.call_reg_multi_ret & (1u8 << r)) != 0 {
                let p = next_tmp(tmp);
                let rv = next_tmp(tmp);
                let _ = writeln!(
                    ir,
                    "  {} = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 14, i64 {}",
                    p,
                    r - 1
                );
                let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8", rv, p);
                let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", rv, r);
            }
        }
    }
}

fn emit_syscall_invoke(
    ir: &mut String,
    syscall_idx: u32,
    pending_insns: i64,
    pc: usize,
    tmp: &mut usize,
) {
    let c0 = next_tmp(tmp);
    let c1 = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = load i64, ptr %cu_slot, align 8", c0);
    let _ = writeln!(ir, "  {} = sub i64 {}, {}", c1, c0, pending_insns);
    let r1 = load_reg(ir, 1, tmp);
    let r2 = load_reg(ir, 2, tmp);
    let r3 = load_reg(ir, 3, tmp);
    let r4 = load_reg(ir, 4, tmp);
    let r5 = load_reg(ir, 5, tmp);
    let res = next_tmp(tmp);
    let _ = writeln!(
        ir,
        "  {} = call fastcc {{ i64, i64, i32 }} @condor_syscall(ptr %ctx, i32 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
        res, syscall_idx, r1, r2, r3, r4, r5, c1
    );
    let r0_v = next_tmp(tmp);
    let cu_v = next_tmp(tmp);
    let ec_v = next_tmp(tmp);
    let is_ok = next_tmp(tmp);
    let ok_lbl = format!("syok_{}_{}", pc, *tmp);
    let err_lbl = format!("syer_{}_{}", pc, *tmp);
    let _ = writeln!(ir, "  {} = extractvalue {{ i64, i64, i32 }} {}, 0", r0_v, res);
    let _ = writeln!(ir, "  {} = extractvalue {{ i64, i64, i32 }} {}, 1", cu_v, res);
    let _ = writeln!(ir, "  {} = extractvalue {{ i64, i64, i32 }} {}, 2", ec_v, res);
    let _ = writeln!(ir, "  store i64 {}, ptr %cu_slot, align 8", cu_v);
    let _ = writeln!(ir, "  {} = icmp eq i32 {}, 0", is_ok, ec_v);
    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !1", is_ok, ok_lbl, err_lbl);
    let _ = writeln!(ir, "{}:", err_lbl);
    let _ = writeln!(ir, "  store i32 {}, ptr %err_code, align 4", ec_v);
    let _ = writeln!(ir, "  store i64 {}, ptr %err_cu, align 8", cu_v);
    let _ = writeln!(ir, "  br label %fn_err");
    let _ = writeln!(ir, "{}:", ok_lbl);
    let _ = writeln!(ir, "  store i64 {}, ptr %reg_0, align 8", r0_v);
}

fn emit_alu(
    ir: &mut String,
    insn: &DecodedInsn,
    version: SBPFVersion,
    pc: usize,
    pending_insns: i64,
    tmp: &mut usize,
) {
    let cls = insn.op & 0x07;
    let is_reg = (insn.op & ebpf::BPF_X) != 0;
    let hi = insn.op & 0xf0;

    // PQR class (SBPFv2)
    if cls == ebpf::BPF_PQR && version.enable_pqr() {
        let is_64 = (insn.op & 0x10) != 0;
        let pqr_op = insn.op & 0xe0;
        let dst64 = load_reg(ir, insn.dst, tmp);
        let rhs64 = if is_reg {
            load_reg(ir, insn.src, tmp)
        } else {
            let unsigned_imm64 = is_64 && matches!(pqr_op, 0x20 | 0x40 | 0x60);
            if unsigned_imm64 {
                format!("{}", (insn.imm as u32) as u64)
            } else {
                format!("{}", insn.imm)
            }
        };
        let res64 = match (pqr_op, is_64) {
            (ebpf::BPF_LMUL, true) => binop(ir, "mul", "i64", &dst64, &rhs64, tmp),
            (ebpf::BPF_LMUL, false) => {
                let d32 = next_tmp(tmp);
                let r32 = next_tmp(tmp);
                let m32 = next_tmp(tmp);
                let ext = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = trunc i64 {} to i32", d32, dst64);
                let _ = writeln!(ir, "  {} = trunc i64 {} to i32", r32, rhs64);
                let _ = writeln!(ir, "  {} = mul i32 {}, {}", m32, d32, r32);
                let _ = writeln!(ir, "  {} = zext i32 {} to i64", ext, m32);
                ext
            }
            (ebpf::BPF_UHMUL, true) => {
                let d128 = next_tmp(tmp);
                let r128 = next_tmp(tmp);
                let m128 = next_tmp(tmp);
                let sh = next_tmp(tmp);
                let out = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = zext i64 {} to i128", d128, dst64);
                let _ = writeln!(ir, "  {} = zext i64 {} to i128", r128, rhs64);
                let _ = writeln!(ir, "  {} = mul i128 {}, {}", m128, d128, r128);
                let _ = writeln!(ir, "  {} = lshr i128 {}, 64", sh, m128);
                let _ = writeln!(ir, "  {} = trunc i128 {} to i64", out, sh);
                out
            }
            (ebpf::BPF_SHMUL, true) => {
                let d128 = next_tmp(tmp);
                let r128 = next_tmp(tmp);
                let m128 = next_tmp(tmp);
                let sh = next_tmp(tmp);
                let out = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = sext i64 {} to i128", d128, dst64);
                let _ = writeln!(ir, "  {} = sext i64 {} to i128", r128, rhs64);
                let _ = writeln!(ir, "  {} = mul i128 {}, {}", m128, d128, r128);
                let _ = writeln!(ir, "  {} = lshr i128 {}, 64", sh, m128);
                let _ = writeln!(ir, "  {} = trunc i128 {} to i64", out, sh);
                out
            }
            (ebpf::BPF_UDIV, is64)
            | (ebpf::BPF_UREM, is64)
            | (ebpf::BPF_SDIV, is64)
            | (ebpf::BPF_SREM, is64) => {
                let is_signed = matches!(pqr_op, ebpf::BPF_SDIV | ebpf::BPF_SREM);
                let is_rem = matches!(pqr_op, ebpf::BPF_UREM | ebpf::BPF_SREM);
                emit_checked_div_rem(
                    ir,
                    &dst64,
                    &rhs64,
                    is64,
                    is_signed,
                    is_rem,
                    pc,
                    pending_insns,
                    tmp,
                )
            }
            _ => {
                eprintln!("[CONDOR WARN] unhandled PQR op={:#x} pc={}", insn.op, pc);
                dst64
            }
        };
        let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", res64, insn.dst);
        return;
    }

    // Endianness swaps: LE (0xd4) / BE (0xdc)
    if (insn.op == ebpf::LE && !version.disable_le()) || insn.op == ebpf::BE {
        let dst64 = load_reg(ir, insn.dst, tmp);
        let is_be = insn.op == ebpf::BE;
        let out = match insn.imm {
            16 => {
                let t = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = trunc i64 {} to i16", t, dst64);
                let s = if is_be {
                    let b = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = call i16 @llvm.bswap.i16(i16 {})", b, t);
                    b
                } else {
                    t
                };
                let z = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = zext i16 {} to i64", z, s);
                z
            }
            32 => {
                let t = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = trunc i64 {} to i32", t, dst64);
                let s = if is_be {
                    let b = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = call i32 @llvm.bswap.i32(i32 {})", b, t);
                    b
                } else {
                    t
                };
                let z = next_tmp(tmp);
                let _ = writeln!(ir, "  {} = zext i32 {} to i64", z, s);
                z
            }
            64 => {
                if is_be {
                    let b = next_tmp(tmp);
                    let _ = writeln!(ir, "  {} = call i64 @llvm.bswap.i64(i64 {})", b, dst64);
                    b
                } else {
                    dst64
                }
            }
            _ => dst64,
        };
        let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", out, insn.dst);
        return;
    }

    let is_64 = cls == ebpf::BPF_ALU64_STORE;
    let dst64 = load_reg(ir, insn.dst, tmp);
    let rhs64 = if is_reg {
        load_reg(ir, insn.src, tmp)
    } else {
        format!("{}", insn.imm)
    };

    if is_64 {
        let out = match hi {
            ebpf::BPF_MOV => rhs64,
            ebpf::BPF_NEG => binop(ir, "sub", "i64", "0", &dst64, tmp),
            ebpf::BPF_ADD => binop(ir, "add", "i64", &dst64, &rhs64, tmp),
            ebpf::BPF_SUB => {
                if !is_reg && version.swap_sub_reg_imm_operands() {
                    binop(ir, "sub", "i64", &rhs64, &dst64, tmp)
                } else {
                    binop(ir, "sub", "i64", &dst64, &rhs64, tmp)
                }
            }
            ebpf::BPF_MUL => binop(ir, "mul", "i64", &dst64, &rhs64, tmp),
            ebpf::BPF_OR => binop(ir, "or", "i64", &dst64, &rhs64, tmp),
            ebpf::BPF_AND => binop(ir, "and", "i64", &dst64, &rhs64, tmp),
            ebpf::BPF_XOR => binop(ir, "xor", "i64", &dst64, &rhs64, tmp),
            ebpf::BPF_LSH => {
                let sh = binop(ir, "and", "i64", &rhs64, "63", tmp);
                binop(ir, "shl", "i64", &dst64, &sh, tmp)
            }
            ebpf::BPF_RSH => {
                let sh = binop(ir, "and", "i64", &rhs64, "63", tmp);
                binop(ir, "lshr", "i64", &dst64, &sh, tmp)
            }
            ebpf::BPF_ARSH => {
                let sh = binop(ir, "and", "i64", &rhs64, "63", tmp);
                binop(ir, "ashr", "i64", &dst64, &sh, tmp)
            }
            ebpf::BPF_DIV => emit_checked_div_rem(
                ir,
                &dst64,
                &rhs64,
                true,
                false,
                false,
                pc,
                pending_insns,
                tmp,
            ),
            ebpf::BPF_MOD => emit_checked_div_rem(
                ir,
                &dst64,
                &rhs64,
                true,
                false,
                true,
                pc,
                pending_insns,
                tmp,
            ),
            _ => {
                eprintln!("[CONDOR WARN] unhandled ALU64 op={:#x} ver={:?} pc={}", insn.op, version, pc);
                dst64
            }
        };
        let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", out, insn.dst);
    } else {
        // ALU32
        let d32 = next_tmp(tmp);
        let r32 = next_tmp(tmp);
        let _ = writeln!(ir, "  {} = trunc i64 {} to i32", d32, dst64);
        let _ = writeln!(ir, "  {} = trunc i64 {} to i32", r32, rhs64);

        let res32 = match hi {
            ebpf::BPF_MOV => r32.clone(),
            ebpf::BPF_NEG => binop(ir, "sub", "i32", "0", &d32, tmp),
            ebpf::BPF_ADD => binop(ir, "add", "i32", &d32, &r32, tmp),
            ebpf::BPF_SUB => {
                if !is_reg && version.swap_sub_reg_imm_operands() {
                    binop(ir, "sub", "i32", &r32, &d32, tmp)
                } else {
                    binop(ir, "sub", "i32", &d32, &r32, tmp)
                }
            }
            ebpf::BPF_MUL => binop(ir, "mul", "i32", &d32, &r32, tmp),
            ebpf::BPF_OR => binop(ir, "or", "i32", &d32, &r32, tmp),
            ebpf::BPF_AND => binop(ir, "and", "i32", &d32, &r32, tmp),
            ebpf::BPF_XOR => binop(ir, "xor", "i32", &d32, &r32, tmp),
            ebpf::BPF_LSH => {
                let sh = binop(ir, "and", "i32", &r32, "31", tmp);
                binop(ir, "shl", "i32", &d32, &sh, tmp)
            }
            ebpf::BPF_RSH => {
                let sh = binop(ir, "and", "i32", &r32, "31", tmp);
                binop(ir, "lshr", "i32", &d32, &sh, tmp)
            }
            ebpf::BPF_ARSH => {
                let sh = binop(ir, "and", "i32", &r32, "31", tmp);
                binop(ir, "ashr", "i32", &d32, &sh, tmp)
            }
            ebpf::BPF_DIV => {
                let q = emit_checked_div_rem(
                    ir,
                    &dst64,
                    &rhs64,
                    false,
                    false,
                    false,
                    pc,
                    pending_insns,
                    tmp,
                );
                let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", q, insn.dst);
                return;
            }
            ebpf::BPF_MOD => {
                let q = emit_checked_div_rem(
                    ir,
                    &dst64,
                    &rhs64,
                    false,
                    false,
                    true,
                    pc,
                    pending_insns,
                    tmp,
                );
                let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", q, insn.dst);
                return;
            }
            _ => {
                eprintln!("[CONDOR WARN] unhandled ALU32 op={:#x} ver={:?} pc={}", insn.op, version, pc);
                d32
            }
        };

        let out64 = next_tmp(tmp);
        let do_sext = if version.explicit_sign_extension_of_results() {
            hi == ebpf::BPF_MOV && is_reg
        } else {
            matches!(hi, ebpf::BPF_ADD | ebpf::BPF_SUB | ebpf::BPF_MUL)
        };
        if do_sext {
            let _ = writeln!(ir, "  {} = sext i32 {} to i64", out64, res32);
        } else {
            let _ = writeln!(ir, "  {} = zext i32 {} to i64", out64, res32);
        }
        let _ = writeln!(ir, "  store i64 {}, ptr %reg_{}, align 8", out64, insn.dst);
    }
}

fn binop(ir: &mut String, op: &str, ty: &str, a: &str, b: &str, tmp: &mut usize) -> String {
    let r = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = {} {} {}, {}", r, op, ty, a, b);
    r
}

#[allow(clippy::too_many_arguments)]
fn emit_checked_div_rem(
    ir: &mut String,
    dst64: &str,
    rhs64: &str,
    is_64: bool,
    is_signed: bool,
    is_rem: bool,
    pc: usize,
    pending_insns: i64,
    tmp: &mut usize,
) -> String {
    let ty = if is_64 { "i64" } else { "i32" };
    let (lhs, rhs) = if is_64 {
        (dst64.to_string(), rhs64.to_string())
    } else {
        let l = next_tmp(tmp);
        let r = next_tmp(tmp);
        let _ = writeln!(ir, "  {} = trunc i64 {} to i32", l, dst64);
        let _ = writeln!(ir, "  {} = trunc i64 {} to i32", r, rhs64);
        (l, r)
    };

    let is_zero = next_tmp(tmp);
    let z_lbl = format!("dvz_{}_{}", pc, *tmp);
    let nz_lbl = format!("dvnz_{}_{}", pc, *tmp);
    let _ = writeln!(ir, "  {} = icmp eq {} {}, 0", is_zero, ty, rhs);
    let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !0", is_zero, z_lbl, nz_lbl);
    let _ = writeln!(ir, "{}:", z_lbl);
    emit_jump_err_check_cu(ir, EXIT_DIVIDE_BY_ZERO, pending_insns, tmp);
    let _ = writeln!(ir, "{}:", nz_lbl);

    if is_signed {
        let min_val = if is_64 { "-9223372036854775808" } else { "-2147483648" };
        let c1 = next_tmp(tmp);
        let c2 = next_tmp(tmp);
        let ovf = next_tmp(tmp);
        let ovf_lbl = format!("dvov_{}_{}", pc, *tmp);
        let ok_lbl = format!("dvok_{}_{}", pc, *tmp);
        let _ = writeln!(ir, "  {} = icmp eq {} {}, {}", c1, ty, lhs, min_val);
        let _ = writeln!(ir, "  {} = icmp eq {} {}, -1", c2, ty, rhs);
        let _ = writeln!(ir, "  {} = and i1 {}, {}", ovf, c1, c2);
        let _ = writeln!(ir, "  br i1 {}, label %{}, label %{}, !prof !0", ovf, ovf_lbl, ok_lbl);
        let _ = writeln!(ir, "{}:", ovf_lbl);
        emit_jump_err_check_cu(ir, EXIT_DIVIDE_OVERFLOW, pending_insns, tmp);
        let _ = writeln!(ir, "{}:", ok_lbl);
    }

    let op = match (is_signed, is_rem) {
        (false, false) => "udiv",
        (false, true) => "urem",
        (true, false) => "sdiv",
        (true, true) => "srem",
    };
    let q = next_tmp(tmp);
    let _ = writeln!(ir, "  {} = {} {} {}, {}", q, op, ty, lhs, rhs);
    if is_64 {
        q
    } else {
        let ext = next_tmp(tmp);
        let _ = writeln!(ir, "  {} = zext i32 {} to i64", ext, q);
        ext
    }
}

fn emit_entry_wrapper(
    ir: &mut String,
    entry_pc: usize,
    cc_info: &CallingConvInfo,
    has_arg10: bool,
    func_entries: &BTreeSet<usize>,
    has_call_reg: bool,
) {
    let _ = writeln!(
        ir,
        "define dllexport i32 @condor_entry(ptr nocapture %ctx, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5) {{"
    );
    let _ = writeln!(ir, "entry:");
    let _ = writeln!(ir, "  %p_cu = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 2");
    let _ = writeln!(ir, "  %cu0 = load i64, ptr %p_cu, align 8");
    let entry_arg_mask = cc_info.live_args.get(&entry_pc).copied().unwrap_or(0);
    if has_arg10 && (entry_arg_mask & (1u16 << 10)) != 0 {
        let _ = writeln!(ir, "  %p_r10 = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 4");
        let _ = writeln!(ir, "  %r10 = load i64, ptr %p_r10, align 8");
    }
    let mut call_args = String::from("ptr %ctx, i64 %cu0, i64 0");
    for r in fn_param_regs(entry_arg_mask, has_arg10) {
        let _ = write!(call_args, ", i64 %r{}", r);
    }
    let _ = writeln!(
        ir,
        "  %res = call fastcc %FnRet @sbpf_fn_{}({})",
        entry_pc, call_args
    );
    let _ = writeln!(ir, "  %r0 = extractvalue %FnRet %res, 0");
    let _ = writeln!(ir, "  %cu1 = extractvalue %FnRet %res, 1");
    let _ = writeln!(ir, "  %ec = extractvalue %FnRet %res, 2");
    let _ = writeln!(ir, "  store i64 %cu1, ptr %p_cu, align 8");
    let _ = writeln!(ir, "  %p_r0 = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 3");
    let _ = writeln!(ir, "  store i64 %r0, ptr %p_r0, align 8");
    let _ = writeln!(ir, "  ret i32 %ec");
    let _ = writeln!(ir, "}}");

    // Export function pointer table when Peregrine Tier 2 is enabled so Tier 2 hot modules
    // can call cold Tier 1 functions directly with zero recompilation.
    if peregrine::is_enabled() {
        let _ = write!(
            ir,
            "\n@condor_fn_ptrs = constant [{} x ptr] [",
            func_entries.len()
        );
        for (i, &fpc) in func_entries.iter().enumerate() {
            if i > 0 {
                let _ = write!(ir, ", ");
            }
            let _ = write!(ir, "ptr @sbpf_fn_{}", fpc);
        }
        let _ = writeln!(ir, "]");
        if has_call_reg {
            let _ = writeln!(ir, "@condor_call_reg_ptr = constant ptr @condor_call_reg");
        } else {
            let _ = writeln!(ir, "@condor_call_reg_ptr = constant ptr null");
        }
    }
}

pub(crate) fn run_cmd_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    label: &str,
) -> Result<(), String> {
    let mut child = cmd
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {}", label, e))?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if status.success() {
                    return Ok(());
                }
                let mut err_buf = String::new();
                if let Some(mut se) = child.stderr.take() {
                    use std::io::Read;
                    let _ = se.read_to_string(&mut err_buf);
                }
                let snippet: String = err_buf.lines().take(5).collect::<Vec<_>>().join(" | ");
                return Err(format!("{} failed ({}): {}", label, status, snippet));
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("{} timed out after {}ms", label, timeout.as_millis()));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(format!("wait {}: {}", label, e)),
        }
    }
}

/// Lift, optimize with LLVM `opt`, lower to native x86-64 with `llc`, and load via `dlopen`.
pub fn compile_executable<C: ContextObject>(
    executable: &Executable<C>,
    opt_level: &str,
) -> Result<CondorCompiled, String> {
    let snapshot = ProgramSnapshot::from_executable(executable);
    compile_snapshot_with_opt(&snapshot, opt_level)
}

/// Compile a `ProgramSnapshot` using the configured optimization level (100% `Send + 'static`).
pub fn compile_snapshot(snapshot: &ProgramSnapshot) -> Result<CondorCompiled, String> {
    let opt_level = opt_level_from_env();
    compile_snapshot_with_opt(snapshot, &opt_level)
}

fn compile_snapshot_with_opt(
    snapshot: &ProgramSnapshot,
    opt_level: &str,
) -> Result<CondorCompiled, String> {
    let approx_insns = snapshot.text_bytes.len() / ebpf::INSN_SIZE;
    if let Ok(max_s) = std::env::var("CONDOR_MAX_INSNS") {
        if let Ok(max_n) = max_s.parse::<usize>() {
            if approx_insns > max_n {
                return Err(format!("skipped ({} insns > {})", approx_insns, max_n));
            }
        }
    }
    let timeout = Duration::from_millis(COMPILE_TIMEOUT_MS.load(Ordering::Relaxed));
    let t_total = Instant::now();

    let t0 = Instant::now();
    let lifted = lift_snapshot(snapshot);
    let lift_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let pid = std::process::id();
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_dir = std::env::temp_dir().join(format!("condor_{}_{}", pid, id));
    fs::create_dir_all(&temp_dir).map_err(|e| format!("mkdir: {}", e))?;

    let cleanup_err = |e: String| {
        let _ = fs::remove_dir_all(&temp_dir);
        e
    };

    let lib_so = temp_dir.join("out.so");
    let pass_arg = std::env::var("CONDOR_OPT_PASSES")
        .unwrap_or_else(|_| format!("-passes=default<{}>", opt_level));
    let inline_thr: Option<String> = if let Ok(thr) = std::env::var("CONDOR_INLINE_THRESHOLD") {
        Some(format!("-inline-threshold={}", thr))
    } else if approx_insns > 50_000 {
        Some("-inline-threshold=100".to_string())
    } else {
        None
    };
    let llc_flag = llc_opt_flag(opt_level);

    // 1 + 2. Run LLVM opt + llc in parallel across all IR shards
    let num_shards = lifted.llvm_ir_shards.len();
    let shard_results: Vec<Result<(PathBuf, f64, f64, usize), String>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = lifted
                .llvm_ir_shards
                .iter()
                .enumerate()
                .map(|(si, shard_ir)| {
                    let temp_dir = &temp_dir;
                    let pass_arg = &pass_arg;
                    let inline_thr = &inline_thr;
                    scope.spawn(move || -> Result<(PathBuf, f64, f64, usize), String> {
                        let raw_ll = temp_dir.join(format!("raw_{}.ll", si));
                        let opt_bc = temp_dir.join(format!("opt_{}.bc", si));
                        let obj_o = temp_dir.join(format!("out_{}.o", si));

                        fs::write(&raw_ll, shard_ir)
                            .map_err(|e| format!("write raw_{}.ll: {}", si, e))?;

                        let t1 = Instant::now();
                        let rem = timeout.saturating_sub(t_total.elapsed());
                        let mut opt_cmd = Command::new("opt");
                        opt_cmd.arg(pass_arg).arg("-mcpu=native");
                        if let Some(thr) = inline_thr {
                            opt_cmd.arg(thr);
                        }
                        opt_cmd.arg(&raw_ll).arg("-o").arg(&opt_bc);
                        run_cmd_with_timeout(&mut opt_cmd, rem, "opt")?;
                        let s_opt_ms = t1.elapsed().as_secs_f64() * 1000.0;

                        let t2 = Instant::now();
                        let rem = timeout.saturating_sub(t_total.elapsed());
                        let mut llc_cmd = Command::new("llc");
                        llc_cmd
                            .args([
                                llc_flag,
                                "-march=x86-64",
                                "-mcpu=native",
                                "-relocation-model=pic",
                                "-filetype=obj",
                            ])
                            .arg(&opt_bc)
                            .arg("-o")
                            .arg(&obj_o);
                        run_cmd_with_timeout(&mut llc_cmd, rem, "llc")?;
                        let s_llc_ms = t2.elapsed().as_secs_f64() * 1000.0;

                        let s_text = Command::new("size")
                            .arg(&obj_o)
                            .output()
                            .ok()
                            .and_then(|o| {
                                let s = String::from_utf8_lossy(&o.stdout);
                                s.lines()
                                    .nth(1)
                                    .and_then(|l| l.split_whitespace().next())
                                    .and_then(|n| n.parse::<usize>().ok())
                            })
                            .unwrap_or(0);

                        let _ = fs::remove_file(&raw_ll);
                        let _ = fs::remove_file(&opt_bc);
                        Ok((obj_o, s_opt_ms, s_llc_ms, s_text))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("shard panic".to_string())))
                .collect()
        });

    let mut obj_files = Vec::with_capacity(num_shards);
    let mut opt_ms = 0.0f64;
    let mut llc_ms = 0.0f64;
    let mut text_bytes = 0usize;
    for res in shard_results {
        let (obj_o, s_opt, s_llc, s_text) = res.map_err(cleanup_err)?;
        obj_files.push(obj_o);
        if s_opt > opt_ms {
            opt_ms = s_opt;
        }
        if s_llc > llc_ms {
            llc_ms = s_llc;
        }
        text_bytes += s_text;
    }

    // 3. Link all shard objects into one shared object & dlopen
    let t3 = Instant::now();
    let rem = timeout.saturating_sub(t_total.elapsed());
    let mut link_cmd = Command::new("clang");
    link_cmd.args(["-shared", "-O2", "-Wl,-z,noexecstack"]);
    for obj in &obj_files {
        link_cmd.arg(obj);
    }
    link_cmd.arg("-o").arg(&lib_so);
    run_cmd_with_timeout(&mut link_cmd, rem, "clang").map_err(cleanup_err)?;
    let link_ms = t3.elapsed().as_secs_f64() * 1000.0;

    for obj in &obj_files {
        let _ = fs::remove_file(obj);
    }

    let c_path = CString::new(lib_so.to_str().unwrap()).unwrap();
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(cleanup_err("dlopen failed".to_string()));
    }
    let sym_name = CString::new("condor_entry").unwrap();
    let sym = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
    if sym.is_null() {
        unsafe { libc::dlclose(handle) };
        return Err(cleanup_err("dlsym condor_entry failed".to_string()));
    }
    let entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32 =
        unsafe { std::mem::transmute(sym) };

    let mut tier1_fn_ptrs = Vec::new();
    let mut tier1_call_reg_ptr: *const c_void = std::ptr::null();
    if peregrine::is_enabled() {
        let fn_ptrs_sym = CString::new("condor_fn_ptrs").unwrap();
        let p = unsafe { libc::dlsym(handle, fn_ptrs_sym.as_ptr()) };
        if !p.is_null() {
            let slice = unsafe {
                std::slice::from_raw_parts(p as *const *const c_void, lifted.function_pcs.len())
            };
            tier1_fn_ptrs = slice.to_vec();
        }
        let cr_sym = CString::new("condor_call_reg_ptr").unwrap();
        let cr_p = unsafe { libc::dlsym(handle, cr_sym.as_ptr()) };
        if !cr_p.is_null() {
            tier1_call_reg_ptr = unsafe { *(cr_p as *const *const c_void) };
        }
    }

    Ok(CondorCompiled {
        stats: lifted.stats,
        lift_ms,
        opt_ms,
        llc_ms,
        link_ms,
        text_bytes,
        syscalls: lifted.syscalls,
        tier1_fn_ptrs,
        tier1_call_reg_ptr,
        meta: lifted.meta,
        budget_counted: false,
        lib_handle: handle,
        entry_fn,
        temp_dir,
    })
}
