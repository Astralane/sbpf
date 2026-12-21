//! Peregrine: Tier 2 (TurboFan-analog) feedback-guided speculative specializing JIT.
//!
//! Tier hierarchy:
//! - Tier 0: Parrot (Sparkplug) — instant copy-and-patch baseline
//! - Tier 1: Condor (Maglev) — whole-program static LLVM `-O2` JIT
//! - Tier 2: Peregrine (TurboFan) — per-(discriminator, input-shape) LLVM `-O3` JIT
//!
//! How Peregrine works:
//! 1. While a program executes in Condor Tier 1, `PeregrineSlot` collects lightweight
//!    feedback on `MM_INPUT_START` discriminators and account shapes (auto-inferring
//!    discriminator width `W ∈ {0, 1, 4, 8}`).
//! 2. When a hot discriminator crosses promotion thresholds, Peregrine traces a tiny
//!    window of matching invocations (`PEREGRINE_SAMPLE_CALLS`, default 8) through the
//!    exact sBPF interpreter to record:
//!    - Exact set of hot functions (`hot_fns`, typically 5-15% of the ELF)
//!    - Exact `CALL_REG` targets actually taken
//!    - Exact per-branch `(taken, not_taken)` counts (`!prof` PGO weights)
//!    - Invariant input shape (`ExactShape` or longest fixed `PrefixShape` + `DiscShape`)
//! 3. Peregrine lifts ONLY `hot_fns` into ONE single LLVM `-O3` module with:
//!    - Inline `ptr`-based `!alias.scope`/`!noalias` software MMU (zero `inttoptr`)
//!    - `.rodata` constant folding + `!invariant.load`
//!    - Entry `llvm.assume` constants for every guarded input field (100% sound under
//!      LLVM store-to-load forwarding, including writable `account.set_data_len()`)
//!    - Exact PGO `!prof` branch weights
//!    - Cold out-of-line delegation to Condor Tier 1's already-compiled `@sbpf_fn_*`
//!      (via `CondorCtx::tier1_fn_ptrs`) so rare/error/panic paths remain 100% sound
//!      with zero recompilation of dead handlers.

#![allow(missing_docs)]

use crate::{
    aviary::condor::{
        emit_cache_probe_miss_helpers, emit_condor_ctx_type_ir, emit_direct_syscall_helper,
        emit_function, fn_param_regs, invoke_condor_entry, invoke_condor_entry_verified,
        is_cond_jmp, is_load_op, is_store_op, run_cmd_with_timeout, CachePadded, CondorCompiled, CondorCtx, CondorSlot, LiftStats,
        ProgramSnapshot, COMPILE_TIMEOUT_MS, CONDOR_MAX_REGIONS, EXIT_CALL_OUTSIDE_TEXT,
        EXIT_EXCEEDED_MAX_INSNS, TELEMETRY_ENABLED,
    },
    ebpf,
    elf::Executable,
    interpreter::Interpreter,
    memory_region::HostBuffer,
    vm::{CallFrame, ContextObject, EbpfVm},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    convert::TryInto,
    ffi::{c_void, CString},
    fmt::Write as FmtWrite,
    fs,
    path::PathBuf,
    process::Command,
    sync::{
        atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

pub const MAX_PEREGRINE_ACCOUNTS: usize = 32;
pub const MAX_PERMITTED_DATA_INCREASE: u64 = 10_240;
pub const NON_DUP_MARKER: u8 = 0xFF;

static PEREGRINE_ENABLED: AtomicBool = AtomicBool::new(false);
static PEREGRINE_PROG_CU: AtomicU64 = AtomicU64::new(6_000_000);
static PEREGRINE_CAND_CU: AtomicU64 = AtomicU64::new(2_000_000);
static PEREGRINE_CAND_CALLS: AtomicU64 = AtomicU64::new(24);
static PEREGRINE_MAX_SPECS: AtomicU64 = AtomicU64::new(12);
static PEREGRINE_SAMPLE_CALLS: AtomicU64 = AtomicU64::new(8);

pub fn set_enabled(enabled: bool) {
    PEREGRINE_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn set_promote_cu(cand_cu: u64) {
    PEREGRINE_CAND_CU.store(cand_cu, Ordering::Relaxed);
    PEREGRINE_PROG_CU.store(cand_cu.saturating_mul(2), Ordering::Relaxed);
}

pub fn set_promote_calls(cand_calls: u64) {
    PEREGRINE_CAND_CALLS.store(cand_calls.max(1), Ordering::Relaxed);
}

pub fn set_sample_calls(sample_calls: u64) {
    PEREGRINE_SAMPLE_CALLS.store(sample_calls.max(1), Ordering::Relaxed);
}

pub fn set_max_specs(max_specs: u64) {
    PEREGRINE_MAX_SPECS.store(max_specs, Ordering::Relaxed);
}

#[inline(always)]
pub fn is_enabled() -> bool {
    PEREGRINE_ENABLED.load(Ordering::Relaxed)
}

pub fn set_thresholds(prog_cu: u64, cand_cu: u64, max_specs: usize, sample_calls: usize) {
    PEREGRINE_PROG_CU.store(prog_cu, Ordering::Relaxed);
    PEREGRINE_CAND_CU.store(cand_cu, Ordering::Relaxed);
    PEREGRINE_MAX_SPECS.store(max_specs as u64, Ordering::Relaxed);
    PEREGRINE_SAMPLE_CALLS.store(sample_calls.max(1) as u64, Ordering::Relaxed);
}

#[inline(always)]
pub fn shape_report_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("PEREGRINE_SHAPE_REPORT").is_ok())
}

const BUCKET_RO: u8 = 1 << 0;
const BUCKET_STK: u8 = 1 << 1;
const BUCKET_HEAP: u8 = 1 << 2;
const BUCKET_INP: u8 = 1 << 3;
const BUCKET_OTHER: u8 = 1 << 4;

#[inline(always)]
fn mono_mem_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("PEREGRINE_MONO_MEM").as_deref() != Ok("0"))
}

#[inline(always)]
fn inline_v0_stk_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("PEREGRINE_INLINE_V0_STK").as_deref() != Ok("0"))
}

// ============================================================================
// 1. Fast ABI::V1 `MM_INPUT_START` Parser & Entry Guards
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ParsedAccount {
    pub hdr_off: u32,
    pub dup: u8,
    pub is_signer: u8,
    pub is_writable: u8,
    pub is_executable: u8,
    pub pad4: u32,
    pub owner: [u8; 32],
    pub data_len: u64,
    pub rent_epoch: u64,
    pub rent_off: u32,
}

/// Zero-allocation stack representation of a serialized ABI::V1 `MM_INPUT_START` buffer.
/// Stores detailed metadata for the first `min(num_accounts, 32)` accounts and always
/// walks through all accounts (up to 255) to locate `ix_data` and `program_id`.
#[derive(Clone, Debug)]
pub struct ParsedInput {
    pub input_region_len: usize,
    pub num_accounts: u8,
    pub tracked_accounts: u8,
    pub accounts: [ParsedAccount; MAX_PEREGRINE_ACCOUNTS],
    pub ix_len_off: u32,
    pub ix_data_off: u32,
    pub ix_data_len: u32,
    pub disc8: [u8; 8],
    pub prog_id_off: u32,
    pub program_id: [u8; 32],
}

/// Minimal ultra-fast parse result for steady-state Tier 2 dispatch (~15 ns).
#[derive(Clone, Copy, Debug)]
pub struct FastDisc {
    pub num_accounts: u8,
    pub ix_len_off: u32,
    pub ix_data_off: u32,
    pub ix_data_len: u32,
    pub disc8: [u8; 8],
}

/// Return the single contiguous writable host slice backing `MM_INPUT_START` (bucket 4),
/// or `None` if bucket 4 is absent, read-only, gapped, or split into multiple regions.
#[inline(always)]
pub fn single_input_region_slice<'a, C: ContextObject>(
    vm: &'a mut EbpfVm<'_, C>,
) -> Option<&'a [u8]> {
    if vm.registers[1] != ebpf::MM_INPUT_START {
        return None;
    }
    let mut found: Option<(*const u8, usize)> = None;
    for r in vm.memory().get_regions() {
        if r.len() == 0 {
            continue;
        }
        let range = r.vm_addr_range();
        let b0 = range.start >> 32;
        let b1 = range.end.saturating_sub(1) >> 32;
        if b0 == 4 || b1 == 4 {
            if b0 != 4 || b1 != 4 || range.start != ebpf::MM_INPUT_START {
                return None;
            }
            if found.is_some() {
                return None;
            }
            match r.host_buffer() {
                HostBuffer::Mutable(p) => found = Some((p.cast::<u8>() as *const u8, r.len())),
                HostBuffer::Immutable(_) => return None,
            }
        }
    }
    let (ptr, len) = found?;
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Verifies bucket-2 stack invariants required by Peregrine Tier 2 (`!manual_stack_frame_bump`).
#[inline(always)]
fn verify_stack_for_peregrine<C: ContextObject>(
    executable: &Executable<C>,
    vm: &mut EbpfVm<'_, C>,
) -> bool {
    let version = executable.get_sbpf_version();
    if version.manual_stack_frame_bump() {
        return true;
    }
    let config = executable.get_config();
    let stack_frame_size = config.stack_frame_size as u64;
    if vm.registers[10] != ebpf::MM_STACK_START.saturating_add(stack_frame_size) {
        return false;
    }
    let stack_needed = (config.max_call_depth as u64).strict_mul(stack_frame_size);
    let regions = vm.memory().get_regions();
    // O(1) fast path: check the first 4 regions (bucket 2 stack is at index 1 in V0..V2 or 2 in V3).
    for r in &regions[..regions.len().min(4)] {
        let rlen = r.len();
        if rlen == 0 {
            continue;
        }
        let range = r.vm_addr_range();
        if range.start == ebpf::MM_STACK_START
            && (range.end.saturating_sub(1) >> 32) == 2
            && (rlen as u64) >= stack_needed
            && matches!(r.host_buffer(), HostBuffer::Mutable(_))
        {
            return true;
        }
    }
    if let Some((_, r)) = vm.memory().find_region(ebpf::MM_STACK_START) {
        let range = r.vm_addr_range();
        if range.start == ebpf::MM_STACK_START
            && (range.end.saturating_sub(1) >> 32) == 2
            && (r.len() as u64) >= stack_needed
            && matches!(r.host_buffer(), HostBuffer::Mutable(_))
        {
            return true;
        }
    }
    false
}

/// O(1) discriminator extraction working for BOTH direct-mapped Agave 5.0 inputs
/// (via `vm.registers[2]` = `instruction_data_offset` in the last bucket-4 region)
/// AND single-region inputs (`single_input_region_slice`).
#[inline(always)]
pub fn fast_extract_disc_from_vm<C: ContextObject>(vm: &mut EbpfVm<'_, C>) -> Option<FastDisc> {
    if vm.registers[1] != ebpf::MM_INPUT_START {
        return None;
    }
    let r2 = vm.registers[2];
    if (r2 >> 32) == 4 && r2 >= ebpf::MM_INPUT_START + 8 {
        let mem = vm.memory();
        let regions = mem.get_regions();
        // O(1) fast path: check `regions.last()` first (the trailing ix_data region in Agave
        // direct-mapped serialization), then fall back to O(1) `RegionIndex::find_region(r2 - 8)`.
        let candidate = regions
            .last()
            .filter(|r| {
                let range = r.vm_addr_range();
                r.len() > 0 && r2 >= range.start.saturating_add(8) && r2 <= range.end
            })
            .or_else(|| {
                mem.find_region(r2.strict_sub(8)).map(|(_, r)| r).filter(|r| {
                    let range = r.vm_addr_range();
                    r.len() > 0 && r2 >= range.start.saturating_add(8) && r2 <= range.end
                })
            });
        if let Some(r) = candidate {
            let rlen = r.len();
            let range = r.vm_addr_range();
            let ptr = match r.host_buffer() {
                HostBuffer::Mutable(p) => p.cast::<u8>() as *const u8,
                HostBuffer::Immutable(p) => p.cast::<u8>(),
            };
            let buf = unsafe { std::slice::from_raw_parts(ptr, rlen) };
            let ix_off = (r2.strict_sub(range.start)) as usize;
            let ix_len_off = ix_off.strict_sub(8);
            let ix_data_len_u64 = read_u64_le(buf, ix_len_off);
            if ix_data_len_u64 > (rlen.strict_sub(ix_off)) as u64 {
                return None;
            }
            let ix_data_len = ix_data_len_u64 as usize;
            let mut disc8 = [0u8; 8];
            let copy_n = ix_data_len.min(8);
            disc8[..copy_n].copy_from_slice(&buf[ix_off..ix_off.strict_add(copy_n)]);
            return Some(FastDisc {
                num_accounts: 0,
                ix_len_off: (r2.strict_sub(8).strict_sub(ebpf::MM_INPUT_START)) as u32,
                ix_data_off: (r2.strict_sub(ebpf::MM_INPUT_START)) as u32,
                ix_data_len: ix_data_len as u32,
                disc8,
            });
        }
    }
    single_input_region_slice(vm).and_then(fast_extract_disc)
}

/// Fast single-pass check for Tier 2 dispatch: verifies bucket 4 (`MM_INPUT_START`) AND
/// (for non-manual-stack versions) verifies `r10 == MM_STACK_START + frame_size` and bucket 2
/// (`MM_STACK_START`) is writable with at least `max_call_depth * stack_frame_size` bytes.
#[inline(always)]
fn fast_dispatch_input_slice<'a, C: ContextObject>(
    executable: &Executable<C>,
    vm: &'a mut EbpfVm<'_, C>,
) -> Option<&'a [u8]> {
    if vm.registers[1] != ebpf::MM_INPUT_START {
        return None;
    }
    let version = executable.get_sbpf_version();
    let config = executable.get_config();
    let need_stack_check = !version.manual_stack_frame_bump();
    let stack_frame_size = config.stack_frame_size as u64;
    let stack_needed = if need_stack_check {
        if vm.registers[10] != ebpf::MM_STACK_START.saturating_add(stack_frame_size) {
            return None;
        }
        (config.max_call_depth as u64).strict_mul(stack_frame_size)
    } else {
        0
    };

    let mut found_inp: Option<(*const u8, usize)> = None;
    let mut found_stk = !need_stack_check;
    for r in vm.memory().get_regions() {
        let rlen = r.len();
        if rlen == 0 {
            continue;
        }
        let range = r.vm_addr_range();
        let b0 = range.start >> 32;
        let b1 = range.end.saturating_sub(1) >> 32;
        if b0 == 4 || b1 == 4 {
            if b0 != 4 || b1 != 4 || range.start != ebpf::MM_INPUT_START {
                return None;
            }
            if found_inp.is_some() {
                return None;
            }
            match r.host_buffer() {
                HostBuffer::Mutable(p) => found_inp = Some((p.cast::<u8>() as *const u8, rlen)),
                HostBuffer::Immutable(_) => return None,
            }
        } else if need_stack_check && (b0 == 2 || b1 == 2) {
            if b0 == 2
                && b1 == 2
                && range.start == ebpf::MM_STACK_START
                && (rlen as u64) >= stack_needed
                && matches!(r.host_buffer(), HostBuffer::Mutable(_))
            {
                found_stk = true;
            }
        }
    }
    if !found_stk {
        return None;
    }
    let (ptr, len) = found_inp?;
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[inline(always)]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off.strict_add(4)].try_into().unwrap())
}

#[inline(always)]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off.strict_add(8)].try_into().unwrap())
}

/// Ultra-fast discriminator extraction (~15 ns, zero owner copies, handles up to 255 accounts).
#[inline(always)]
pub fn fast_extract_disc(buf: &[u8]) -> Option<FastDisc> {
    let blen = buf.len();
    if blen < 8 {
        return None;
    }
    let num_u64 = read_u64_le(buf, 0);
    if num_u64 > 255 {
        return None;
    }
    let num = num_u64 as usize;
    let mut cursor: usize = 8;
    for _ in 0..num {
        if cursor.strict_add(8) > blen {
            return None;
        }
        if buf[cursor] != NON_DUP_MARKER {
            cursor = cursor.strict_add(8);
        } else {
            if cursor.strict_add(88) > blen {
                return None;
            }
            let data_len = read_u64_le(buf, cursor.strict_add(80));
            let align_pad = data_len.wrapping_neg() & 7;
            let step = 88u64
                .checked_add(data_len)?
                .checked_add(MAX_PERMITTED_DATA_INCREASE)?
                .checked_add(align_pad)?
                .checked_add(8)?;
            let next = (cursor as u64).checked_add(step)?;
            if next > blen as u64 {
                return None;
            }
            cursor = next as usize;
        }
    }
    if cursor.strict_add(8) > blen || cursor > u32::MAX as usize {
        return None;
    }
    let ix_len_off = cursor as u32;
    let ix_data_len_u64 = read_u64_le(buf, cursor);
    let ix_data_off_u64 = (cursor as u64).checked_add(8)?;
    let end_u64 = ix_data_off_u64.checked_add(ix_data_len_u64)?.checked_add(32)?;
    if end_u64 > blen as u64 || ix_data_off_u64 > u32::MAX as u64 {
        return None;
    }
    let ix_data_off = ix_data_off_u64 as usize;
    let ix_data_len = ix_data_len_u64 as usize;
    let mut disc8 = [0u8; 8];
    let copy_n = ix_data_len.min(8);
    disc8[..copy_n].copy_from_slice(&buf[ix_data_off..ix_data_off.strict_add(copy_n)]);
    Some(FastDisc {
        num_accounts: num as u8,
        ix_len_off,
        ix_data_off: ix_data_off as u32,
        ix_data_len: ix_data_len as u32,
        disc8,
    })
}

/// Full ABI::V1 `MM_INPUT_START` header parser (zero heap allocations, handles up to 255 accounts).
pub fn parse_input_header(buf: &[u8]) -> Option<ParsedInput> {
    let blen = buf.len();
    if blen < 8 {
        return None;
    }
    let num_accounts_u64 = read_u64_le(buf, 0);
    if num_accounts_u64 > 255 {
        return None;
    }
    let num_accounts = num_accounts_u64 as usize;
    let mut accounts = [ParsedAccount::default(); MAX_PEREGRINE_ACCOUNTS];
    let mut cursor: usize = 8;

    for i in 0..num_accounts {
        if cursor.strict_add(8) > blen {
            return None;
        }
        let dup = buf[cursor];
        if dup != NON_DUP_MARKER {
            if buf[cursor.strict_add(1)..cursor.strict_add(8)] != [0u8; 7] {
                return None;
            }
            if i < MAX_PEREGRINE_ACCOUNTS && cursor <= u32::MAX as usize {
                accounts[i].hdr_off = cursor as u32;
                accounts[i].dup = dup;
            }
            cursor = cursor.strict_add(8);
        } else {
            if cursor.strict_add(88) > blen {
                return None;
            }
            let data_len = read_u64_le(buf, cursor.strict_add(80));
            let align_pad = data_len.wrapping_neg() & 7;
            let data_span = data_len
                .checked_add(MAX_PERMITTED_DATA_INCREASE)?
                .checked_add(align_pad)?;
            let rent_off_u64 = (cursor as u64).checked_add(88)?.checked_add(data_span)?;
            let next_u64 = rent_off_u64.checked_add(8)?;
            if next_u64 > blen as u64 || rent_off_u64 > u32::MAX as u64 {
                return None;
            }
            if i < MAX_PEREGRINE_ACCOUNTS {
                let is_signer = buf[cursor.strict_add(1)];
                let is_writable = buf[cursor.strict_add(2)];
                let is_executable = buf[cursor.strict_add(3)];
                let pad4 = read_u32_le(buf, cursor.strict_add(4));
                let mut owner = [0u8; 32];
                owner.copy_from_slice(&buf[cursor.strict_add(40)..cursor.strict_add(72)]);
                let rent_off = rent_off_u64 as usize;
                let rent_epoch = read_u64_le(buf, rent_off);
                accounts[i] = ParsedAccount {
                    hdr_off: cursor as u32,
                    dup,
                    is_signer,
                    is_writable,
                    is_executable,
                    pad4,
                    owner,
                    data_len,
                    rent_epoch,
                    rent_off: rent_off as u32,
                };
            }
            cursor = next_u64 as usize;
        }
    }

    if cursor.strict_add(8) > blen || cursor > u32::MAX as usize {
        return None;
    }
    let ix_len_off = cursor as u32;
    let ix_data_len_u64 = read_u64_le(buf, cursor);
    let ix_data_off_u64 = (cursor as u64).checked_add(8)?;
    let prog_id_off_u64 = ix_data_off_u64.checked_add(ix_data_len_u64)?;
    let end_u64 = prog_id_off_u64.checked_add(32)?;
    if end_u64 > blen as u64 || prog_id_off_u64 > u32::MAX as u64 {
        return None;
    }
    let ix_data_off = ix_data_off_u64 as usize;
    let ix_data_len = ix_data_len_u64 as usize;
    let mut disc8 = [0u8; 8];
    let copy_n = ix_data_len.min(8);
    disc8[..copy_n].copy_from_slice(&buf[ix_data_off..ix_data_off.strict_add(copy_n)]);

    let prog_id_off = prog_id_off_u64 as usize;
    let mut program_id = [0u8; 32];
    program_id.copy_from_slice(&buf[prog_id_off..prog_id_off.strict_add(32)]);

    Some(ParsedInput {
        input_region_len: blen,
        num_accounts: num_accounts as u8,
        tracked_accounts: num_accounts.min(MAX_PEREGRINE_ACCOUNTS) as u8,
        accounts,
        ix_len_off,
        ix_data_off: ix_data_off as u32,
        ix_data_len: ix_data_len as u32,
        disc8,
        prog_id_off: prog_id_off as u32,
        program_id,
    })
}

/// Canonical discriminator key `(width, bytes)` where bytes beyond `width` are zeroed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DiscKey {
    pub width: u8,
    pub bytes: [u8; 8],
}

impl DiscKey {
    #[inline(always)]
    pub fn from_raw(width: u8, ix_data_len: u32, disc8: [u8; 8]) -> Self {
        let w = (width as u32).min(ix_data_len) as u8;
        let mut bytes = [0u8; 8];
        bytes[..w as usize].copy_from_slice(&disc8[..w as usize]);
        Self { width: w, bytes }
    }

    #[inline(always)]
    pub fn matches(&self, ix_data_len: u32, disc8: [u8; 8]) -> bool {
        if self.width == 0 {
            return ix_data_len == 0;
        }
        if ix_data_len < self.width as u32 {
            return false;
        }
        match self.width {
            1 => disc8[0] == self.bytes[0],
            4 => disc8[..4] == self.bytes[..4],
            8 => disc8 == self.bytes,
            w => disc8[..w as usize] == self.bytes[..w as usize],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardedAccount {
    pub hdr_off: u32,
    pub dup: u8,
    /// Optional exact match on the 8-byte header word `(dup, is_signer, is_writable, is_executable, pad4)`.
    /// When `None`, only `dup` byte at `hdr_off` is checked/assumed.
    pub packed_hdr_u64: Option<u64>,
    pub owner_u64: Option<[u64; 4]>,
    pub data_len: u64,
    pub rent_off: u32,
    pub rent_epoch: Option<u64>,
}

impl GuardedAccount {
    fn from_samples(samples: &[ParsedInput], idx: usize) -> Option<Self> {
        let a0 = &samples[0].accounts[idx];
        // Structural invariants required to keep account offsets deterministic:
        // `hdr_off`, `dup`, and (for non-dup) `data_len` + `rent_off`.
        for s in &samples[1..] {
            let a = &s.accounts[idx];
            if a.hdr_off != a0.hdr_off || a.dup != a0.dup {
                return None;
            }
            if a0.dup == NON_DUP_MARKER && (a.data_len != a0.data_len || a.rent_off != a0.rent_off) {
                return None;
            }
        }
        let pack = |a: &ParsedAccount| -> u64 {
            if a.dup != NON_DUP_MARKER {
                a.dup as u64
            } else {
                (a.dup as u64)
                    | ((a.is_signer as u64) << 8)
                    | ((a.is_writable as u64) << 16)
                    | ((a.is_executable as u64) << 24)
                    | ((a.pad4 as u64) << 32)
            }
        };
        let hdr0 = pack(a0);
        let packed_hdr_u64 = if samples[1..].iter().all(|s| pack(&s.accounts[idx]) == hdr0) {
            Some(hdr0)
        } else {
            None
        };
        let owner_u64 = if a0.dup == NON_DUP_MARKER
            && samples[1..].iter().all(|s| s.accounts[idx].owner == a0.owner)
        {
            let mut o = [0u64; 4];
            for k in 0..4 {
                o[k] = read_u64_le(&a0.owner, k.strict_mul(8));
            }
            Some(o)
        } else {
            None
        };
        let rent_epoch = if a0.dup == NON_DUP_MARKER
            && samples[1..]
                .iter()
                .all(|s| s.accounts[idx].rent_epoch == a0.rent_epoch)
        {
            Some(a0.rent_epoch)
        } else {
            None
        };
        Some(Self {
            hdr_off: a0.hdr_off,
            dup: a0.dup,
            packed_hdr_u64,
            owner_u64,
            data_len: a0.data_len,
            rent_off: a0.rent_off,
            rent_epoch,
        })
    }

    #[inline(always)]
    fn matches(&self, buf: &[u8]) -> bool {
        let off = self.hdr_off as usize;
        if let Some(hdr) = self.packed_hdr_u64 {
            if read_u64_le(buf, off) != hdr {
                return false;
            }
        } else if buf[off] != self.dup {
            return false;
        }
        if self.dup == NON_DUP_MARKER {
            if read_u64_le(buf, off + 80) != self.data_len {
                return false;
            }
            if let Some(owner) = &self.owner_u64 {
                if read_u64_le(buf, off + 40) != owner[0]
                    || read_u64_le(buf, off + 48) != owner[1]
                    || read_u64_le(buf, off + 56) != owner[2]
                    || read_u64_le(buf, off + 64) != owner[3]
                {
                    return false;
                }
            }
            if let Some(re) = self.rent_epoch {
                if read_u64_le(buf, self.rent_off as usize) != re {
                    return false;
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FixedTail {
    pub ix_len_off: u32,
    pub ix_data_off: u32,
    pub ix_data_len: u32,
    pub prog_id_off: u32,
    pub program_id_u64: [u64; 4],
}

impl FixedTail {
    #[inline(always)]
    fn matches(&self, buf: &[u8], fd: &FastDisc) -> bool {
        if fd.ix_len_off != self.ix_len_off
            || fd.ix_data_off != self.ix_data_off
            || fd.ix_data_len != self.ix_data_len
        {
            return false;
        }
        let poff = self.prog_id_off as usize;
        read_u64_le(buf, poff) == self.program_id_u64[0]
            && read_u64_le(buf, poff + 8) == self.program_id_u64[1]
            && read_u64_le(buf, poff + 16) == self.program_id_u64[2]
            && read_u64_le(buf, poff + 24) == self.program_id_u64[3]
    }
}

#[derive(Clone, Debug)]
pub enum GuardKind {
    /// Every account offset, `ix_data_off`, `ix_data_len`, `disc`, and `program_id` is constant!
    Exact {
        num_accounts: u8,
        tail: FixedTail,
        min_buf_len: usize,
        accounts: Vec<GuardedAccount>,
    },
    /// Guards `disc` plus longest invariant prefix of accounts `0..P` (possibly `P == 0`),
    /// and optional invariant tail (`ix_data_off`, `ix_data_len`, `program_id`).
    Prefix {
        exact_num_accounts: Option<u8>,
        fixed_tail: Option<FixedTail>,
        min_buf_len: usize,
        prefix_accounts: Vec<GuardedAccount>,
    },
    /// Agave direct-mapped multi-region input guard: matches `disc` in O(1) via `r2`
    /// without requiring bucket 4 to be a single contiguous `MemoryRegion`.
    DirectMapped,
}

#[derive(Clone, Debug)]
pub struct PeregrineGuard {
    pub disc: DiscKey,
    pub kind: GuardKind,
}

impl PeregrineGuard {
    pub fn kind_tag(&self) -> &'static str {
        match &self.kind {
            GuardKind::Exact { .. } => "exact",
            GuardKind::Prefix {
                prefix_accounts,
                fixed_tail,
                ..
            } if !prefix_accounts.is_empty() || fixed_tail.is_some() => "prefix",
            GuardKind::Prefix { .. } => "disc",
            GuardKind::DirectMapped => "direct_disc",
        }
    }

    #[inline(always)]
    pub fn is_direct_mapped(&self) -> bool {
        matches!(self.kind, GuardKind::DirectMapped)
    }

    pub fn min_buf_len(&self) -> usize {
        match &self.kind {
            GuardKind::Exact { min_buf_len, .. } => *min_buf_len,
            GuardKind::Prefix { min_buf_len, .. } => *min_buf_len,
            GuardKind::DirectMapped => 0,
        }
    }

    #[inline(always)]
    pub fn matches_direct(&self, fd: &FastDisc) -> bool {
        matches!(self.kind, GuardKind::DirectMapped)
            && self.disc.matches(fd.ix_data_len, fd.disc8)
    }

    #[inline(always)]
    pub fn matches(&self, buf: &[u8], fd: &FastDisc) -> bool {
        if !self.disc.matches(fd.ix_data_len, fd.disc8) {
            return false;
        }
        match &self.kind {
            GuardKind::DirectMapped => true,
            GuardKind::Exact {
                num_accounts,
                tail,
                min_buf_len,
                accounts,
            } => {
                if buf.len() < *min_buf_len || fd.num_accounts != *num_accounts {
                    return false;
                }
                if !tail.matches(buf, fd) {
                    return false;
                }
                for a in accounts {
                    if !a.matches(buf) {
                        return false;
                    }
                }
                true
            }
            GuardKind::Prefix {
                exact_num_accounts,
                fixed_tail,
                min_buf_len,
                prefix_accounts,
            } => {
                if buf.len() < *min_buf_len {
                    return false;
                }
                if let Some(n) = exact_num_accounts {
                    if fd.num_accounts != *n {
                        return false;
                    }
                } else if (fd.num_accounts as usize) < prefix_accounts.len() {
                    return false;
                }
                if let Some(tail) = fixed_tail {
                    if !tail.matches(buf, fd) {
                        return false;
                    }
                }
                for a in prefix_accounts {
                    if !a.matches(buf) {
                        return false;
                    }
                }
                true
            }
        }
    }
}

// ============================================================================
// 2. PGO Trace & Emit Context
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct PgoTrace {
    pub hot_fns: BTreeSet<usize>,
    pub hot_call_reg_targets: BTreeSet<usize>,
    /// Conditional branch PC -> `(taken_count, not_taken_count)`.
    pub branch_counts: HashMap<usize, (u64, u64)>,
    /// Load/Store PC -> `(bucket_bitmask, dynamic_exec_count)`.
    pub mem_buckets: HashMap<usize, (u8, u32)>,
}

impl PgoTrace {
    pub fn merge_from(&mut self, other: &PgoTrace) {
        self.hot_fns.extend(&other.hot_fns);
        self.hot_call_reg_targets.extend(&other.hot_call_reg_targets);
        for (&pc, &(t, nt)) in &other.branch_counts {
            let e = self.branch_counts.entry(pc).or_default();
            e.0 = e.0.saturating_add(t);
            e.1 = e.1.saturating_add(nt);
        }
        for (&pc, &(mask, cnt)) in &other.mem_buckets {
            let e = self.mem_buckets.entry(pc).or_default();
            e.0 |= mask;
            e.1 = e.1.saturating_add(cnt);
        }
    }
}

/// Hook context passed into `condor::emit_function` when lifting a Peregrine Tier 2 hot module.
pub(crate) struct PeregrineEmitCtx {
    pub hot_fns: BTreeSet<usize>,
    pub func_index: HashMap<usize, usize>,
    pub ro_vm_start: u64,
    pub ro_bucket: u64,
    pub has_v0_stack_gaps: bool,
    pub allow_input_mono: bool,
    pub ro_bytes: Vec<u8>,
    pub branch_counts: HashMap<usize, (u64, u64)>,
    pub mem_buckets: HashMap<usize, (u8, u32)>,
    pub prof_nodes: Vec<(u32, u32)>,
}

impl PeregrineEmitCtx {
    pub fn cold_tier1_index(&self, target_pc: usize) -> Option<usize> {
        if self.hot_fns.contains(&target_pc) {
            None
        } else {
            self.func_index.get(&target_pc).copied()
        }
    }

    /// If PGO observed this load PC accessing exclusively one fast VM bucket, return
    /// `(bucket, scope_id, noalias_id, is_invariant, is_v0_gapped_stk, use_const_start)`.
    /// In direct-mapped mode (`!self.allow_input_mono`), hot bucket-4 loads use the dynamic MRU
    /// `ctx.regions[4]` descriptor (`use_const_start = false`) with inline `!alias.scope !14`!
    pub fn monomorphic_load_spec(
        &self,
        pc: usize,
        fn_is_large: bool,
    ) -> Option<(u64, usize, usize, bool, bool, bool)> {
        if !mono_mem_enabled() {
            return None;
        }
        let &(mask, cnt) = self.mem_buckets.get(&pc)?;
        match mask {
            BUCKET_INP if self.allow_input_mono => Some((4, 14, 24, false, false, true)),
            BUCKET_HEAP if !fn_is_large || cnt >= 2 => Some((3, 13, 23, false, false, true)),
            BUCKET_RO if !fn_is_large || cnt >= 2 => {
                Some((self.ro_bucket, 11, 21, true, false, false))
            }
            BUCKET_STK => {
                if self.has_v0_stack_gaps && !inline_v0_stk_enabled() {
                    None
                } else if self.has_v0_stack_gaps && fn_is_large && cnt < 4 {
                    None
                } else if !self.has_v0_stack_gaps && fn_is_large && cnt < 2 {
                    None
                } else {
                    Some((2, 12, 22, false, self.has_v0_stack_gaps, true))
                }
            }
            _ => None,
        }
    }

    /// If PGO observed this store PC accessing exclusively one writable VM bucket, return
    /// `(bucket, scope_id, noalias_id, is_v0_gapped_stk, use_const_start)`.
    pub fn monomorphic_store_spec(
        &self,
        pc: usize,
        fn_is_large: bool,
    ) -> Option<(u64, usize, usize, bool, bool)> {
        if !mono_mem_enabled() {
            return None;
        }
        let &(mask, cnt) = self.mem_buckets.get(&pc)?;
        match mask {
            BUCKET_INP if self.allow_input_mono => Some((4, 14, 24, false, true)),
            BUCKET_HEAP if !fn_is_large || cnt >= 2 => Some((3, 13, 23, false, true)),
            BUCKET_STK => {
                if self.has_v0_stack_gaps && !inline_v0_stk_enabled() {
                    None
                } else if self.has_v0_stack_gaps && fn_is_large && cnt < 4 {
                    None
                } else if !self.has_v0_stack_gaps && fn_is_large && cnt < 2 {
                    None
                } else {
                    Some((2, 12, 22, self.has_v0_stack_gaps, true))
                }
            }
            _ => None,
        }
    }

    /// True when this load/store PC was observed accessing exclusively multi-region direct-mapped
    /// bucket-4 accounts (`!self.allow_input_mono`), so calling `@condor_load_miss_*` /
    /// `@condor_store_miss_*` directly skips the guaranteed-miss `ctx.regions[4]` check.
    #[inline(always)]
    pub fn is_direct_mapped_input_op(&self, pc: usize) -> bool {
        !self.allow_input_mono
            && self
                .mem_buckets
                .get(&pc)
                .is_some_and(|&(mask, _)| mask == BUCKET_INP)
    }

    pub fn try_const_rodata_load(&self, addr: u64, width: u8) -> Option<u64> {
        let w = width as usize;
        if addr < self.ro_vm_start {
            return None;
        }
        let off = (addr.strict_sub(self.ro_vm_start)) as usize;
        if off.checked_add(w)? > self.ro_bytes.len() {
            return None;
        }
        let s = &self.ro_bytes[off..off.strict_add(w)];
        Some(match width {
            1 => s[0] as u64,
            2 => u16::from_le_bytes(s.try_into().unwrap()) as u64,
            4 => u32::from_le_bytes(s.try_into().unwrap()) as u64,
            8 => u64::from_le_bytes(s.try_into().unwrap()),
            _ => return None,
        })
    }

    /// Return metadata node ID (`!200`, `!201`, ...) for a sampled conditional branch,
    /// or `!0`/`!1` for 100%-biased branches.
    pub fn branch_prof_id(&mut self, pc: usize) -> Option<usize> {
        let &(t, nt) = self.branch_counts.get(&pc)?;
        if t == 0 && nt == 0 {
            return None;
        }
        if t > 0 && nt == 0 {
            return Some(1); // !1 = (100000, 1)
        }
        if t == 0 && nt > 0 {
            return Some(0); // !0 = (1, 100000)
        }
        let max_v = t.max(nt);
        let scale = if max_v > 1_000_000 {
            (max_v / 1_000_000).strict_add(1)
        } else {
            1
        };
        let wt = ((t.strict_div(scale)).max(1)) as u32;
        let wnt = ((nt.strict_div(scale)).max(1)) as u32;
        let id = self.prof_nodes.len().strict_add(200);
        self.prof_nodes.push((wt, wnt));
        Some(id)
    }
}

// ============================================================================
// 3. Peregrine Tier 2 Compiled Artifact & LLVM `-O3` Compiler
// ============================================================================

pub struct PeregrineCompiled {
    pub guard: PeregrineGuard,
    pub hot_fns_count: usize,
    pub total_fns_count: usize,
    pub compile_ms: f64,
    pub text_bytes: usize,
    pub(crate) budget_counted: bool,
    lib_handle: *mut c_void,
    entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32,
    temp_dir: PathBuf,
    /// Cache-line-isolated telemetry atomics so periodic 64-hit flushes never invalidate
    /// the read-mostly `guard` / `entry_fn` cache lines across validator cores.
    hit_stats: CachePadded<(AtomicU64, AtomicU64)>,
}

unsafe impl Send for PeregrineCompiled {}
unsafe impl Sync for PeregrineCompiled {}

impl Drop for PeregrineCompiled {
    fn drop(&mut self) {
        if self.budget_counted {
            super::record_code_bytes_freed(self.text_bytes);
        }
        if !self.lib_handle.is_null() {
            unsafe {
                libc::dlclose(self.lib_handle);
            }
        }
        let _ = fs::remove_dir_all(&self.temp_dir);
    }
}

impl PeregrineCompiled {
    #[inline(always)]
    pub fn invoke<C: ContextObject>(
        &self,
        tier1: &CondorCompiled,
        executable: &Executable<C>,
        vm: &mut EbpfVm<C>,
    ) {
        invoke_condor_entry(
            self.entry_fn,
            &tier1.syscalls,
            tier1.tier1_fn_ptrs.as_ptr(),
            tier1.tier1_call_reg_ptr,
            executable,
            vm,
        );
    }
}

fn emit_peregrine_preamble(
    ir: &mut String,
    snapshot: &ProgramSnapshot,
    tier1: &CondorCompiled,
    trace: &PgoTrace,
) {
    let meta = &tier1.meta;
    let version = meta.version;
    let has_arg10 = version.manual_stack_frame_bump();
    let has_v0_stack_gaps = snapshot.config.enable_stack_frame_gaps && version.stack_frame_gaps();

    let _ = writeln!(ir, "; ModuleID = 'peregrine_tier2'");
    let _ = writeln!(
        ir,
        "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
    );
    let _ = writeln!(ir, "target triple = \"x86_64-unknown-linux-gnu\"\n");

    // Note: field 3 of %CondorRegion is `ptr` directly (same 8-byte layout as u64, zero inttoptr!)
    let _ = writeln!(ir, "%CondorRegion = type {{ i64, i64, i64, ptr }}");
    emit_condor_ctx_type_ir(ir);
    let _ = writeln!(ir, "%FnRet = type {{ i64, i64, i32 }}\n");

    let _ = writeln!(ir, "declare void @llvm.assume(i1)");
    let _ = writeln!(ir, "declare i16 @llvm.bswap.i16(i16)");
    let _ = writeln!(ir, "declare i32 @llvm.bswap.i32(i32)");
    let _ = writeln!(ir, "declare i64 @llvm.bswap.i64(i64)");
    let _ = writeln!(ir, "declare i64 @llvm.usub.sat.i64(i64, i64)");
    let _ = writeln!(ir, "declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)");
    let _ = writeln!(ir, "declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)\n");

    emit_cache_probe_miss_helpers(ir);

    // Compact single-indexed-lookup `noinline` fallback load helpers (used for polymorphic & cold
    // ops, and as the cold fallback for monomorphic inline bucket fast-paths — zero 4-way switch!).
    for (w, lty) in [(1u8, "i8"), (2, "i16"), (4, "i32"), (8, "i64")] {
        let _ = writeln!(
            ir,
            "define internal fastcc {{ i64, i32 }} @condor_load_{}(ptr noalias nocapture %ctx, i64 %vaddr, i64 %cu_rem) noinline {{",
            w
        );
        let _ = writeln!(ir, "entry:");
        let _ = writeln!(ir, "  %ridx = lshr i64 %vaddr, 32");
        if has_v0_stack_gaps {
            let _ = writeln!(ir, "  %is_stk = icmp eq i64 %ridx, 2");
            let _ = writeln!(ir, "  br i1 %is_stk, label %b_stk, label %flat, !prof !0");
            let _ = writeln!(ir, "b_stk:");
            let _ = writeln!(ir, "  %soff = and i64 %vaddr, 4294967295");
            let _ = writeln!(ir, "  %sf = and i64 %soff, 8191");
            let _ = writeln!(ir, "  %ngap = icmp ule i64 %sf, {}", 4096u64.strict_sub(w as u64));
            let _ = writeln!(ir, "  %sp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 2");
            let _ = writeln!(ir, "  %p_slr = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 1");
            let _ = writeln!(ir, "  %slr = load i64, ptr %p_slr, align 8");
            let _ = writeln!(ir, "  %slr2 = shl i64 %slr, 1");
            let _ = writeln!(ir, "  %slok = icmp ult i64 %soff, %slr2");
            let _ = writeln!(ir, "  %sok = and i1 %ngap, %slok");
            let _ = writeln!(ir, "  br i1 %sok, label %b_stk_hit, label %miss, !prof !1");
            let _ = writeln!(ir, "b_stk_hit:");
            let _ = writeln!(ir, "  %shi = lshr i64 %soff, 1");
            let _ = writeln!(ir, "  %shim = and i64 %shi, -4096");
            let _ = writeln!(ir, "  %goff = or i64 %shim, %sf");
            let _ = writeln!(ir, "  %p_sha = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 3");
            let _ = writeln!(ir, "  %sha = load ptr, ptr %p_sha, align 8");
            let _ = writeln!(ir, "  %shptr = getelementptr i8, ptr %sha, i64 %goff");
            let _ = writeln!(ir, "  %sv_raw = load {}, ptr %shptr, align 1", lty);
            if w == 8 {
                let _ = writeln!(ir, "  %sret = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %sv_raw, 0");
                let _ = writeln!(ir, "  ret {{ i64, i32 }} %sret");
            } else {
                let _ = writeln!(ir, "  %sv_ext = zext {} %sv_raw to i64", lty);
                let _ = writeln!(ir, "  %sret = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %sv_ext, 0");
                let _ = writeln!(ir, "  ret {{ i64, i32 }} %sret");
            }
            let _ = writeln!(ir, "flat:");
        }
        let _ = writeln!(ir, "  %in_range = icmp ult i64 %ridx, {}", CONDOR_MAX_REGIONS);
        let _ = writeln!(ir, "  br i1 %in_range, label %check_region, label %miss, !prof !1");
        let _ = writeln!(ir, "check_region:");
        let _ = writeln!(ir, "  %rp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 %ridx");
        let _ = writeln!(ir, "  %vs = load i64, ptr %rp, align 8");
        let _ = writeln!(ir, "  %p_lr = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 1");
        let _ = writeln!(ir, "  %lr = load i64, ptr %p_lr, align 8");
        let _ = writeln!(ir, "  %off = sub i64 %vaddr, %vs");
        if w == 1 {
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lr");
        } else {
            let _ = writeln!(ir, "  %lim = call i64 @llvm.usub.sat.i64(i64 %lr, i64 {})", w.strict_sub(1));
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lim");
        }
        let _ = writeln!(ir, "  br i1 %ok, label %hit, label %miss, !prof !1");
        let _ = writeln!(ir, "hit:");
        let _ = writeln!(ir, "  %p_ha = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 3");
        let _ = writeln!(ir, "  %ha = load ptr, ptr %p_ha, align 8");
        let _ = writeln!(ir, "  %hptr = getelementptr i8, ptr %ha, i64 %off");
        let _ = writeln!(ir, "  %v_raw = load {}, ptr %hptr, align 1", lty);
        if w == 8 {
            let _ = writeln!(ir, "  %ret = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %v_raw, 0");
            let _ = writeln!(ir, "  ret {{ i64, i32 }} %ret");
        } else {
            let _ = writeln!(ir, "  %v_ext = zext {} %v_raw to i64", lty);
            let _ = writeln!(ir, "  %ret = insertvalue {{ i64, i32 }} {{ i64 0, i32 0 }}, i64 %v_ext, 0");
            let _ = writeln!(ir, "  ret {{ i64, i32 }} %ret");
        }
        let _ = writeln!(ir, "miss:");
        let _ = writeln!(ir, "  %mres = tail call fastcc {{ i64, i32 }} @condor_load_miss_{}(ptr %ctx, i64 %vaddr, i64 %cu_rem)", w);
        let _ = writeln!(ir, "  ret {{ i64, i32 }} %mres");
        let _ = writeln!(ir, "}}\n");
    }

    // Compact single-indexed-lookup `noinline` fallback store helpers
    for (w, sty) in [(1u8, "i8"), (2, "i16"), (4, "i32"), (8, "i64")] {
        let _ = writeln!(
            ir,
            "define internal fastcc i32 @condor_store_{}(ptr noalias nocapture %ctx, i64 %vaddr, i64 %val, i64 %cu_rem) noinline {{",
            w
        );
        let _ = writeln!(ir, "entry:");
        let _ = writeln!(ir, "  %oom = icmp slt i64 %cu_rem, 0");
        let _ = writeln!(ir, "  br i1 %oom, label %ret_oom, label %do_store, !prof !0");
        let _ = writeln!(ir, "ret_oom:");
        let _ = writeln!(ir, "  ret i32 {}", EXIT_EXCEEDED_MAX_INSNS);
        let _ = writeln!(ir, "do_store:");
        let _ = writeln!(ir, "  %ridx = lshr i64 %vaddr, 32");
        if has_v0_stack_gaps {
            let _ = writeln!(ir, "  %is_stk = icmp eq i64 %ridx, 2");
            let _ = writeln!(ir, "  br i1 %is_stk, label %b_stk, label %flat, !prof !0");
            let _ = writeln!(ir, "b_stk:");
            let _ = writeln!(ir, "  %soff = and i64 %vaddr, 4294967295");
            let _ = writeln!(ir, "  %sf = and i64 %soff, 8191");
            let _ = writeln!(ir, "  %ngap = icmp ule i64 %sf, {}", 4096u64.strict_sub(w as u64));
            let _ = writeln!(ir, "  %sp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 2");
            let _ = writeln!(ir, "  %p_slw = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 2");
            let _ = writeln!(ir, "  %slw = load i64, ptr %p_slw, align 8");
            let _ = writeln!(ir, "  %slw2 = shl i64 %slw, 1");
            let _ = writeln!(ir, "  %slok = icmp ult i64 %soff, %slw2");
            let _ = writeln!(ir, "  %sok = and i1 %ngap, %slok");
            let _ = writeln!(ir, "  br i1 %sok, label %b_stk_hit, label %miss, !prof !1");
            let _ = writeln!(ir, "b_stk_hit:");
            let _ = writeln!(ir, "  %shi = lshr i64 %soff, 1");
            let _ = writeln!(ir, "  %shim = and i64 %shi, -4096");
            let _ = writeln!(ir, "  %goff = or i64 %shim, %sf");
            let _ = writeln!(ir, "  %p_sha = getelementptr inbounds %CondorRegion, ptr %sp, i32 0, i32 3");
            let _ = writeln!(ir, "  %sha = load ptr, ptr %p_sha, align 8");
            let _ = writeln!(ir, "  %shptr = getelementptr i8, ptr %sha, i64 %goff");
            if w == 8 {
                let _ = writeln!(ir, "  store i64 %val, ptr %shptr, align 1");
            } else {
                let _ = writeln!(ir, "  %svt = trunc i64 %val to {}", sty);
                let _ = writeln!(ir, "  store {} %svt, ptr %shptr, align 1", sty);
            }
            let _ = writeln!(ir, "  ret i32 0");
            let _ = writeln!(ir, "flat:");
        }
        let _ = writeln!(ir, "  %in_range = icmp ult i64 %ridx, {}", CONDOR_MAX_REGIONS);
        let _ = writeln!(ir, "  br i1 %in_range, label %check_region, label %miss, !prof !1");
        let _ = writeln!(ir, "check_region:");
        let _ = writeln!(ir, "  %rp = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 %ridx");
        let _ = writeln!(ir, "  %vs = load i64, ptr %rp, align 8");
        let _ = writeln!(ir, "  %p_lw = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 2");
        let _ = writeln!(ir, "  %lw = load i64, ptr %p_lw, align 8");
        let _ = writeln!(ir, "  %off = sub i64 %vaddr, %vs");
        if w == 1 {
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lw");
        } else {
            let _ = writeln!(ir, "  %lim = call i64 @llvm.usub.sat.i64(i64 %lw, i64 {})", w.strict_sub(1));
            let _ = writeln!(ir, "  %ok = icmp ult i64 %off, %lim");
        }
        let _ = writeln!(ir, "  br i1 %ok, label %hit, label %miss, !prof !1");
        let _ = writeln!(ir, "hit:");
        let _ = writeln!(ir, "  %p_ha = getelementptr inbounds %CondorRegion, ptr %rp, i32 0, i32 3");
        let _ = writeln!(ir, "  %ha = load ptr, ptr %p_ha, align 8");
        let _ = writeln!(ir, "  %hptr = getelementptr i8, ptr %ha, i64 %off");
        if w == 8 {
            let _ = writeln!(ir, "  store i64 %val, ptr %hptr, align 1");
        } else {
            let _ = writeln!(ir, "  %vt = trunc i64 %val to {}", sty);
            let _ = writeln!(ir, "  store {} %vt, ptr %hptr, align 1", sty);
        }
        let _ = writeln!(ir, "  ret i32 0");
        let _ = writeln!(ir, "miss:");
        let _ = writeln!(ir, "  %mrc = tail call fastcc i32 @condor_store_miss_{}(ptr %ctx, i64 %vaddr, i64 %val, i64 %cu_rem)", w);
        let _ = writeln!(ir, "  ret i32 %mrc");
        let _ = writeln!(ir, "}}\n");
    }

    emit_direct_syscall_helper(ir);

    // CALL_REG dispatcher: direct local calls for hot targets, Tier 1 fallback for unseen targets
    if meta.has_call_reg {
        let cr_sig = if has_arg10 {
            "ptr noalias nocapture %ctx, i64 %target_vm_addr, i64 %cu_rem, i64 %depth, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5, i64 %r10"
        } else {
            "ptr noalias nocapture %ctx, i64 %target_vm_addr, i64 %cu_rem, i64 %depth, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5"
        };
        let _ = writeln!(
            ir,
            "define internal fastcc %FnRet @condor_call_reg({}) inlinehint {{",
            cr_sig
        );
        let _ = writeln!(ir, "entry:");
        let _ = writeln!(ir, "  %rel = sub i64 %target_vm_addr, {}", meta.text_vm_addr);
        let _ = writeln!(ir, "  %pc = lshr i64 %rel, 3");
        let _ = writeln!(ir, "  switch i64 %pc, label %cold_cr [");
        for &fpc in &trace.hot_call_reg_targets {
            if trace.hot_fns.contains(&fpc) && meta.func_entries.contains(&fpc) {
                let _ = writeln!(ir, "    i64 {}, label %call_{}", fpc, fpc);
            }
        }
        let _ = writeln!(ir, "  ]");
        for &fpc in &trace.hot_call_reg_targets {
            if trace.hot_fns.contains(&fpc) && meta.func_entries.contains(&fpc) {
                let arg_mask = meta.cc_info.live_args.get(&fpc).copied().unwrap_or(0);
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
        }
        let _ = writeln!(ir, "cold_cr:");
        let _ = writeln!(ir, "  %p_cr = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 13");
        let _ = writeln!(ir, "  %cr_fn = load ptr, ptr %p_cr, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %is_null = icmp eq ptr %cr_fn, null");
        let _ = writeln!(ir, "  br i1 %is_null, label %bad, label %do_cold, !prof !0");
        let _ = writeln!(ir, "do_cold:");
        let cold_args = if has_arg10 {
            "ptr %ctx, i64 %target_vm_addr, i64 %cu_rem, i64 %depth, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5, i64 %r10"
        } else {
            "ptr %ctx, i64 %target_vm_addr, i64 %cu_rem, i64 %depth, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5"
        };
        let _ = writeln!(ir, "  %cres = tail call fastcc %FnRet %cr_fn({}) cold", cold_args);
        let _ = writeln!(ir, "  ret %FnRet %cres");
        let _ = writeln!(ir, "bad:");
        let _ = writeln!(
            ir,
            "  %ret_bad = insertvalue %FnRet {{ i64 0, i64 0, i32 {} }}, i64 %cu_rem, 1",
            EXIT_CALL_OUTSIDE_TEXT
        );
        let _ = writeln!(ir, "  ret %FnRet %ret_bad");
        let _ = writeln!(ir, "}}\n");
    }
}

fn emit_assume_u64(ir: &mut String, inp_var: &str, off: usize, val: u64, id: &mut usize) {
    let i = *id;
    *id = id.strict_add(1);
    let _ = writeln!(
        ir,
        "  %ap_{} = getelementptr inbounds i8, ptr {}, i64 {}",
        i, inp_var, off
    );
    let _ = writeln!(
        ir,
        "  %av_{} = load i64, ptr %ap_{}, align 1, !alias.scope !14, !noalias !24",
        i, i
    );
    let _ = writeln!(ir, "  %ac_{} = icmp eq i64 %av_{}, {}", i, i, val as i64);
    let _ = writeln!(ir, "  call void @llvm.assume(i1 %ac_{})", i);
}

fn emit_assume_bytes(ir: &mut String, inp_var: &str, off: usize, bytes: &[u8], id: &mut usize) {
    match bytes.len() {
        0 => {}
        1 => {
            let i = *id;
            *id = id.strict_add(1);
            let _ = writeln!(
                ir,
                "  %ap_{} = getelementptr inbounds i8, ptr {}, i64 {}",
                i, inp_var, off
            );
            let _ = writeln!(
                ir,
                "  %av_{} = load i8, ptr %ap_{}, align 1, !alias.scope !14, !noalias !24",
                i, i
            );
            let _ = writeln!(ir, "  %ac_{} = icmp eq i8 %av_{}, {}", i, i, bytes[0]);
            let _ = writeln!(ir, "  call void @llvm.assume(i1 %ac_{})", i);
        }
        4 => {
            let i = *id;
            *id = id.strict_add(1);
            let v = u32::from_le_bytes(bytes.try_into().unwrap());
            let _ = writeln!(
                ir,
                "  %ap_{} = getelementptr inbounds i8, ptr {}, i64 {}",
                i, inp_var, off
            );
            let _ = writeln!(
                ir,
                "  %av_{} = load i32, ptr %ap_{}, align 1, !alias.scope !14, !noalias !24",
                i, i
            );
            let _ = writeln!(ir, "  %ac_{} = icmp eq i32 %av_{}, {}", i, i, v as i32);
            let _ = writeln!(ir, "  call void @llvm.assume(i1 %ac_{})", i);
        }
        8 => {
            let v = u64::from_le_bytes(bytes.try_into().unwrap());
            emit_assume_u64(ir, inp_var, off, v, id);
        }
        _ => {
            for (k, &b) in bytes.iter().enumerate() {
                emit_assume_bytes(ir, inp_var, off.strict_add(k), &[b], id);
            }
        }
    }
}

fn emit_assume_guarded_accounts(
    ir: &mut String,
    inp_var: &str,
    accounts: &[GuardedAccount],
    id: &mut usize,
) {
    for a in accounts {
        let off = a.hdr_off as usize;
        if let Some(hdr) = a.packed_hdr_u64 {
            emit_assume_u64(ir, inp_var, off, hdr, id);
        } else {
            emit_assume_bytes(ir, inp_var, off, &[a.dup], id);
        }
        if a.dup == NON_DUP_MARKER {
            if let Some(owner) = &a.owner_u64 {
                for k in 0..4 {
                    emit_assume_u64(ir, inp_var, off.strict_add(40).strict_add(8usize.strict_mul(k)), owner[k], id);
                }
            }
            emit_assume_u64(ir, inp_var, off + 80, a.data_len, id);
            if let Some(re) = a.rent_epoch {
                emit_assume_u64(ir, inp_var, a.rent_off as usize, re, id);
            }
        }
    }
}

fn emit_assume_tail(
    ir: &mut String,
    inp_var: &str,
    disc: DiscKey,
    tail: &FixedTail,
    id: &mut usize,
) {
    emit_assume_u64(ir, inp_var, tail.ix_len_off as usize, tail.ix_data_len as u64, id);
    let w = disc.width as usize;
    if w > 0 {
        emit_assume_bytes(ir, inp_var, tail.ix_data_off as usize, &disc.bytes[..w], id);
    }
    for k in 0..4 {
        emit_assume_u64(
            ir,
            inp_var,
            (tail.prog_id_off as usize).strict_add(8usize.strict_mul(k)),
            tail.program_id_u64[k],
            id,
        );
    }
}

fn emit_peregrine_entry(
    ir: &mut String,
    snapshot: &ProgramSnapshot,
    tier1: &CondorCompiled,
    guard: &PeregrineGuard,
    has_arg10: bool,
) {
    let entry_pc = tier1.meta.entry_pc;
    let config = &snapshot.config;
    let _ = writeln!(
        ir,
        "define dllexport i32 @condor_entry(ptr noalias nocapture %ctx, i64 %r1, i64 %r2, i64 %r3, i64 %r4, i64 %r5) {{"
    );
    let _ = writeln!(ir, "entry:");

    // Only emit bucket-4 single-region `llvm.assume` when the guard verified single-region input.
    if !guard.is_direct_mapped() {
        let min_len = guard.min_buf_len() as u64;
        let _ = writeln!(ir, "  %r4p = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 4");
        let _ = writeln!(ir, "  %r4vs = load i64, ptr %r4p, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %c_r4vs = icmp eq i64 %r4vs, {}", ebpf::MM_INPUT_START);
        let _ = writeln!(ir, "  call void @llvm.assume(i1 %c_r4vs)");
        let _ = writeln!(ir, "  %p_r4lr = getelementptr inbounds %CondorRegion, ptr %r4p, i32 0, i32 1");
        let _ = writeln!(ir, "  %r4lr = load i64, ptr %p_r4lr, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %c_r4lr = icmp uge i64 %r4lr, {}", min_len);
        let _ = writeln!(ir, "  call void @llvm.assume(i1 %c_r4lr)");
        let _ = writeln!(ir, "  %p_r4lw = getelementptr inbounds %CondorRegion, ptr %r4p, i32 0, i32 2");
        let _ = writeln!(ir, "  %r4lw = load i64, ptr %p_r4lw, align 8, !alias.scope !10, !noalias !20");
        let _ = writeln!(ir, "  %c_r4lw = icmp uge i64 %r4lw, {}", min_len);
        let _ = writeln!(ir, "  call void @llvm.assume(i1 %c_r4lw)");
        let _ = writeln!(ir, "  %p_inp = getelementptr inbounds %CondorRegion, ptr %r4p, i32 0, i32 3");
        let _ = writeln!(ir, "  %inp = load ptr, ptr %p_inp, align 8, !alias.scope !10, !noalias !20");
    }

    // For fixed-frame versions (V0/V3/V4), dispatch verified bucket 2 has >= max_call_depth * frame_size
    if !has_arg10 {
        let stk_min = (config.max_call_depth as u64).strict_mul(config.stack_frame_size as u64);
        let _ = writeln!(ir, "  %r2p = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 0, i64 2");
        let _ = writeln!(ir, "  %p_r2lr = getelementptr inbounds %CondorRegion, ptr %r2p, i32 0, i32 1");
        let _ = writeln!(ir, "  %r2lr = load i64, ptr %p_r2lr, align 8, !alias.scope !10, !noalias !20, !invariant.load !30");
        let _ = writeln!(ir, "  %c_r2lr = icmp uge i64 %r2lr, {}", stk_min);
        let _ = writeln!(ir, "  call void @llvm.assume(i1 %c_r2lr)");
        let _ = writeln!(ir, "  %p_r2lw = getelementptr inbounds %CondorRegion, ptr %r2p, i32 0, i32 2");
        let _ = writeln!(ir, "  %r2lw = load i64, ptr %p_r2lw, align 8, !alias.scope !10, !noalias !20, !invariant.load !30");
        let _ = writeln!(ir, "  %c_r2lw = icmp uge i64 %r2lw, {}", stk_min);
        let _ = writeln!(ir, "  call void @llvm.assume(i1 %c_r2lw)");
    }

    let mut aid = 0usize;
    match &guard.kind {
        GuardKind::DirectMapped => {}
        GuardKind::Exact {
            num_accounts,
            tail,
            accounts,
            ..
        } => {
            emit_assume_u64(ir, "%inp", 0, *num_accounts as u64, &mut aid);
            emit_assume_guarded_accounts(ir, "%inp", accounts, &mut aid);
            emit_assume_tail(ir, "%inp", guard.disc, tail, &mut aid);
        }
        GuardKind::Prefix {
            exact_num_accounts,
            fixed_tail,
            prefix_accounts,
            ..
        } => {
            if let Some(n) = exact_num_accounts {
                emit_assume_u64(ir, "%inp", 0, *n as u64, &mut aid);
            } else if !prefix_accounts.is_empty() {
                let _ = writeln!(ir, "  %na_v = load i64, ptr %inp, align 1, !alias.scope !14, !noalias !24");
                let _ = writeln!(ir, "  %na_c = icmp uge i64 %na_v, {}", prefix_accounts.len());
                let _ = writeln!(ir, "  call void @llvm.assume(i1 %na_c)");
            }
            emit_assume_guarded_accounts(ir, "%inp", prefix_accounts, &mut aid);
            if let Some(tail) = fixed_tail {
                emit_assume_tail(ir, "%inp", guard.disc, tail, &mut aid);
            }
        }
    }

    let _ = writeln!(ir, "  %p_cu = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 2");
    let _ = writeln!(ir, "  %cu0 = load i64, ptr %p_cu, align 8, !alias.scope !10, !noalias !20");
    let entry_arg_mask = tier1.meta.cc_info.live_args.get(&entry_pc).copied().unwrap_or(0);
    if has_arg10 && (entry_arg_mask & (1u16 << 10)) != 0 {
        let _ = writeln!(ir, "  %p_r10 = getelementptr inbounds %CondorCtx, ptr %ctx, i32 0, i32 4");
        let _ = writeln!(ir, "  %r10 = load i64, ptr %p_r10, align 8, !alias.scope !10, !noalias !20");
    }
    let mut call_args = String::from("ptr %ctx, i64 %cu0, i64 0");
    for r in fn_param_regs(entry_arg_mask, has_arg10) {
        if r == 1 {
            // Guard verified vm.registers[1] == MM_INPUT_START!
            let _ = write!(call_args, ", i64 {}", ebpf::MM_INPUT_START);
        } else {
            let _ = write!(call_args, ", i64 %r{}", r);
        }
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
}

fn emit_peregrine_metadata(ir: &mut String, prof_nodes: &[(u32, u32)]) {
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
    let _ = writeln!(ir, "!11 = !{{!101}}");
    let _ = writeln!(ir, "!21 = !{{!100, !102, !103, !104, !105}}");
    let _ = writeln!(ir, "!12 = !{{!102}}");
    let _ = writeln!(ir, "!22 = !{{!100, !101, !103, !104, !105}}");
    let _ = writeln!(ir, "!13 = !{{!103}}");
    let _ = writeln!(ir, "!23 = !{{!100, !101, !102, !104, !105}}");
    let _ = writeln!(ir, "!14 = !{{!104}}");
    let _ = writeln!(ir, "!24 = !{{!100, !101, !102, !103, !105}}");
    let _ = writeln!(ir, "!15 = !{{!105}}");
    let _ = writeln!(ir, "!25 = !{{!100, !101, !102, !103, !104}}");
    let _ = writeln!(ir, "!30 = !{{}}");
    for (i, &(wt, wnt)) in prof_nodes.iter().enumerate() {
        let _ = writeln!(
            ir,
            "!{} = !{{!\"branch_weights\", i32 {}, i32 {}}}",
            200usize.strict_add(i),
            wt,
            wnt
        );
    }
}

pub fn compile_peregrine_spec<C: ContextObject>(
    executable: &Executable<C>,
    tier1: &CondorCompiled,
    guard: PeregrineGuard,
    trace: PgoTrace,
) -> Result<PeregrineCompiled, String> {
    let snapshot = ProgramSnapshot::from_executable(executable);
    compile_peregrine_spec_from_snapshot(&snapshot, tier1, guard, trace)
}

pub fn compile_peregrine_spec_from_snapshot(
    snapshot: &ProgramSnapshot,
    tier1: &CondorCompiled,
    guard: PeregrineGuard,
    mut trace: PgoTrace,
) -> Result<PeregrineCompiled, String> {
    if tier1.tier1_fn_ptrs.is_empty() {
        return Err("tier1_fn_ptrs not exported".to_string());
    }
    let meta = &tier1.meta;
    trace.hot_fns.insert(meta.entry_pc);
    // Keep only valid lifted function PCs in `hot_fns`
    trace.hot_fns.retain(|pc| meta.cfgs.contains_key(pc));
    let hot_fns_count = trace.hot_fns.len();
    let total_fns_count = meta.cfgs.len();

    let t_total = Instant::now();
    let timeout = Duration::from_millis(COMPILE_TIMEOUT_MS.load(Ordering::Relaxed));

    let mut ir = String::with_capacity(hot_fns_count.strict_mul(4096).strict_add(16384));
    emit_peregrine_preamble(&mut ir, snapshot, tier1, &trace);

    let has_v0_stack_gaps = snapshot.config.enable_stack_frame_gaps && meta.version.stack_frame_gaps();
    let allow_input_mono = !guard.is_direct_mapped();
    let mut emit_ctx = PeregrineEmitCtx {
        hot_fns: trace.hot_fns.clone(),
        func_index: meta.func_index.clone(),
        ro_vm_start: meta.ro_vm_start,
        ro_bucket: meta.ro_vm_start >> 32,
        has_v0_stack_gaps,
        allow_input_mono,
        ro_bytes: meta.ro_bytes.clone(),
        branch_counts: trace.branch_counts.clone(),
        mem_buckets: trace.mem_buckets.clone(),
        prof_nodes: Vec::new(),
    };

    let mut stats = LiftStats::default();
    let mut tmp_counter = 0usize;
    for &fpc in &trace.hot_fns {
        let cfg = &meta.cfgs[&fpc];
        emit_function(
            &mut ir,
            cfg,
            &meta.insns,
            meta.version,
            snapshot,
            &meta.func_entries,
            &meta.noreturn_fns,
            &meta.cc_info,
            &meta.syscall_index_by_key,
            "internal",
            &mut stats,
            &mut tmp_counter,
            Some(&mut emit_ctx),
        );
    }

    let has_arg10 = meta.version.manual_stack_frame_bump();
    emit_peregrine_entry(&mut ir, snapshot, tier1, &guard, has_arg10);
    emit_peregrine_metadata(&mut ir, &emit_ctx.prof_nodes);

    let pid = std::process::id();
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_dir = std::env::temp_dir().join(format!("peregrine_{}_{}", pid, id));
    fs::create_dir_all(&temp_dir).map_err(|e| format!("mkdir: {}", e))?;
    let cleanup_err = |e: String| {
        let _ = fs::remove_dir_all(&temp_dir);
        e
    };

    let raw_ll = temp_dir.join("raw.ll");
    let opt_bc = temp_dir.join("opt.bc");
    let obj_o = temp_dir.join("out.o");
    let lib_so = temp_dir.join("out.so");
    fs::write(&raw_ll, &ir).map_err(|e| cleanup_err(format!("write raw.ll: {}", e)))?;

    let opt_lvl = match std::env::var("PEREGRINE_OPT_LEVEL") {
        Ok(v) => v,
        Err(_) if hot_fns_count > 320 => "O2".to_string(),
        Err(_) => "O3".to_string(),
    };
    let pass_arg = format!("-passes=default<{}>", opt_lvl);
    let rem = timeout.saturating_sub(t_total.elapsed());
    let mut opt_cmd = Command::new("opt");
    opt_cmd.arg(&pass_arg).arg("-mcpu=native").arg(&raw_ll).arg("-o").arg(&opt_bc);
    run_cmd_with_timeout(&mut opt_cmd, rem, "peregrine opt").map_err(cleanup_err)?;

    let rem = timeout.saturating_sub(t_total.elapsed());
    let mut llc_cmd = Command::new("llc");
    llc_cmd
        .args([
            "-O3",
            "-march=x86-64",
            "-mcpu=native",
            "-relocation-model=pic",
            "-filetype=obj",
        ])
        .arg(&opt_bc)
        .arg("-o")
        .arg(&obj_o);
    run_cmd_with_timeout(&mut llc_cmd, rem, "peregrine llc").map_err(cleanup_err)?;

    let text_bytes = Command::new("size")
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

    let rem = timeout.saturating_sub(t_total.elapsed());
    let mut link_cmd = Command::new("clang");
    link_cmd
        .args(["-shared", "-O2", "-Wl,-z,noexecstack"])
        .arg(&obj_o)
        .arg("-o")
        .arg(&lib_so);
    run_cmd_with_timeout(&mut link_cmd, rem, "peregrine clang").map_err(cleanup_err)?;

    let _ = fs::remove_file(&raw_ll);
    let _ = fs::remove_file(&opt_bc);
    let _ = fs::remove_file(&obj_o);

    let c_path = CString::new(lib_so.to_str().unwrap()).unwrap();
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(cleanup_err("peregrine dlopen failed".to_string()));
    }
    let sym_name = CString::new("condor_entry").unwrap();
    let sym = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
    if sym.is_null() {
        unsafe { libc::dlclose(handle) };
        return Err(cleanup_err("peregrine dlsym failed".to_string()));
    }
    let entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32 =
        unsafe { std::mem::transmute(sym) };

    Ok(PeregrineCompiled {
        guard,
        hot_fns_count,
        total_fns_count,
        compile_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        text_bytes,
        budget_counted: false,
        lib_handle: handle,
        entry_fn,
        temp_dir,
        hit_stats: CachePadded((AtomicU64::new(0), AtomicU64::new(0))),
    })
}

// ============================================================================
// 4. Online V8-Style FeedbackVector, 8-Sample PGO, & Lock-Free Dispatch Slot
// ============================================================================

/// Compact 32-byte read-only dispatch entry for `GuardKind::DirectMapped` specs
/// (2 entries per 64B cache line -> up to 8 specs fit in 4 immutable cache lines with
/// zero cross-core false sharing and branchless mask+compare matching).
#[repr(C)]
#[derive(Clone, Copy)]
struct DirectDispatchEntry {
    expected: u64,
    mask: u64,
    entry_fn: extern "C" fn(*mut CondorCtx, u64, u64, u64, u64, u64) -> i32,
    min_len: u32,
    max_len: u32,
}

impl DirectDispatchEntry {
    fn from_spec(spec: &PeregrineCompiled) -> Self {
        let d = spec.guard.disc;
        let mask: u64 = match d.width {
            0 => 0,
            1 => 0x0000_0000_0000_00ff,
            4 => 0x0000_0000_ffff_ffff,
            8 => u64::MAX,
            w => (1u64 << (w as u32 * 8)).wrapping_sub(1),
        };
        let expected = u64::from_le_bytes(d.bytes) & mask;
        let max_len = if d.width == 0 { 0 } else { u32::MAX };
        Self {
            expected,
            mask,
            entry_fn: spec.entry_fn,
            min_len: d.width as u32,
            max_len,
        }
    }

    #[inline(always)]
    fn disc_key(&self) -> DiscKey {
        DiscKey {
            width: self.min_len as u8,
            bytes: self.expected.to_le_bytes(),
        }
    }
}

/// Outcome of `PeregrineSlot::try_dispatch`: on miss, carries any already-extracted `FastDisc`
/// so Tier-1 feedback doesn't re-read `regions.last()` and `ix_data`.
pub enum DispatchOutcome {
    Hit(DiscKey),
    Miss(Option<FastDisc>),
}

/// Immutable published table of compiled Peregrine Tier 2 specs for one program.
pub struct PeregrineTable {
    /// Non-empty iff every spec in `specs` is `GuardKind::DirectMapped` (100% of Agave 5.0 mainnet).
    direct_entries: Box<[DirectDispatchEntry]>,
    pub specs: Vec<Arc<PeregrineCompiled>>,
}

impl PeregrineTable {
    fn new(specs: Vec<Arc<PeregrineCompiled>>) -> Self {
        let all_direct = !specs.is_empty()
            && specs
                .iter()
                .all(|s| matches!(s.guard.kind, GuardKind::DirectMapped));
        let direct_entries = if all_direct {
            specs
                .iter()
                .map(|s| DirectDispatchEntry::from_spec(s))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        } else {
            Box::new([])
        };
        Self {
            direct_entries,
            specs,
        }
    }
}

struct SamplingSession {
    disc: DiscKey,
    cand_cu: u64,
    target_samples: usize,
    sample_count: usize,
    samples: Vec<ParsedInput>,
    all_single_region: bool,
    trace: PgoTrace,
}

#[derive(Default)]
struct FeedbackState {
    tier1_calls: u64,
    tier1_cu: u64,
    disc0_calls: u64,
    disc1_to_4: HashMap<u8, HashSet<[u8; 4]>>,
    disc1_to_8: HashMap<u8, HashSet<[u8; 8]>>,
    by_disc1: HashMap<DiscKey, (u64, u64)>,
    by_disc4: HashMap<DiscKey, (u64, u64)>,
    by_disc8: HashMap<DiscKey, (u64, u64)>,
    /// Tracks whether a given DiscKey has already been compiled or failed.
    attempted: HashSet<DiscKey>,
}

impl FeedbackState {
    fn record(&mut self, fd: &FastDisc, cu: u64, weight: u64) {
        let w_cu = cu.saturating_mul(weight);
        self.tier1_calls = self.tier1_calls.saturating_add(weight);
        self.tier1_cu = self.tier1_cu.saturating_add(w_cu);
        if fd.ix_data_len == 0 {
            self.disc0_calls = self.disc0_calls.saturating_add(weight);
        } else {
            let b0 = fd.disc8[0];
            let mut d4 = [0u8; 4];
            let w4 = (fd.ix_data_len as usize).min(4);
            d4[..w4].copy_from_slice(&fd.disc8[..w4]);
            let s4 = self.disc1_to_4.entry(b0).or_default();
            if s4.len() < 32 {
                s4.insert(d4);
            }
            let s8 = self.disc1_to_8.entry(b0).or_default();
            if s8.len() < 32 {
                s8.insert(fd.disc8);
            }
        }
        let k1 = DiscKey::from_raw(1, fd.ix_data_len, fd.disc8);
        let e = self.by_disc1.entry(k1).or_default();
        e.0 = e.0.saturating_add(weight);
        e.1 = e.1.saturating_add(w_cu);

        let k4 = DiscKey::from_raw(4, fd.ix_data_len, fd.disc8);
        let e = self.by_disc4.entry(k4).or_default();
        e.0 = e.0.saturating_add(weight);
        e.1 = e.1.saturating_add(w_cu);

        let k8 = DiscKey::from_raw(8, fd.ix_data_len, fd.disc8);
        let e = self.by_disc8.entry(k8).or_default();
        e.0 = e.0.saturating_add(weight);
        e.1 = e.1.saturating_add(w_cu);
    }

    fn infer_width(&self) -> u8 {
        if self.tier1_calls == 0 {
            return 1;
        }
        if self.disc0_calls.saturating_mul(2) >= self.tier1_calls {
            return 0;
        }
        let mut top1_cu = 0u64;
        let mut top1_b0 = 0u8;
        for (k, &(_, cu)) in &self.by_disc1 {
            if k.width == 1 && cu > top1_cu {
                top1_cu = cu;
                top1_b0 = k.bytes[0];
            }
        }
        let n8 = self.disc1_to_8.get(&top1_b0).map(|s| s.len()).unwrap_or(0);
        if n8 > 0 && n8 <= 4 {
            let top8_cu = self.by_disc8.values().map(|v| v.1).max().unwrap_or(0);
            if top8_cu.saturating_mul(2) >= top1_cu {
                return 8;
            }
        }
        let n4 = self.disc1_to_4.get(&top1_b0).map(|s| s.len()).unwrap_or(0);
        if n4 > 0 && n4 <= 4 {
            let top4_cu = self.by_disc4.values().map(|v| v.1).max().unwrap_or(0);
            if top4_cu.saturating_mul(2) >= top1_cu {
                return 4;
            }
        }
        1
    }

    fn next_candidate(&self) -> Option<(DiscKey, u64)> {
        let prog_thresh = PEREGRINE_PROG_CU.load(Ordering::Relaxed);
        let cand_thresh = PEREGRINE_CAND_CU.load(Ordering::Relaxed);
        let min_calls = PEREGRINE_CAND_CALLS.load(Ordering::Relaxed);
        if self.tier1_cu < prog_thresh || self.tier1_calls < min_calls {
            return None;
        }
        let w = self.infer_width();
        let map = match w {
            8 => &self.by_disc8,
            4 => &self.by_disc4,
            _ => &self.by_disc1,
        };
        let mut best: Option<(DiscKey, u64)> = None;
        // Skip ultra-tiny (<1000 avg CU/call) discriminators where T1 is already optimal and
        // extra T2 specialization / L1i footprint does not pay off (e.g. ~118-CU SPL Token transfers).
        let min_avg_cu: u64 = if super::config().async_compile { 1000 } else { 0 };
        for (&k, &(calls, cu)) in map {
            if self.attempted.contains(&k) {
                continue;
            }
            if calls >= (min_calls / 2).max(8)
                && cu >= cand_thresh
                && cu >= calls.saturating_mul(min_avg_cu)
                && cu.saturating_mul(100) >= self.tier1_cu.saturating_mul(4)
            {
                if best.map_or(true, |(_, bcu)| cu > bcu) {
                    best = Some((k, cu));
                }
            }
        }
        best
    }
}

#[derive(Default)]
struct PeregrineInner {
    current: Option<Arc<PeregrineTable>>,
    retired: Vec<Arc<PeregrineTable>>,
    feedback: FeedbackState,
    sampling: Option<SamplingSession>,
}

/// Telemetry record for one compiled Peregrine Tier 2 specialization.
#[derive(Clone, Debug)]
pub struct PeregrineSpecTelemetry {
    pub executable_ptr: usize,
    pub disc: DiscKey,
    pub guard_kind: &'static str,
    pub hot_fns: usize,
    pub total_fns: usize,
    pub compile_ms: f64,
    pub text_bytes: usize,
    pub hits: u64,
    pub hit_cu: u64,
}

fn peregrine_telemetry_map() -> &'static Mutex<Vec<PeregrineSpecTelemetry>> {
    static VEC: OnceLock<Mutex<Vec<PeregrineSpecTelemetry>>> = OnceLock::new();
    VEC.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn reset_telemetry() {
    peregrine_telemetry_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

pub fn telemetry_snapshot() -> Vec<PeregrineSpecTelemetry> {
    peregrine_telemetry_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

struct PeregrineHot {
    table_ptr: AtomicPtr<PeregrineTable>,
    sampling_active: AtomicBool,
    feedback_done: AtomicBool,
}

/// Per-`Executable` Peregrine Tier 2 slot embedded in `CondorSlot`.
/// Read-mostly dispatch pointers (`hot`) are cache-line-isolated from `feedback_tick`
/// and `inner` so T1 feedback increments never invalidate T2 dispatch lines across cores.
pub struct PeregrineSlot {
    hot: CachePadded<PeregrineHot>,
    feedback_tick: CachePadded<AtomicU64>,
    inner: Mutex<PeregrineInner>,
}

impl std::fmt::Debug for PeregrineSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PeregrineSlot")
            .field(
                "active",
                &(!self.hot.table_ptr.load(Ordering::Relaxed).is_null()),
            )
            .finish()
    }
}

impl Default for PeregrineSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl PeregrineSlot {
    pub fn new() -> Self {
        Self {
            hot: CachePadded(PeregrineHot {
                table_ptr: AtomicPtr::new(std::ptr::null_mut()),
                sampling_active: AtomicBool::new(false),
                feedback_done: AtomicBool::new(false),
            }),
            feedback_tick: CachePadded(AtomicU64::new(0)),
            inner: Mutex::new(PeregrineInner::default()),
        }
    }

    pub fn reset(&self) {
        self.hot
            .table_ptr
            .store(std::ptr::null_mut(), Ordering::Release);
        self.hot.sampling_active.store(false, Ordering::Release);
        self.hot.feedback_done.store(false, Ordering::Release);
        self.feedback_tick.store(0, Ordering::Relaxed);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.current = None;
        g.retired.clear();
        g.feedback = FeedbackState::default();
        g.sampling = None;
    }

    #[inline(always)]
    pub fn has_specs(&self) -> bool {
        !self.hot.table_ptr.load(Ordering::Acquire).is_null()
    }

    /// Ultra-cheap lock-free gate before extracting discriminators for Tier 2 feedback.
    /// Returns `false` immediately once Tier 2 is saturated (`cur_specs >= max_specs`) or
    /// currently sampling, and samples 1-in-8 calls in async production mode.
    #[inline(always)]
    pub fn wants_feedback(&self) -> bool {
        if !TELEMETRY_ENABLED.load(Ordering::Relaxed)
            || self.hot.feedback_done.load(Ordering::Relaxed)
            || self.hot.sampling_active.load(Ordering::Relaxed)
        {
            return false;
        }
        if !super::config().async_compile {
            return true;
        }
        (self.feedback_tick.fetch_add(1, Ordering::Relaxed) & 7) == 0
    }

    #[inline(always)]
    fn get_table_ref(&self) -> Option<&PeregrineTable> {
        let p = self.hot.table_ptr.load(Ordering::Acquire);
        if p.is_null() {
            None
        } else {
            Some(unsafe { &*p })
        }
    }

    /// Hot-path Tier 2 dispatch. Returns `DispatchOutcome::Hit(disc_key)` if executed in
    /// Peregrine Tier 2, or `DispatchOutcome::Miss(cached_fd)` to fall through to Condor Tier 1.
    #[inline(always)]
    pub fn try_dispatch<C: ContextObject>(
        &self,
        executable: &Executable<C>,
        tier1: &CondorCompiled,
        vm: &mut EbpfVm<C>,
    ) -> DispatchOutcome {
        let Some(table) = self.get_table_ref() else {
            return DispatchOutcome::Miss(None);
        };
        // Fast O(1) direct-mapped path for Agave 5.0: match compact 32B read-only
        // `direct_entries` FIRST (zero stack scan on miss!) and fuse stack verification into
        // `populate_regions_fast` on hit (1 pass over `regions[..5]` instead of 2!).
        if !table.direct_entries.is_empty() {
            let Some(fd) = fast_extract_disc_from_vm(vm) else {
                return DispatchOutcome::Miss(None);
            };
            let disc_u64 = u64::from_le_bytes(fd.disc8);
            let ix_len = fd.ix_data_len as u32;
            for e in table.direct_entries.iter() {
                if ix_len >= e.min_len && ix_len <= e.max_len && (disc_u64 & e.mask) == e.expected {
                    let dk = e.disc_key();
                    if invoke_condor_entry_verified(
                        e.entry_fn,
                        &tier1.syscalls,
                        tier1.tier1_fn_ptrs.as_ptr(),
                        tier1.tier1_call_reg_ptr,
                        executable,
                        vm,
                    ) {
                        return DispatchOutcome::Hit(dk);
                    }
                    return DispatchOutcome::Miss(Some(fd));
                }
            }
            return DispatchOutcome::Miss(Some(fd));
        }
        if let Some(buf) = fast_dispatch_input_slice(executable, vm) {
            let Some(fd) = fast_extract_disc(buf) else {
                return DispatchOutcome::Miss(None);
            };
            for spec in &table.specs {
                if spec.guard.matches(buf, &fd) {
                    let dk = spec.guard.disc;
                    spec.invoke(tier1, executable, vm);
                    return DispatchOutcome::Hit(dk);
                }
            }
            return DispatchOutcome::Miss(Some(fd));
        }
        // Fallback direct-mapped multi-region input fast path (mixed table)
        if !verify_stack_for_peregrine(executable, vm) {
            return DispatchOutcome::Miss(None);
        }
        let Some(fd) = fast_extract_disc_from_vm(vm) else {
            return DispatchOutcome::Miss(None);
        };
        for spec in &table.specs {
            if spec.guard.matches_direct(&fd) {
                let dk = spec.guard.disc;
                spec.invoke(tier1, executable, vm);
                return DispatchOutcome::Hit(dk);
            }
        }
        DispatchOutcome::Miss(Some(fd))
    }

    /// If a PGO sampling session is active and this invocation matches the target discriminator,
    /// execute it via the exact sBPF interpreter while recording `hot_fns` + branch counts.
    /// Returns `Some((Option<ParsedInput>, PgoTrace))` if sampled.
    pub fn try_pgo_sample<C: ContextObject>(
        &self,
        executable: &Executable<C>,
        tier1: &CondorCompiled,
        vm: &mut EbpfVm<C>,
        call_frames: &mut [CallFrame],
    ) -> Option<(Option<ParsedInput>, PgoTrace)> {
        if !self.hot.sampling_active.load(Ordering::Acquire) {
            return None;
        }
        let target_disc = {
            let g = self.inner.try_lock().ok()?;
            g.sampling.as_ref()?.disc
        };
        let parsed: Option<ParsedInput> = if let Some(buf) = single_input_region_slice(vm) {
            let fd = fast_extract_disc(buf)?;
            if !target_disc.matches(fd.ix_data_len, fd.disc8) {
                return None;
            }
            Some(parse_input_header(buf)?)
        } else {
            let fd = fast_extract_disc_from_vm(vm)?;
            if !target_disc.matches(fd.ix_data_len, fd.disc8) {
                return None;
            }
            None
        };

        let version = tier1.meta.version;
        let ro_bucket = tier1.meta.ro_vm_start >> 32;
        let insns = &tier1.meta.insns;
        let mut trace = PgoTrace::default();
        trace.hot_fns.insert(tier1.meta.entry_pc);

        let mut interp = Interpreter::new(vm, executable, vm.registers, call_frames);
        loop {
            let pc = interp.reg[11] as usize;
            if let Some(insn) = insns.get(pc).and_then(|x| *x) {
                let base_reg = if is_load_op(insn.op, version).is_some() {
                    Some(insn.src as usize)
                } else if is_store_op(insn.op, version).is_some() {
                    Some(insn.dst as usize)
                } else {
                    None
                };
                if let Some(r) = base_reg {
                    if r != 10 {
                        let vaddr = interp.reg[r].wrapping_add(insn.off as i64 as u64);
                        let b = vaddr >> 32;
                        let bit = if b == 4 {
                            BUCKET_INP
                        } else if b == 3 {
                            BUCKET_HEAP
                        } else if b == 2 {
                            BUCKET_STK
                        } else if b == ro_bucket {
                            BUCKET_RO
                        } else {
                            BUCKET_OTHER
                        };
                        let e = trace.mem_buckets.entry(pc).or_default();
                        e.0 |= bit;
                        e.1 = e.1.saturating_add(1);
                    }
                }
            }
            let depth_before = interp.vm.call_depth;
            let ok = interp.step();
            let next_pc = interp.reg[11] as usize;
            if ok {
                let depth_after = interp.vm.call_depth;
                if depth_after > depth_before {
                    trace.hot_fns.insert(next_pc);
                    if let Some(insn) = insns.get(pc).and_then(|x| *x) {
                        if insn.op == ebpf::CALL_REG {
                            trace.hot_call_reg_targets.insert(next_pc);
                        }
                    }
                } else if depth_after == depth_before {
                    if let Some(insn) = insns.get(pc).and_then(|x| *x) {
                        if is_cond_jmp(insn.op, version) {
                            let e = trace.branch_counts.entry(pc).or_default();
                            if next_pc == pc.strict_add(insn.slots) {
                                e.1 = e.1.saturating_add(1);
                            } else {
                                e.0 = e.0.saturating_add(1);
                            }
                        }
                    }
                }
            } else {
                break;
            }
        }
        Some((parsed, trace))
    }

    #[inline(always)]
    pub fn record_tier2_hit(&self, exec_ptr: usize, disc: DiscKey, cu: u64) {
        if !TELEMETRY_ENABLED.load(Ordering::Relaxed) {
            return;
        }
        thread_local! {
            static TL_T2_TEL: std::cell::Cell<(usize, DiscKey, u64, u64)> =
                const { std::cell::Cell::new((0, DiscKey { width: 0, bytes: [0; 8] }, 0, 0)) };
        }
        let flush = TL_T2_TEL.with(|cell| {
            let (ep, dk, cnt, sum_cu) = cell.get();
            if (ep == exec_ptr && dk == disc) || cnt == 0 {
                let nc = cnt.saturating_add(1);
                let ncu = sum_cu.wrapping_add(cu);
                if nc >= 64 {
                    cell.set((exec_ptr, disc, 0, 0));
                    Some((nc, ncu))
                } else {
                    cell.set((exec_ptr, disc, nc, ncu));
                    None
                }
            } else {
                Some((1, cu))
            }
        });
        let Some((dc, dcu)) = flush else {
            return;
        };
        let Some(table) = self.get_table_ref() else {
            return;
        };
        for spec in &table.specs {
            if spec.guard.disc == disc {
                let h = spec.hit_stats.0.0.fetch_add(dc, Ordering::Relaxed).wrapping_add(dc);
                let hcu = spec.hit_stats.0.1.fetch_add(dcu, Ordering::Relaxed).wrapping_add(dcu);
                if let Ok(mut vec) = peregrine_telemetry_map().try_lock() {
                    for e in vec.iter_mut() {
                        if e.executable_ptr == exec_ptr && e.disc == disc {
                            e.hits = h;
                            e.hit_cu = hcu;
                            break;
                        }
                    }
                }
                break;
            }
        }
    }

    /// Record a Tier 1 execution in the feedback vector and start PGO sampling if a hot
    /// discriminator crosses thresholds.
    pub fn record_tier1_feedback(&self, fd: Option<FastDisc>, cu: u64) {
        let Some(fd) = fd else { return };
        if self.hot.feedback_done.load(Ordering::Relaxed)
            || self.hot.sampling_active.load(Ordering::Acquire)
        {
            return;
        }
        let max_specs = PEREGRINE_MAX_SPECS.load(Ordering::Relaxed) as usize;
        let Ok(mut g) = self.inner.try_lock() else {
            return;
        };
        let cur_specs = g.current.as_ref().map(|t| t.specs.len()).unwrap_or(0);
        if cur_specs >= max_specs {
            self.hot.feedback_done.store(true, Ordering::Release);
            return;
        }
        if g.sampling.is_some() {
            return;
        }
        let weight = if super::config().async_compile { 8 } else { 1 };
        g.feedback.record(&fd, cu, weight);
        // Stop paying feedback overhead on consistently ultra-tiny-CU programs (e.g. ~118-CU Token transfers).
        if super::config().async_compile
            && g.feedback.tier1_calls >= 512
            && g.feedback.tier1_cu < g.feedback.tier1_calls.saturating_mul(800)
        {
            self.hot.feedback_done.store(true, Ordering::Release);
            return;
        }
        if let Some((cand, cand_cu)) = g.feedback.next_candidate() {
            g.feedback.attempted.insert(cand);
            let target_samples = PEREGRINE_SAMPLE_CALLS.load(Ordering::Relaxed) as usize;
            g.sampling = Some(SamplingSession {
                disc: cand,
                cand_cu,
                target_samples,
                sample_count: 0,
                samples: Vec::with_capacity(target_samples),
                all_single_region: true,
                trace: PgoTrace::default(),
            });
            self.hot.sampling_active.store(true, Ordering::Release);
        }
    }

    /// Re-allow a discriminator whose queued Tier-2 job was displaced by a higher-ROI job.
    pub(crate) fn revert_attempted(&self, disc: &DiscKey) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.feedback.attempted.remove(disc);
    }

    /// Publish a freshly compiled Peregrine Tier 2 specialization atomically.
    pub(crate) fn publish_spec(
        &self,
        exec_ptr: usize,
        disc: DiscKey,
        compiled: PeregrineCompiled,
    ) {
        if compiled.budget_counted {
            super::record_code_bytes_added(compiled.text_bytes);
        }
        {
            let mut tel = peregrine_telemetry_map()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tel.push(PeregrineSpecTelemetry {
                executable_ptr: exec_ptr,
                disc,
                guard_kind: compiled.guard.kind_tag(),
                hot_fns: compiled.hot_fns_count,
                total_fns: compiled.total_fns_count,
                compile_ms: compiled.compile_ms,
                text_bytes: compiled.text_bytes,
                hits: 0,
                hit_cu: 0,
            });
        }
        let max_specs = PEREGRINE_MAX_SPECS.load(Ordering::Relaxed) as usize;
        let new_spec = Arc::new(compiled);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut specs = g
            .current
            .as_ref()
            .map(|t| t.specs.clone())
            .unwrap_or_default();
        specs.push(new_spec);
        let saturated = specs.len() >= max_specs;
        let new_table = Arc::new(PeregrineTable::new(specs));
        let raw = Arc::as_ptr(&new_table) as *mut PeregrineTable;
        if let Some(old) = g.current.replace(new_table) {
            g.retired.push(old);
        }
        self.hot.table_ptr.store(raw, Ordering::Release);
        if saturated {
            self.hot.feedback_done.store(true, Ordering::Release);
        }
    }

    /// Append a completed PGO sample; when the sample window finishes, build the invariant
    /// guard and submit/compile the Peregrine Tier 2 LLVM `-O3` artifact.
    pub fn finish_pgo_sample<C: ContextObject>(
        &self,
        slot: &Arc<CondorSlot>,
        executable: &Executable<C>,
        tier1: &Arc<CondorCompiled>,
        parsed: Option<ParsedInput>,
        trace: PgoTrace,
    ) {
        let ready: Option<(DiscKey, u64, Vec<ParsedInput>, bool, PgoTrace)> = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(sess) = g.sampling.as_mut() else {
                self.hot.sampling_active.store(false, Ordering::Release);
                return;
            };
            sess.trace.merge_from(&trace);
            sess.sample_count = sess.sample_count.saturating_add(1);
            if let Some(p) = parsed {
                sess.samples.push(p);
            } else {
                sess.all_single_region = false;
            }
            if sess.sample_count >= sess.target_samples {
                let done = g.sampling.take().unwrap();
                self.hot.sampling_active.store(false, Ordering::Release);
                Some((
                    done.disc,
                    done.cand_cu,
                    done.samples,
                    done.all_single_region,
                    done.trace,
                ))
            } else {
                None
            }
        };

        let Some((disc, cand_cu, samples, all_single_region, merged_trace)) = ready else {
            return;
        };
        let guard = if all_single_region && !samples.is_empty() {
            build_invariant_guard(disc, &samples)
        } else {
            PeregrineGuard {
                disc,
                kind: GuardKind::DirectMapped,
            }
        };
        let exec_ptr = std::ptr::from_ref(executable) as usize;
        let snapshot = ProgramSnapshot::from_executable(executable);
        if super::config().async_compile {
            let ok = super::submit_tier2(
                exec_ptr,
                Arc::clone(slot),
                Arc::clone(tier1),
                snapshot,
                disc,
                guard,
                merged_trace,
                cand_cu,
            );
            if !ok {
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.feedback.attempted.remove(&disc);
            }
            return;
        }
        match compile_peregrine_spec_from_snapshot(&snapshot, tier1, guard, merged_trace) {
            Ok(mut compiled) => {
                compiled.budget_counted = true;
                self.publish_spec(exec_ptr, disc, compiled);
            }
            Err(err) => {
                if std::env::var("CONDOR_DIAG").is_ok() {
                    eprintln!("[PEREGRINE] compile failed for disc {:?}: {}", disc, err);
                }
            }
        }
    }
}

/// Infer the strongest invariant `PeregrineGuard` (`Exact` or longest fixed `Prefix` + optional
/// `FixedTail`) that holds across all sampled `ParsedInput`s for `disc`.
fn build_invariant_guard(disc: DiscKey, samples: &[ParsedInput]) -> PeregrineGuard {
    let first = &samples[0];
    let n = first.num_accounts;
    let all_same_num = samples.iter().all(|s| s.num_accounts == n);
    let all_same_tail = samples.iter().all(|s| {
        s.ix_len_off == first.ix_len_off
            && s.ix_data_off == first.ix_data_off
            && s.ix_data_len == first.ix_data_len
            && s.prog_id_off == first.prog_id_off
            && s.program_id == first.program_id
    });
    let fixed_tail = if all_same_tail {
        let mut program_id_u64 = [0u64; 4];
        for k in 0..4 {
            program_id_u64[k] = read_u64_le(&first.program_id, 8usize.strict_mul(k));
        }
        Some(FixedTail {
            ix_len_off: first.ix_len_off,
            ix_data_off: first.ix_data_off,
            ix_data_len: first.ix_data_len,
            prog_id_off: first.prog_id_off,
            program_id_u64,
        })
    } else {
        None
    };

    // Check full ExactShape invariance (only when all accounts are tracked <= 32)
    if all_same_num && (n as usize) <= MAX_PEREGRINE_ACCOUNTS {
        if let Some(tail) = fixed_tail {
            let mut accounts = Vec::with_capacity(n as usize);
            let mut all_ok = true;
            for i in 0..(n as usize) {
                if let Some(ga) = GuardedAccount::from_samples(samples, i) {
                    accounts.push(ga);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let min_buf_len = (tail.prog_id_off as usize) + 32;
                return PeregrineGuard {
                    disc,
                    kind: GuardKind::Exact {
                        num_accounts: n,
                        tail,
                        min_buf_len,
                        accounts,
                    },
                };
            }
        }
    }

    // Otherwise find longest structurally-invariant prefix `0..P` across all samples
    let min_tracked = samples
        .iter()
        .map(|s| s.tracked_accounts as usize)
        .min()
        .unwrap_or(0);
    let mut prefix_accounts = Vec::new();
    let mut min_buf_len = 8usize;
    for i in 0..min_tracked {
        if let Some(ga) = GuardedAccount::from_samples(samples, i) {
            let end = if ga.dup == NON_DUP_MARKER {
                (ga.rent_off as usize) + 8
            } else {
                (ga.hdr_off as usize) + 8
            };
            min_buf_len = min_buf_len.max(end);
            prefix_accounts.push(ga);
        } else {
            break;
        }
    }
    if let Some(tail) = &fixed_tail {
        min_buf_len = min_buf_len.max((tail.prog_id_off as usize) + 32);
    }
    PeregrineGuard {
        disc,
        kind: GuardKind::Prefix {
            exact_num_accounts: if all_same_num { Some(n) } else { None },
            fixed_tail,
            min_buf_len,
            prefix_accounts,
        },
    }
}

// ============================================================================
// 5. Optional Mainnet Shape Profiler (`PEREGRINE_SHAPE_REPORT=1`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExactShapeKey {
    pub disc_width: u8,
    pub disc: [u8; 8],
    pub ix_data_len: u32,
    pub num_accounts: u8,
    pub accounts: Vec<ExactAccountShape>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExactAccountShape {
    pub dup: u8,
    pub is_signer: u8,
    pub is_writable: u8,
    pub is_executable: u8,
    pub pad4: u32,
    pub owner: [u8; 32],
    pub data_len: u64,
    pub rent_epoch: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RelaxedShapeKey {
    pub disc_width: u8,
    pub disc: [u8; 8],
    pub num_accounts: u8,
    pub accounts: Vec<(u8, u8, u8, u8, [u8; 32])>,
}

#[derive(Default)]
struct ProgramShapeProfile {
    program_id: [u8; 32],
    total_calls: u64,
    total_cu: u64,
    unparsed_calls: u64,
    disc0_calls: u64,
    disc1_to_disc4: HashMap<u8, HashSet<[u8; 4]>>,
    disc1_to_disc8: HashMap<u8, HashSet<[u8; 8]>>,
    by_disc1: HashMap<(u8, u8), (u64, u64)>,
    by_disc4: HashMap<(u8, [u8; 4]), (u64, u64)>,
    by_disc8: HashMap<(u8, [u8; 8]), (u64, u64)>,
    exact_1: HashMap<ExactShapeKey, (u64, u64)>,
    exact_8: HashMap<ExactShapeKey, (u64, u64)>,
    relaxed_1: HashMap<RelaxedShapeKey, (u64, u64)>,
    relaxed_8: HashMap<RelaxedShapeKey, (u64, u64)>,
}

fn shape_profile_map() -> &'static Mutex<HashMap<usize, ProgramShapeProfile>> {
    static MAP: OnceLock<Mutex<HashMap<usize, ProgramShapeProfile>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn reset_shape_profile() {
    shape_profile_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

fn make_exact_key(p: &ParsedInput, w: u8) -> ExactShapeKey {
    let eff_w = (w as u32).min(p.ix_data_len) as u8;
    let mut disc = [0u8; 8];
    disc[..eff_w as usize].copy_from_slice(&p.disc8[..eff_w as usize]);
    let accounts = p.accounts[..p.tracked_accounts as usize]
        .iter()
        .map(|a| ExactAccountShape {
            dup: a.dup,
            is_signer: a.is_signer,
            is_writable: a.is_writable,
            is_executable: a.is_executable,
            pad4: a.pad4,
            owner: a.owner,
            data_len: a.data_len,
            rent_epoch: a.rent_epoch,
        })
        .collect();
    ExactShapeKey {
        disc_width: eff_w,
        disc,
        ix_data_len: p.ix_data_len,
        num_accounts: p.num_accounts,
        accounts,
    }
}

fn make_relaxed_key(p: &ParsedInput, w: u8) -> RelaxedShapeKey {
    let eff_w = (w as u32).min(p.ix_data_len) as u8;
    let mut disc = [0u8; 8];
    disc[..eff_w as usize].copy_from_slice(&p.disc8[..eff_w as usize]);
    let accounts = p.accounts[..p.tracked_accounts as usize]
        .iter()
        .map(|a| (a.dup, a.is_signer, a.is_writable, a.is_executable, a.owner))
        .collect();
    RelaxedShapeKey {
        disc_width: eff_w,
        disc,
        num_accounts: p.num_accounts,
        accounts,
    }
}

pub fn record_shape_sample(exec_ptr: usize, parsed: Option<&ParsedInput>, cu: u64) {
    let mut map = shape_profile_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prof = map.entry(exec_ptr).or_default();
    prof.total_calls = prof.total_calls.saturating_add(1);
    prof.total_cu = prof.total_cu.saturating_add(cu);
    let Some(p) = parsed else {
        prof.unparsed_calls = prof.unparsed_calls.saturating_add(1);
        return;
    };
    prof.program_id = p.program_id;
    if p.ix_data_len == 0 {
        prof.disc0_calls = prof.disc0_calls.saturating_add(1);
    } else {
        let b0 = p.disc8[0];
        let mut d4 = [0u8; 4];
        let w4 = p.ix_data_len.min(4) as usize;
        d4[..w4].copy_from_slice(&p.disc8[..w4]);
        let s4 = prof.disc1_to_disc4.entry(b0).or_default();
        if s4.len() < 64 {
            s4.insert(d4);
        }
        let s8 = prof.disc1_to_disc8.entry(b0).or_default();
        if s8.len() < 64 {
            s8.insert(p.disc8);
        }
    }
    let k1 = (if p.ix_data_len > 0 { 1 } else { 0 }, p.disc8[0]);
    let e = prof.by_disc1.entry(k1).or_default();
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(cu);
    let w4 = p.ix_data_len.min(4) as u8;
    let mut d4 = [0u8; 4];
    d4[..w4 as usize].copy_from_slice(&p.disc8[..w4 as usize]);
    let e = prof.by_disc4.entry((w4, d4)).or_default();
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(cu);
    let w8 = p.ix_data_len.min(8) as u8;
    let e = prof.by_disc8.entry((w8, p.disc8)).or_default();
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(cu);
    let e = prof.exact_1.entry(make_exact_key(p, 1)).or_default();
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(cu);
    let e = prof.exact_8.entry(make_exact_key(p, 8)).or_default();
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(cu);
    let e = prof.relaxed_1.entry(make_relaxed_key(p, 1)).or_default();
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(cu);
    let e = prof.relaxed_8.entry(make_relaxed_key(p, 8)).or_default();
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(cu);
}

fn infer_disc_width_prof(prof: &ProgramShapeProfile) -> u8 {
    if prof.total_calls == 0 {
        return 1;
    }
    let parsed_calls = prof.total_calls.saturating_sub(prof.unparsed_calls).max(1);
    if prof.disc0_calls.saturating_mul(2) >= parsed_calls {
        return 0;
    }
    let mut top1_cu = 0u64;
    let mut top1_b0 = 0u8;
    for (&(has, b0), &(_c, cu)) in &prof.by_disc1 {
        if has == 1 && cu > top1_cu {
            top1_cu = cu;
            top1_b0 = b0;
        }
    }
    let n8 = prof.disc1_to_disc8.get(&top1_b0).map(|s| s.len()).unwrap_or(0);
    if n8 > 0 && n8 <= 4 {
        let top8_cu = prof.by_disc8.values().map(|v| v.1).max().unwrap_or(0);
        if top8_cu.saturating_mul(2) >= top1_cu {
            return 8;
        }
    }
    let n4 = prof.disc1_to_disc4.get(&top1_b0).map(|s| s.len()).unwrap_or(0);
    if n4 > 0 && n4 <= 4 {
        let top4_cu = prof.by_disc4.values().map(|v| v.1).max().unwrap_or(0);
        if top4_cu.saturating_mul(2) >= top1_cu {
            return 4;
        }
    }
    1
}

fn top_k_cu_pct<K>(m: &HashMap<K, (u64, u64)>, total_cu: u64, k: usize) -> (f64, usize) {
    let mut vals: Vec<u64> = m.values().map(|&(_, cu)| cu).collect();
    vals.sort_unstable_by(|a, b| b.cmp(a));
    let sum: u64 = vals.iter().take(k).sum();
    let pct = if total_cu > 0 {
        100.0 * sum as f64 / total_cu as f64
    } else {
        0.0
    };
    (pct, vals.len())
}

pub fn print_shape_report() {
    let map = shape_profile_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut rows: Vec<(usize, &ProgramShapeProfile)> =
        map.iter().map(|(&k, v)| (k, v)).collect();
    rows.sort_by(|a, b| b.1.total_cu.cmp(&a.1.total_cu));
    eprintln!(
        "\n=== PEREGRINE SHAPE PROFILE (top 30 programs by CU) ===\n\
         {:>10} {:>6} {:>9} {:>3} {:>6} | {:>13} | {:>15} | {:>15} | {:>15}",
        "prog_id",
        "calls",
        "M_CU",
        "W",
        "unprs",
        "disc top1/4",
        "exact top1/4/8",
        "relax top1/4/8",
        "uniq(d/ex/rl)"
    );
    let mut grand_cu = 0u64;
    let mut grand_ex4 = 0u64;
    let mut grand_d4 = 0u64;
    for (_, prof) in rows.iter().take(30) {
        if prof.total_cu < 5_000_000 {
            continue;
        }
        let w = infer_disc_width_prof(prof);
        let (d1, d4, dn) = match w {
            8 => {
                let (p1, n) = top_k_cu_pct(&prof.by_disc8, prof.total_cu, 1);
                let (p4, _) = top_k_cu_pct(&prof.by_disc8, prof.total_cu, 4);
                (p1, p4, n)
            }
            4 => {
                let (p1, n) = top_k_cu_pct(&prof.by_disc4, prof.total_cu, 1);
                let (p4, _) = top_k_cu_pct(&prof.by_disc4, prof.total_cu, 4);
                (p1, p4, n)
            }
            _ => {
                let (p1, n) = top_k_cu_pct(&prof.by_disc1, prof.total_cu, 1);
                let (p4, _) = top_k_cu_pct(&prof.by_disc1, prof.total_cu, 4);
                (p1, p4, n)
            }
        };
        let exact_map = if w == 8 { &prof.exact_8 } else { &prof.exact_1 };
        let relax_map = if w == 8 { &prof.relaxed_8 } else { &prof.relaxed_1 };
        let (ex1, exn) = top_k_cu_pct(exact_map, prof.total_cu, 1);
        let (ex4, _) = top_k_cu_pct(exact_map, prof.total_cu, 4);
        let (ex8, _) = top_k_cu_pct(exact_map, prof.total_cu, 8);
        let (rl1, rln) = top_k_cu_pct(relax_map, prof.total_cu, 1);
        let (rl4, _) = top_k_cu_pct(relax_map, prof.total_cu, 4);
        let (rl8, _) = top_k_cu_pct(relax_map, prof.total_cu, 8);
        grand_cu = grand_cu.saturating_add(prof.total_cu);
        grand_ex4 = grand_ex4.saturating_add((prof.total_cu as f64 * ex4 / 100.0) as u64);
        grand_d4 = grand_d4.saturating_add((prof.total_cu as f64 * d4 / 100.0) as u64);
        let pid_hex: String = prof.program_id[..4]
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect();
        eprintln!(
            "{:>10} {:>6} {:>9.2} {:>3} {:>6} | {:>5.1}/{:>5.1}% | {:>4.1}/{:>4.1}/{:>4.1}% | {:>4.1}/{:>4.1}/{:>4.1}% | {:>3}/{:>4}/{:>4}",
            pid_hex, prof.total_calls, prof.total_cu as f64 / 1e6, w, prof.unparsed_calls,
            d1, d4, ex1, ex4, ex8, rl1, rl4, rl8, dn, exn, rln,
        );
    }
    if grand_cu > 0 {
        eprintln!(
            "--- HOT AGGREGATE ({:.1}M CU): disc-top4={:.1}%  exact-top4={:.1}% ---\n",
            grand_cu as f64 / 1e6,
            100.0 * grand_d4 as f64 / grand_cu as f64,
            100.0 * grand_ex4 as f64 / grand_cu as f64,
        );
    }
    let _ = BTreeMap::<usize, usize>::new();
}
