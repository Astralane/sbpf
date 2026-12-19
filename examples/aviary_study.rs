#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::ptr_as_ptr)]

use solana_sbpf::{
    aligned_memory::AlignedMemory,
    aviary::{self, condor, peregrine},
    declare_builtin_function, ebpf,
    elf::Executable,
    error::ProgramResult,
    memory_region::{AccessType, MemoryRegion},
    program::{BuiltinProgram, SBPFVersion},
    test_utils::{create_memory_mapping, TestContextObject},
    vm::{CallFrame, Config, ContextObject, EbpfVm, ExecutionMode},
};
use std::{
    fs,
    io::Write as IoWrite,
    mem,
    os::raw::c_int,
    path::Path,
    sync::Arc,
    time::Instant,
};

// ============================================================================
// Linux perf_event_open wrapper (zero-multiplexing AMD Zen 5 hardware PMU)
// ============================================================================

const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_TYPE_HW_CACHE: u32 = 3;
const PERF_TYPE_RAW: u32 = 4;

const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
const PERF_COUNT_HW_BRANCH_INSTRUCTIONS: u64 = 4;
const PERF_COUNT_HW_BRANCH_MISSES: u64 = 5;
const PERF_COUNT_HW_STALLED_CYCLES_FRONTEND: u64 = 7;

const PERF_COUNT_HW_CACHE_L1D: u64 = 0;
const PERF_COUNT_HW_CACHE_DTLB: u64 = 3;
const PERF_COUNT_HW_CACHE_ITLB: u64 = 4;
const PERF_COUNT_HW_CACHE_OP_READ: u64 = 0;
const PERF_COUNT_HW_CACHE_RESULT_ACCESS: u64 = 0;
const PERF_COUNT_HW_CACHE_RESULT_MISS: u64 = 1;

const fn hw_cache_cfg(cache: u64, op: u64, res: u64) -> u64 {
    cache | (op << 8) | (res << 16)
}

const PERF_FORMAT_TOTAL_TIME_ENABLED: u64 = 1 << 0;
const PERF_FORMAT_TOTAL_TIME_RUNNING: u64 = 1 << 1;

const PERF_EVENT_IOC_ENABLE: libc::c_ulong = 0x2400;
const PERF_EVENT_IOC_DISABLE: libc::c_ulong = 0x2401;
const PERF_EVENT_IOC_RESET: libc::c_ulong = 0x2403;

#[repr(C)]
#[derive(Clone, Copy)]
struct PerfEventAttr {
    type_: u32,
    size: u32,
    config: u64,
    sample_period_or_freq: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events_or_watermark: u32,
    bp_type: u32,
    config1: u64,
    config2: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    sample_max_stack: u16,
    __reserved_2: u16,
    aux_sample_size: u32,
    __reserved_3: u32,
    sig_data: u64,
    config3: u64,
}

impl PerfEventAttr {
    fn new(type_: u32, config: u64) -> Self {
        let mut a: Self = unsafe { mem::zeroed() };
        a.type_ = type_;
        a.size = mem::size_of::<Self>() as u32;
        a.config = config;
        a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        // disabled (bit 0) | exclude_kernel (bit 5) | exclude_hv (bit 6)
        a.flags = (1 << 0) | (1 << 5) | (1 << 6);
        a
    }
}

struct PerfCounter {
    name: &'static str,
    fd: c_int,
}

impl PerfCounter {
    fn open(name: &'static str, type_: u32, config: u64) -> Result<Self, String> {
        let attr = PerfEventAttr::new(type_, config);
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                &attr as *const PerfEventAttr,
                0 as libc::pid_t,
                -1 as c_int,
                -1 as c_int,
                0 as libc::c_ulong,
            ) as c_int
        };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("perf_event_open({}) failed: {}", name, err));
        }
        Ok(Self { name, fd })
    }

    fn reset_and_enable(&self) {
        unsafe {
            libc::ioctl(self.fd, PERF_EVENT_IOC_RESET, 0);
            libc::ioctl(self.fd, PERF_EVENT_IOC_ENABLE, 0);
        }
    }

    fn disable(&self) {
        unsafe {
            libc::ioctl(self.fd, PERF_EVENT_IOC_DISABLE, 0);
        }
    }

    fn read(&self) -> (u64, u64, u64) {
        let mut buf = [0u64; 3];
        let n = unsafe {
            libc::read(
                self.fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                mem::size_of_val(&buf),
            )
        };
        assert_eq!(n as usize, mem::size_of_val(&buf), "short perf read on {}", self.name);
        (buf[0], buf[1], buf[2])
    }
}

impl Drop for PerfCounter {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.fd);
        }
    }
}

// ============================================================================
// Minimal real Solana syscalls (memory ops + stub metadata/CPI syscalls)
// ============================================================================

declare_builtin_function!(
    SyscallNoop0,
    fn rust(
        _ctx: &mut TestContextObject,
        _a1: u64,
        _a2: u64,
        _a3: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        Ok(0)
    }
);

declare_builtin_function!(
    SyscallStackHeight,
    fn rust(
        _ctx: &mut TestContextObject,
        _a1: u64,
        _a2: u64,
        _a3: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        Ok(1)
    }
);

declare_builtin_function!(
    SyscallMemcpy,
    fn rust(
        ctx: &mut TestContextObject,
        dst_addr: u64,
        src_addr: u64,
        n: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        ctx.consume(10u64.saturating_add(n / 8));
        if n > 0 {
            let src = Result::from(ctx.active_mapping().map(AccessType::Load, src_addr, n))?;
            let dst = Result::from(ctx.active_mapping().map(AccessType::Store, dst_addr, n))?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.ptr() as *const u8,
                    dst.ptr() as *mut u8,
                    n as usize,
                );
            }
        }
        Ok(0)
    }
);

declare_builtin_function!(
    SyscallMemmove,
    fn rust(
        ctx: &mut TestContextObject,
        dst_addr: u64,
        src_addr: u64,
        n: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        ctx.consume(10u64.saturating_add(n / 8));
        if n > 0 {
            let src = Result::from(ctx.active_mapping().map(AccessType::Load, src_addr, n))?;
            let dst = Result::from(ctx.active_mapping().map(AccessType::Store, dst_addr, n))?;
            unsafe {
                std::ptr::copy(
                    src.ptr() as *const u8,
                    dst.ptr() as *mut u8,
                    n as usize,
                );
            }
        }
        Ok(0)
    }
);

declare_builtin_function!(
    SyscallMemset,
    fn rust(
        ctx: &mut TestContextObject,
        dst_addr: u64,
        c: u64,
        n: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        ctx.consume(10u64.saturating_add(n / 8));
        if n > 0 {
            let dst = Result::from(ctx.active_mapping().map(AccessType::Store, dst_addr, n))?;
            unsafe {
                std::ptr::write_bytes(dst.ptr() as *mut u8, c as u8, n as usize);
            }
        }
        Ok(0)
    }
);

declare_builtin_function!(
    SyscallMemcmp,
    fn rust(
        ctx: &mut TestContextObject,
        s1_addr: u64,
        s2_addr: u64,
        n: u64,
        result_addr: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        ctx.consume(10u64.saturating_add(n / 8));
        let mut diff: i32 = 0;
        if n > 0 {
            let s1 = Result::from(ctx.active_mapping().map(AccessType::Load, s1_addr, n))?;
            let s2 = Result::from(ctx.active_mapping().map(AccessType::Load, s2_addr, n))?;
            let b1 = unsafe { std::slice::from_raw_parts(s1.ptr() as *const u8, n as usize) };
            let b2 = unsafe { std::slice::from_raw_parts(s2.ptr() as *const u8, n as usize) };
            for i in 0..n as usize {
                if b1[i] != b2[i] {
                    diff = (b1[i] as i32) - (b2[i] as i32);
                    break;
                }
            }
        }
        let res_ptr = Result::from(ctx.active_mapping().map(AccessType::Store, result_addr, 4))?;
        unsafe {
            *(res_ptr.ptr() as *mut i32) = diff;
        }
        Ok(0)
    }
);

declare_builtin_function!(
    SyscallAbort,
    fn rust(
        _ctx: &mut TestContextObject,
        _a1: u64,
        _a2: u64,
        _a3: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        Err("program called abort/sol_panic_".into())
    }
);

declare_builtin_function!(
    SyscallLog,
    fn rust(
        ctx: &mut TestContextObject,
        msg_addr: u64,
        len: u64,
        _a3: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        ctx.consume(100u64.max(len));
        if std::env::var("STUDY_LOG").as_deref() == Ok("1") && len > 0 && len < 512 {
            if let Ok(buf) = Result::from(ctx.active_mapping().map(AccessType::Load, msg_addr, len)) {
                let s = unsafe { std::slice::from_raw_parts(buf.ptr() as *const u8, len as usize) };
                eprintln!("[sol_log_] {}", String::from_utf8_lossy(s));
            }
        }
        Ok(0)
    }
);

fn make_loader() -> Arc<BuiltinProgram<TestContextObject>> {
    let mut config = Config::default();
    config.noop_instruction_rate = 0;
    config.sanitize_user_provided_values = true;
    config.reject_broken_elfs = false;
    config.reject_unregistered_static_syscalls = false;
    config.enabled_sbpf_versions = SBPFVersion::V0..=SBPFVersion::V3;

    let mut loader = BuiltinProgram::new_loader(config);
    let _ = loader.register_definition::<SyscallMemcpy>("sol_memcpy_");
    let _ = loader.register_definition::<SyscallMemmove>("sol_memmove_");
    let _ = loader.register_definition::<SyscallMemset>("sol_memset_");
    let _ = loader.register_definition::<SyscallMemcmp>("sol_memcmp_");
    let _ = loader.register_definition::<SyscallLog>("sol_log_");
    let _ = loader.register_definition::<SyscallStackHeight>("sol_get_stack_height");
    let _ = loader.register_definition::<SyscallAbort>("abort");
    let _ = loader.register_definition::<SyscallAbort>("sol_panic_");

    let stubs: &[&str] = &[
        "sol_log_64_",
        "sol_log_compute_units_",
        "sol_log_pubkey",
        "sol_log_data",
        "sol_sha256",
        "sol_keccak256",
        "sol_blake3",
        "sol_poseidon",
        "sol_secp256k1_recover",
        "sol_create_program_address",
        "sol_try_find_program_address",
        "sol_get_clock_sysvar",
        "sol_get_epoch_schedule_sysvar",
        "sol_get_fees_sysvar",
        "sol_get_rent_sysvar",
        "sol_get_last_restart_slot",
        "sol_get_epoch_rewards_sysvar",
        "sol_get_sysvar",
        "sol_get_epoch_stake",
        "sol_invoke_signed_c",
        "sol_invoke_signed_rust",
        "sol_set_return_data",
        "sol_get_return_data",
        "sol_get_processed_sibling_instruction",
        "sol_curve_validate_point",
        "sol_curve_group_op",
        "sol_curve_multiscalar_mul",
        "sol_alt_bn128_group_op",
        "sol_alt_bn128_compression",
        "sol_big_mod_exp",
        "sol_alloc_free_",
        "sol_remaining_compute_units",
    ];
    for s in stubs {
        let _ = loader.register_definition::<SyscallNoop0>(s);
    }

    Arc::new(loader)
}

fn find_latest_so(prefix: &str, pid: u32) -> Option<String> {
    let tag = format!("{}_{}_", prefix, pid);
    let mut best: Option<(std::time::SystemTime, String)> = None;
    if let Ok(rd) = fs::read_dir(std::env::temp_dir()) {
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            if name.starts_with(&tag) {
                let so = ent.path().join("out.so");
                if let Ok(md) = fs::metadata(&so) {
                    if let Ok(mt) = md.modified() {
                        if best.as_ref().map_or(true, |(b, _)| mt > *b) {
                            best = Some((mt, so.to_string_lossy().to_string()));
                        }
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

// ============================================================================
// Solana account input buffer builders
// ============================================================================

fn build_falcon512_input() -> Vec<u8> {
    let sig = fs::read(
        "/home/ubuntu/dev/seashell/crates/seashell-core/tests/fixtures/falcon512-blueshift/sample_sig.bin",
    )
    .expect("read sample_sig.bin");
    let msg = b"deterministic falcon-512 verify benchmark";
    let mut data = Vec::with_capacity(1 + sig.len() + msg.len());
    data.push(0u8); // SHAKE_EMBEDDED_PUBKEY
    data.extend_from_slice(&sig);
    data.extend_from_slice(msg);

    // Solana input layout (0 accounts):
    // [num_accounts: u64 = 0][data_len: u64][data...][program_id: 32 bytes]
    let mut buf = Vec::with_capacity(16 + data.len() + 32);
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
    buf.extend_from_slice(&data);
    buf.extend_from_slice(&[0x42u8; 32]);
    buf
}

fn push_serialized_account(
    buf: &mut Vec<u8>,
    is_signer: bool,
    is_writable: bool,
    key: &[u8; 32],
    owner: &[u8; 32],
    lamports: u64,
    data: &[u8],
) {
    buf.push(0xff); // non-duplicate marker
    buf.push(is_signer as u8);
    buf.push(is_writable as u8);
    buf.push(0); // executable
    buf.extend_from_slice(&0u32.to_le_bytes()); // padding / original_data_len
    buf.extend_from_slice(key);
    buf.extend_from_slice(owner);
    buf.extend_from_slice(&lamports.to_le_bytes());
    buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
    buf.extend_from_slice(data);
    // 10 KiB realloc zero-padding + align to 8 bytes
    let realloc_pad = 10 * 1024usize;
    buf.resize(buf.len() + realloc_pad, 0);
    while buf.len() % 8 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(&0u64.to_le_bytes()); // rent_epoch
}

fn build_token2022_transfer_input() -> Vec<u8> {
    // Exact 32-byte public key of TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb
    let token2022_id: [u8; 32] = [
        6, 221, 246, 225, 238, 117, 143, 222, 24, 66, 93, 188, 228, 108, 205, 218,
        182, 26, 252, 77, 131, 185, 13, 39, 254, 189, 249, 40, 216, 161, 139, 252,
    ];
    let mint = [0x11u8; 32];
    let owner = [0x22u8; 32];
    let src_key = [0x33u8; 32];
    let dst_key = [0x44u8; 32];

    // SPL Token Account layout (165 bytes):
    // [0..32] mint, [32..64] owner, [64..72] amount (u64), [72..108] delegate COption (0),
    // [108] state = 1 (Initialized), [109..121] is_native COption (0),
    // [121..129] delegated_amount (0), [129..165] close_authority COption (0)
    let make_acct = |amount: u64| -> [u8; 165] {
        let mut a = [0u8; 165];
        a[0..32].copy_from_slice(&mint);
        a[32..64].copy_from_slice(&owner);
        a[64..72].copy_from_slice(&amount.to_le_bytes());
        a[108] = 1; // AccountState::Initialized
        a
    };
    let src_data = make_acct(1_000_000_000_000u64);
    let dst_data = make_acct(500_000u64);

    let mut buf = Vec::with_capacity(40 * 1024);
    buf.extend_from_slice(&3u64.to_le_bytes()); // 3 accounts: src, dst, authority
    push_serialized_account(&mut buf, false, true, &src_key, &token2022_id, 2_039_280, &src_data);
    push_serialized_account(&mut buf, false, true, &dst_key, &token2022_id, 2_039_280, &dst_data);
    push_serialized_account(&mut buf, true, false, &owner, &[0u8; 32], 10_000_000, &[]);

    // Instruction data: Transfer = tag 3u8 + amount u64 LE
    let mut ix = Vec::with_capacity(9);
    ix.push(3u8);
    ix.extend_from_slice(&100u64.to_le_bytes());
    buf.extend_from_slice(&(ix.len() as u64).to_le_bytes());
    buf.extend_from_slice(&ix);
    buf.extend_from_slice(&token2022_id);
    buf
}

// ============================================================================
// Benchmark runner with 5 un-multiplexed Zen 5 PMU passes
// ============================================================================

#[derive(Default, Clone, Debug)]
struct PmuStats {
    tier_name: String,
    iters: usize,
    cu_per_call: u64,
    ns_per_call: f64,
    ns_per_1k_cu: f64,
    text_bytes: usize,
    hot_fns: usize,
    total_fns: usize,
    // Pass 1
    cycles: f64,
    instructions: f64,
    stalled_frontend: f64,
    branches: f64,
    branch_misses: f64,
    // Pass 2
    op_cache_ops: f64,
    decoder_ops: f64,
    ret_ops: f64,
    ret_instr: f64,
    // Pass 3
    ic_fetch: f64,
    ic_fill_l2: f64,
    ic_fill_sys: f64,
    bp_l1_itlb_miss_l2_hit: f64,
    // Pass 4
    ls_ld_dispatch: f64,
    ls_st_dispatch: f64,
    ls_ldst_dispatch: f64,
    // Pass 5
    l1d_loads: f64,
    l1d_misses: f64,
    dtlb_misses: f64,
    itlb_misses: f64,
}

fn measure_pass<F: FnMut()>(
    specs: &[(&'static str, u32, u64)],
    iters: usize,
    mut run_once: F,
) -> (f64, Vec<f64>) {
    let counters: Vec<PerfCounter> = specs
        .iter()
        .map(|&(name, ty, cfg)| PerfCounter::open(name, ty, cfg).expect("open perf counter"))
        .collect();

    for c in &counters {
        c.reset_and_enable();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        run_once();
    }
    let elapsed_ns = t0.elapsed().as_nanos() as f64;
    for c in &counters {
        c.disable();
    }

    let vals: Vec<f64> = counters
        .iter()
        .map(|c| {
            let (val, en, run) = c.read();
            if en > 0 && run < en {
                eprintln!(
                    "WARN: counter {} multiplexed: running={} enabled={} (ratio={:.3})",
                    c.name,
                    run,
                    en,
                    run as f64 / en as f64
                );
            }
            (val as f64) / (iters as f64)
        })
        .collect();
    (elapsed_ns / (iters as f64), vals)
}

fn bench_workload(
    name: &str,
    elf_bytes: &[u8],
    input_template: &[u8],
    mutated_offsets: &[(usize, u64)],
    iters: usize,
    warmup: usize,
    save_dir: &Path,
) -> Vec<PmuStats> {
    println!("\n================================================================");
    println!("WORKLOAD: {} (iters={}, warmup={})", name, iters, warmup);
    println!("================================================================");

    let loader = make_loader();
    let pid = std::process::id();
    let mut results = Vec::new();
    let mut expected_cu: Option<u64> = None;

    // 4 tiers: Legacy JIT, Parrot T0, Condor T1, Peregrine T2
    let tiers = ["legacy_jit", "parrot_t0", "condor_t1", "peregrine_t2"];

    for &tier in &tiers {
        let mut executable =
            Executable::<TestContextObject>::load(elf_bytes, loader.clone()).expect("load ELF");

        // Configure Aviary mode cleanly for each tier
        match tier {
            "legacy_jit" => {
                condor::set_enabled(false);
                peregrine::set_enabled(false);
                executable.jit_compile().expect("legacy jit_compile");
            }
            "parrot_t0" => {
                condor::set_enabled(false);
                peregrine::set_enabled(false);
                executable.parrot_compile().expect("parrot_compile");
            }
            "condor_t1" => {
                condor::set_enabled(true);
                condor::set_promotion_thresholds(1, 1);
                peregrine::set_enabled(false);
                executable.parrot_compile().expect("parrot_compile");
            }
            "peregrine_t2" => {
                condor::set_enabled(true);
                condor::set_promotion_thresholds(1, 1);
                peregrine::set_enabled(true);
                peregrine::set_thresholds(1, 1, 8, 2);
                peregrine::set_promote_cu(1);
                peregrine::set_promote_calls(2);
                peregrine::set_sample_calls(2);
                executable.parrot_compile().expect("parrot_compile");
            }
            _ => unreachable!(),
        }

        let mut stack = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(
            executable.get_config().stack_size(),
        );
        let mut heap = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(32 * 1024);
        let mut input_buf = input_template.to_vec();
        let stack_len = stack.len();
        let mut call_frames = vec![CallFrame::default(); executable.get_config().max_call_depth];

        let mut ctx = TestContextObject::new(10_000_000);
        ctx.memory_mapping = create_memory_mapping(
            &executable,
            &mut stack,
            &mut heap,
            vec![MemoryRegion::new(
                &raw mut *input_buf.as_mut_slice(),
                ebpf::MM_INPUT_START,
            )],
        )
        .expect("create_memory_mapping");

        let mut run_one = || -> (u64, u8) {
            for &(off, val) in mutated_offsets {
                input_buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
            }
            heap.as_slice_mut()[..16].fill(0);
            ctx.remaining = 10_000_000;
            let mut vm = EbpfVm::new(
                executable.get_loader().clone(),
                executable.get_sbpf_version(),
                &mut ctx,
                stack_len,
            );
            vm.registers[1] = ebpf::MM_INPUT_START;
            let mut mode = ExecutionMode::Jit;
            let (cu, res) = vm.execute_program(&executable, &mut mode, &mut call_frames);
            assert!(
                matches!(res, ProgramResult::Ok(0)),
                "{} {} failed: {:?} (cu={})",
                name,
                tier,
                res,
                cu
            );
            let info = aviary::take_last_exec_info();
            (cu, info.actual_tier)
        };

        // Warmup + trigger tier promotion synchronously
        let mut last_tier = 0u8;
        let mut measured_cu = 0u64;
        for _ in 0..warmup {
            let (cu, t) = run_one();
            measured_cu = cu;
            last_tier = t;
        }
        if let Some(exp) = expected_cu {
            assert_eq!(
                measured_cu, exp,
                "CU mismatch on {} {}: got {}, expected {}",
                name, tier, measured_cu, exp
            );
        } else {
            expected_cu = Some(measured_cu);
        }

        // Verify expected Aviary tier executed BEFORE saving .so and BEFORE Pass 1!
        match tier {
            "legacy_jit" => assert_eq!(last_tier, aviary::TIER_T0_LEGACY, "{} did not run Legacy JIT!", name),
            "parrot_t0" => assert_eq!(last_tier, aviary::TIER_T0_PARROT, "{} did not run Parrot T0!", name),
            "condor_t1" => assert_eq!(last_tier, aviary::TIER_T1_CONDOR, "{} did not promote to T1!", name),
            "peregrine_t2" => {
                let mut tries = 0;
                while last_tier != aviary::TIER_T2_PEREGRINE && tries < 200 {
                    let (_, t) = run_one();
                    last_tier = t;
                    tries += 1;
                }
                assert_eq!(
                    last_tier,
                    aviary::TIER_T2_PEREGRINE,
                    "{} did not promote to Peregrine T2 after {} extra calls (last_tier={})",
                    name,
                    tries,
                    last_tier
                );
                // Warm the newly compiled T2 .so in I-cache / branch predictor!
                for _ in 0..20 {
                    let (_, t) = run_one();
                    assert_eq!(t, aviary::TIER_T2_PEREGRINE);
                }
            }
            _ => {}
        }

        // Extract code size + save binary artifacts for llvm-objdump!
        let mut text_bytes = 0usize;
        let mut hot_fns = 0usize;
        let mut total_fns = 0usize;
        match tier {
            "legacy_jit" | "parrot_t0" => {
                let jp = executable.get_compiled_program().expect("compiled");
                text_bytes = jp.machine_code_length();
                let bin_path = save_dir.join(format!("{}_{}.bin", name, tier));
                let _ = fs::write(&bin_path, jp.text_section());
                let pc_path = save_dir.join(format!("{}_{}.pcs.txt", name, tier));
                if let Ok(mut f) = fs::File::create(&pc_path) {
                    for (i, off) in jp.pc_section().iter().enumerate() {
                        let _ = writeln!(f, "{} {:#x}", i, off);
                    }
                }
            }
            "condor_t1" => {
                if let Some(c) = executable.condor.get_compiled() {
                    text_bytes = c.text_bytes;
                    total_fns = c.stats.num_functions;
                    hot_fns = c.stats.num_functions;
                }
                if let Some(so) = find_latest_so("condor", pid) {
                    let _ = fs::copy(&so, save_dir.join(format!("{}_condor_t1.so", name)));
                }
            }
            "peregrine_t2" => {
                if let Some(c) = executable.condor.get_compiled() {
                    total_fns = c.stats.num_functions;
                }
                // Inspect Peregrine telemetry or .so size
                if let Some(so) = find_latest_so("peregrine", pid) {
                    let dst = save_dir.join(format!("{}_peregrine_t2.so", name));
                    let _ = fs::copy(&so, &dst);
                }
                let ptele = peregrine::telemetry_snapshot();
                if let Some(last) = ptele.last() {
                    text_bytes = last.text_bytes;
                    hot_fns = last.hot_fns;
                    total_fns = last.total_fns;
                }
            }
            _ => {}
        }

        // Run 5 un-multiplexed hardware PMU passes!
        let (ns1, p1) = measure_pass(
            &[
                ("cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
                ("instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS),
                ("stalled_fe", PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_FRONTEND),
                ("branches", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_INSTRUCTIONS),
                ("branch_misses", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES),
            ],
            iters,
            || {
                let _ = run_one();
            },
        );
        let (ns2, p2) = measure_pass(
            &[
                ("op_cache_ops", PERF_TYPE_RAW, 0x02aa),
                ("decoder_ops", PERF_TYPE_RAW, 0x01aa),
                ("ret_ops", PERF_TYPE_RAW, 0x00c1),
                ("ret_instr", PERF_TYPE_RAW, 0x00c0),
            ],
            iters,
            || {
                let _ = run_one();
            },
        );
        let (ns3, p3) = measure_pass(
            &[
                ("ic_fetch", PERF_TYPE_RAW, 0x0080),
                ("ic_fill_l2", PERF_TYPE_RAW, 0x0081),
                ("ic_fill_sys", PERF_TYPE_RAW, 0x0082),
                ("bp_l1_itlb_miss_l2_hit", PERF_TYPE_RAW, 0x0084),
            ],
            iters,
            || {
                let _ = run_one();
            },
        );
        let (ns4, p4) = measure_pass(
            &[
                ("ls_ld_dispatch", PERF_TYPE_RAW, 0x0129),
                ("ls_st_dispatch", PERF_TYPE_RAW, 0x0229),
                ("ls_ldst_dispatch", PERF_TYPE_RAW, 0x0429),
            ],
            iters,
            || {
                let _ = run_one();
            },
        );
        let (ns5, p5) = measure_pass(
            &[
                (
                    "l1d_loads",
                    PERF_TYPE_HW_CACHE,
                    hw_cache_cfg(
                        PERF_COUNT_HW_CACHE_L1D,
                        PERF_COUNT_HW_CACHE_OP_READ,
                        PERF_COUNT_HW_CACHE_RESULT_ACCESS,
                    ),
                ),
                (
                    "l1d_misses",
                    PERF_TYPE_HW_CACHE,
                    hw_cache_cfg(
                        PERF_COUNT_HW_CACHE_L1D,
                        PERF_COUNT_HW_CACHE_OP_READ,
                        PERF_COUNT_HW_CACHE_RESULT_MISS,
                    ),
                ),
                (
                    "dtlb_misses",
                    PERF_TYPE_HW_CACHE,
                    hw_cache_cfg(
                        PERF_COUNT_HW_CACHE_DTLB,
                        PERF_COUNT_HW_CACHE_OP_READ,
                        PERF_COUNT_HW_CACHE_RESULT_MISS,
                    ),
                ),
                (
                    "itlb_misses",
                    PERF_TYPE_HW_CACHE,
                    hw_cache_cfg(
                        PERF_COUNT_HW_CACHE_ITLB,
                        PERF_COUNT_HW_CACHE_OP_READ,
                        PERF_COUNT_HW_CACHE_RESULT_MISS,
                    ),
                ),
            ],
            iters,
            || {
                let _ = run_one();
            },
        );

        let mut ns_samples = [ns1, ns2, ns3, ns4, ns5];
        ns_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_ns = ns_samples[2];

        let st = PmuStats {
            tier_name: tier.to_string(),
            iters,
            cu_per_call: measured_cu,
            ns_per_call: median_ns,
            ns_per_1k_cu: median_ns * 1000.0 / (measured_cu as f64),
            text_bytes,
            hot_fns,
            total_fns,
            cycles: p1[0],
            instructions: p1[1],
            stalled_frontend: p1[2],
            branches: p1[3],
            branch_misses: p1[4],
            op_cache_ops: p2[0],
            decoder_ops: p2[1],
            ret_ops: p2[2],
            ret_instr: p2[3],
            ic_fetch: p3[0],
            ic_fill_l2: p3[1],
            ic_fill_sys: p3[2],
            bp_l1_itlb_miss_l2_hit: p3[3],
            ls_ld_dispatch: p4[0],
            ls_st_dispatch: p4[1],
            ls_ldst_dispatch: p4[2],
            l1d_loads: p5[0],
            l1d_misses: p5[1],
            dtlb_misses: p5[2],
            itlb_misses: p5[3],
        };

        let ipc = st.instructions / st.cycles.max(1.0);
        let oc_pct = 100.0 * st.op_cache_ops / (st.op_cache_ops + st.decoder_ops).max(1.0);
        let fe_pct = 100.0 * st.stalled_frontend / st.cycles.max(1.0);
        let br_miss_pct = 100.0 * st.branch_misses / st.branches.max(1.0);
        let l1d_miss_pct = 100.0 * st.l1d_misses / st.l1d_loads.max(1.0);
        println!(
            "  {:13} | {:7.1} us ({:5.1} ns/1kCU) | IPC {:4.2} | OpCache {:5.1}% | FE-Stall {:4.1}% | BrMiss {:4.2}% | Ld {:9.0} St {:8.0} | L1D-Miss {:4.2}% | .text {:7} B",
            st.tier_name,
            st.ns_per_call / 1000.0,
            st.ns_per_1k_cu,
            ipc,
            oc_pct,
            fe_pct,
            br_miss_pct,
            st.ls_ld_dispatch,
            st.ls_st_dispatch,
            l1d_miss_pct,
            st.text_bytes,
        );
        results.push(st);
    }

    results
}

fn main() {
    // Pin to isolated physical Core 12 on AMD EPYC 9275F (Zen 5)
    condor::pin_current_thread_to_core(12);
    std::env::set_var("AVIARY_ASYNC", "0");
    aviary::ensure_init();
    condor::set_compile_timeout_ms(180_000);
    condor::set_telemetry_enabled(true);

    let save_dir = Path::new("/tmp/aviary_study_artifacts");
    fs::create_dir_all(save_dir).expect("create artifacts dir");

    let loader = make_loader();
    let pid = std::process::id();

    // ========================================================================
    // PART 1: Static Code Density & Memory Access Audit on 8 Real Solana ELFs
    // ========================================================================
    let mut static_json = Vec::new();
    if std::env::var("SKIP_STATIC").as_deref() != Ok("1") {
    println!("================================================================");
    println!("PART 1: STATIC CODE DENSITY & MEMORY ARCHITECTURE (8 REAL ELFS)");
    println!("================================================================");
    let elf_list: &[(&str, &str)] = &[
        ("ATokenGP", "/tmp/study_elfs/ATokenGP.so"),
        ("pfeeUxB6", "/tmp/study_elfs/pfeeUxB6.so"),
        ("TokenzQd", "/tmp/study_elfs/TokenzQd.so"),
        ("pAMMBay6", "/tmp/study_elfs/pAMMBay6.so"),
        ("LBUZKhRx", "/tmp/study_elfs/LBUZKhRx.so"),
        ("whirLbMi", "/tmp/study_elfs/whirLbMi.so"),
        ("Cvf5Gb7", "/tmp/study_elfs/Cvf5Gb7.so"),
        (
            "falcon512",
            "/home/ubuntu/dev/seashell/crates/seashell-core/tests/fixtures/falcon512-blueshift/falcon512_program.so",
        ),
    ];

    let mut static_json_dummy = 0usize;
    let _ = static_json_dummy;
    println!(
        "{:<10} | {:>7} | {:>5} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6} | {:>7} | {:>7}",
        "Program", "sBPF", "Fns", "Legacy", "Parrot", "Condor", "P/C", "NoEsc%", "DirStk%", "GenMem"
    );
    for &(label, path) in elf_list {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
        let mut ex = Executable::<TestContextObject>::load(&bytes, loader.clone())
            .unwrap_or_else(|e| panic!("load {}: {:?}", label, e));

        ex.jit_compile().expect("legacy jit");
        let legacy_bytes = ex.get_compiled_program().unwrap().machine_code_length();
        if label == "ATokenGP" || label == "pfeeUxB6" || label == "TokenzQd" {
            let jp = ex.get_compiled_program().unwrap();
            let _ = fs::write(save_dir.join(format!("{}_legacy_jit.bin", label)), jp.text_section());
            let mut f = fs::File::create(save_dir.join(format!("{}_legacy_jit.pcs.txt", label))).unwrap();
            for (i, off) in jp.pc_section().iter().enumerate() {
                let _ = writeln!(f, "{} {:#x}", i, off);
            }
        }

        ex.parrot_compile().expect("parrot jit");
        let parrot_bytes = ex.get_compiled_program().unwrap().machine_code_length();
        if label == "ATokenGP" || label == "pfeeUxB6" || label == "TokenzQd" {
            let jp = ex.get_compiled_program().unwrap();
            let _ = fs::write(save_dir.join(format!("{}_parrot_t0.bin", label)), jp.text_section());
            let mut f = fs::File::create(save_dir.join(format!("{}_parrot_t0.pcs.txt", label))).unwrap();
            for (i, off) in jp.pc_section().iter().enumerate() {
                let _ = writeln!(f, "{} {:#x}", i, off);
            }
        }

        let compiled = condor::compile_executable(&ex, "O2")
            .unwrap_or_else(|e| panic!("condor compile {}: {}", label, e));
        let st = &compiled.stats;
        let condor_bytes = compiled.text_bytes;
        if label == "ATokenGP" || label == "pfeeUxB6" || label == "TokenzQd" {
            if let Some(so) = find_latest_so("condor", pid) {
                let _ = fs::copy(&so, save_dir.join(format!("{}_condor_t1.so", label)));
            }
        }

        let total_mem = st.direct_stack_ops + st.general_mem_ops;
        let noesc_pct = if st.num_functions > 0 {
            100.0 * (st.non_escaping_stack_funcs as f64) / (st.num_functions as f64)
        } else {
            0.0
        };
        let dirstk_pct = if total_mem > 0 {
            100.0 * (st.direct_stack_ops as f64) / (total_mem as f64)
        } else {
            0.0
        };
        println!(
            "{:<10} | {:>7} | {:>5} | {:>7}K | {:>7}K | {:>7}K | {:>5.2}x | {:>5.1}% | {:>6.1}% | {:>7}",
            label,
            st.sbpf_insns,
            st.num_functions,
            legacy_bytes / 1024,
            parrot_bytes / 1024,
            condor_bytes / 1024,
            (parrot_bytes as f64) / (condor_bytes.max(1) as f64),
            noesc_pct,
            dirstk_pct,
            st.general_mem_ops,
        );

        static_json.push(format!(
            concat!(
                "{{\"program\":\"{}\",\"sbpf_insns\":{},\"num_functions\":{},",
                "\"non_escaping_stack_funcs\":{},\"escaping_stack_funcs\":{},",
                "\"direct_stack_ops\":{},\"general_mem_ops\":{},",
                "\"internal_calls\":{},\"syscalls\":{},\"indirect_calls\":{},",
                "\"legacy_text_bytes\":{},\"parrot_text_bytes\":{},\"condor_text_bytes\":{},",
                "\"lift_ms\":{:.2},\"opt_ms\":{:.2},\"llc_ms\":{:.2},\"link_ms\":{:.2}}}"
            ),
            label,
            st.sbpf_insns,
            st.num_functions,
            st.non_escaping_stack_funcs,
            st.escaping_stack_funcs,
            st.direct_stack_ops,
            st.general_mem_ops,
            st.internal_calls,
            st.syscalls,
            st.indirect_calls,
            legacy_bytes,
            parrot_bytes,
            condor_bytes,
            compiled.lift_ms,
            compiled.opt_ms,
            compiled.llc_ms,
            compiled.link_ms,
        ));
    }
    }

    // ========================================================================
    // PART 2: Live AMD EPYC 9275F (Zen 5) Hardware PMU Benchmarks
    // ========================================================================
    let falcon_elf = fs::read(
        "/home/ubuntu/dev/seashell/crates/seashell-core/tests/fixtures/falcon512-blueshift/falcon512_program.so",
    )
    .expect("read falcon512_program.so");
    // Dump raw Condor LLVM IR for Falcon-512 auto-vectorization analysis
    {
        let ex_f = Executable::<TestContextObject>::load(&falcon_elf, loader.clone()).unwrap();
        let lifted = condor::lift_executable(&ex_f);
        let _ = fs::write(save_dir.join("falcon512_raw.ll"), &lifted.llvm_ir);
    }
    let falcon_in = build_falcon512_input();
    let falcon_res = bench_workload("falcon512", &falcon_elf, &falcon_in, &[], 1000, 15, save_dir);

    let tok22_elf = fs::read("/tmp/study_elfs/TokenzQd.so").expect("read TokenzQd.so");
    let tok22_in = build_token2022_transfer_input();
    // Exact offsets of src.amount (acct 0 data+64) and dst.amount (acct 1 data+64):
    // acct 0 header = 8 (num_accts) + 88 (acct hdr) = 96 -> amount at 96+64 = 160
    // acct 0 total = 88 + 165 + 10240 + 3 (pad to 8) + 8 (rent_epoch) = 10504 -> acct 1 starts at 8+10504=10512 -> data at 10600 -> amount at 10664
    let tok22_res = bench_workload(
        "token2022_transfer",
        &tok22_elf,
        &tok22_in,
        &[(160, 1_000_000_000_000u64), (10664, 500_000u64)],
        50000,
        50,
        save_dir,
    );

    // Dump structured JSON for plotting & interactive canvas
    let fmt_pmu = |wname: &str, list: &[PmuStats]| -> String {
        let items: Vec<String> = list
            .iter()
            .map(|s| {
                format!(
                    concat!(
                        "{{\"tier\":\"{}\",\"iters\":{},\"cu_per_call\":{},\"ns_per_call\":{:.3},\"ns_per_1k_cu\":{:.3},",
                        "\"text_bytes\":{},\"hot_fns\":{},\"total_fns\":{},",
                        "\"cycles\":{:.2},\"instructions\":{:.2},\"stalled_frontend\":{:.2},",
                        "\"branches\":{:.2},\"branch_misses\":{:.2},",
                        "\"op_cache_ops\":{:.2},\"decoder_ops\":{:.2},\"ret_ops\":{:.2},\"ret_instr\":{:.2},",
                        "\"ic_fetch\":{:.2},\"ic_fill_l2\":{:.2},\"ic_fill_sys\":{:.2},\"bp_l1_itlb_miss_l2_hit\":{:.2},",
                        "\"ls_ld_dispatch\":{:.2},\"ls_st_dispatch\":{:.2},\"ls_ldst_dispatch\":{:.2},",
                        "\"l1d_loads\":{:.2},\"l1d_misses\":{:.2},\"dtlb_misses\":{:.2},\"itlb_misses\":{:.2}}}"
                    ),
                    s.tier_name,
                    s.iters,
                    s.cu_per_call,
                    s.ns_per_call,
                    s.ns_per_1k_cu,
                    s.text_bytes,
                    s.hot_fns,
                    s.total_fns,
                    s.cycles,
                    s.instructions,
                    s.stalled_frontend,
                    s.branches,
                    s.branch_misses,
                    s.op_cache_ops,
                    s.decoder_ops,
                    s.ret_ops,
                    s.ret_instr,
                    s.ic_fetch,
                    s.ic_fill_l2,
                    s.ic_fill_sys,
                    s.bp_l1_itlb_miss_l2_hit,
                    s.ls_ld_dispatch,
                    s.ls_st_dispatch,
                    s.ls_ldst_dispatch,
                    s.l1d_loads,
                    s.l1d_misses,
                    s.dtlb_misses,
                    s.itlb_misses,
                )
            })
            .collect();
        format!("\"{}\":[{}]", wname, items.join(","))
    };

    let full_json = format!(
        "{{\n\"static_audit\":[{}],\n\"pmu_benchmarks\":{{{},{}}}\n}}\n",
        static_json.join(","),
        fmt_pmu("falcon512", &falcon_res),
        fmt_pmu("token2022_transfer", &tok22_res),
    );
    fs::write(save_dir.join("study_results.json"), full_json).expect("write study_results.json");
    println!("\nSaved full study JSON + disassembly artifacts to /tmp/aviary_study_artifacts/");
}
