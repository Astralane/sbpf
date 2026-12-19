//! Focused benchmark comparing Parrot-Opt T0 vs Condor T1 vs Peregrine T2
//! across compute, single-region, and realistic 30-account Agave 5.0 direct-mapped mainnet layouts.

use solana_sbpf::{
    aligned_memory::AlignedMemory,
    aviary::{self, condor, peregrine},
    declare_builtin_function, ebpf,
    elf::Executable,
    error::ProgramResult,
    memory_region::{AccessType, MemoryMapping, MemoryRegion},
    program::{BuiltinProgram, SBPFVersion},
    test_utils::TestContextObject,
    vm::{CallFrame, Config, ContextObject, EbpfVm, ExecutionMode},
};
use std::{fs, sync::Arc, time::Instant};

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
                std::ptr::copy(src.ptr() as *const u8, dst.ptr() as *mut u8, n as usize);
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
            for i in 0..(n as usize) {
                if b1[i] != b2[i] {
                    diff = (b1[i] as i32) - (b2[i] as i32);
                    break;
                }
            }
        }
        let res_buf = Result::from(ctx.active_mapping().map(AccessType::Store, result_addr, 4))?;
        unsafe {
            std::ptr::write_unaligned(res_buf.ptr() as *mut i32, diff);
        }
        Ok(0)
    }
);

declare_builtin_function!(
    SyscallLog,
    fn rust(
        ctx: &mut TestContextObject,
        _msg_addr: u64,
        len: u64,
        _a3: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        ctx.consume(100u64.max(len));
        Ok(0)
    }
);

fn build_solana_loader() -> Arc<BuiltinProgram<TestContextObject>> {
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
    for name in [
        "sol_log_64_",
        "sol_log_compute_units_",
        "sol_log_pubkey",
        "sol_log_data",
        "sol_panic_",
        "abort",
        "sol_sha256",
        "sol_keccak256",
        "sol_blake3",
        "sol_poseidon",
        "sol_secp256k1_recover",
        "sol_create_program_address",
        "sol_try_find_program_address",
        "sol_get_clock_sysvar",
        "sol_get_rent_sysvar",
        "sol_get_epoch_schedule_sysvar",
        "sol_get_fees_sysvar",
        "sol_get_last_restart_slot",
        "sol_get_epoch_rewards_sysvar",
        "sol_get_sysvar",
        "sol_get_epoch_stake",
        "sol_invoke_signed_c",
        "sol_invoke_signed_rust",
        "sol_set_return_data",
        "sol_get_return_data",
        "sol_get_processed_sibling_instruction",
        "sol_alloc_free_",
        "sol_curve_validate_point",
        "sol_curve_group_op",
        "sol_curve_multiscalar_mul",
        "sol_alt_bn128_group_op",
        "sol_alt_bn128_compression",
        "sol_big_mod_exp",
        "sol_remaining_compute_units",
    ] {
        let _ = loader.register_definition::<SyscallNoop0>(name);
    }
    Arc::new(loader)
}

fn build_falcon512_input() -> Vec<u8> {
    let sig = fs::read(
        "/home/ubuntu/dev/seashell/crates/seashell-core/tests/fixtures/falcon512-blueshift/sample_sig.bin",
    )
    .expect("read sample_sig.bin");
    let msg = b"deterministic falcon-512 verify benchmark";
    let mut data = Vec::with_capacity(1 + sig.len() + msg.len());
    data.push(0u8);
    data.extend_from_slice(&sig);
    data.extend_from_slice(msg);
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
    buf.push(0xff);
    buf.push(is_signer as u8);
    buf.push(is_writable as u8);
    buf.push(0);
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(owner);
    buf.extend_from_slice(&lamports.to_le_bytes());
    buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
    buf.extend_from_slice(data);
    buf.resize(buf.len() + 10 * 1024, 0);
    while buf.len() % 8 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(&0u64.to_le_bytes());
}

fn build_token2022_transfer_input() -> (Vec<u8>, Vec<(usize, usize)>, usize) {
    let token2022_id: [u8; 32] = [
        6, 221, 246, 225, 238, 117, 143, 222, 24, 66, 93, 188, 228, 108, 205, 218,
        182, 26, 252, 77, 131, 185, 13, 39, 254, 189, 249, 40, 216, 161, 139, 252,
    ];
    let mint = [0x11u8; 32];
    let owner = [0x22u8; 32];
    let src_key = [0x33u8; 32];
    let dst_key = [0x44u8; 32];
    let make_acct = |amount: u64| -> [u8; 165] {
        let mut a = [0u8; 165];
        a[0..32].copy_from_slice(&mint);
        a[32..64].copy_from_slice(&owner);
        a[64..72].copy_from_slice(&amount.to_le_bytes());
        a[108] = 1;
        a
    };
    let src_data = make_acct(1_000_000_000_000u64);
    let dst_data = make_acct(500_000u64);

    let mut spans = Vec::new();
    let mut buf = Vec::with_capacity(40 * 1024);
    buf.extend_from_slice(&3u64.to_le_bytes());

    let a0_start = 0usize;
    push_serialized_account(&mut buf, false, true, &src_key, &token2022_id, 2_039_280, &src_data);
    let a0_data_off = 8 + 88;
    let a0_end = buf.len();
    spans.push((a0_start, a0_data_off - a0_start));
    spans.push((a0_data_off, a0_end - a0_data_off));

    let a1_start = buf.len();
    push_serialized_account(&mut buf, false, true, &dst_key, &token2022_id, 2_039_280, &dst_data);
    let a1_data_off = a1_start + 88;
    let a1_end = buf.len();
    spans.push((a1_start, a1_data_off - a1_start));
    spans.push((a1_data_off, a1_end - a1_data_off));

    let a2_start = buf.len();
    push_serialized_account(&mut buf, true, false, &owner, &[0u8; 32], 10_000_000, &[]);
    let a2_data_off = a2_start + 88;
    let a2_end = buf.len();
    spans.push((a2_start, a2_data_off - a2_start));
    spans.push((a2_data_off, a2_end - a2_data_off));

    let ix_region_start = buf.len();
    let ix_data_off = ix_region_start + 8;
    let mut ix = Vec::with_capacity(9);
    ix.push(3u8);
    ix.extend_from_slice(&100u64.to_le_bytes());
    buf.extend_from_slice(&(ix.len() as u64).to_le_bytes());
    buf.extend_from_slice(&ix);
    buf.extend_from_slice(&token2022_id);
    spans.push((ix_region_start, buf.len() - ix_region_start));

    (buf, spans, ix_data_off)
}

#[derive(Clone, Copy)]
enum InputMode {
    SingleRegion,
    DirectMapped30Accts { cold_reinit: bool },
}

fn bench_one(
    name: &str,
    elf_bytes: &[u8],
    input_template: &[u8],
    spans: &[(usize, usize)],
    ix_data_off: usize,
    mutated_offsets: &[(usize, u64)],
    input_mode: InputMode,
    iters: usize,
    warmup: usize,
) {
    let filter_wl = std::env::args().nth(1);
    let filter_tier = std::env::args().nth(2);
    let iter_override: Option<usize> = std::env::args().nth(3).and_then(|s| s.parse().ok());
    if filter_wl.as_deref().is_some_and(|f| f != name) {
        return;
    }
    let iters = iter_override.unwrap_or(iters);

    println!("\n================================================================");
    println!("WORKLOAD: {} (iters={}, warmup={})", name, iters, warmup);
    println!("================================================================");

    let loader = build_solana_loader();
    let tiers = ["parrot_t0", "condor_t1", "peregrine_t2"];
    let mut baseline_ns = 0.0f64;
    let mut expected_cu: Option<u64> = None;

    for tier in tiers {
        if filter_tier.as_deref().is_some_and(|t| t != tier) {
            continue;
        }
        let executable = Executable::<TestContextObject>::load(elf_bytes, loader.clone())
            .expect("load ELF");

        match tier {
            "parrot_t0" => {
                condor::set_enabled(false);
                peregrine::set_enabled(false);
            }
            "condor_t1" => {
                condor::set_enabled(true);
                condor::set_promotion_thresholds(1, 1);
                peregrine::set_enabled(false);
            }
            "peregrine_t2" => {
                condor::set_enabled(true);
                condor::set_promotion_thresholds(1, 1);
                peregrine::set_enabled(true);
                peregrine::set_thresholds(1, 1, 8, 2);
                peregrine::set_promote_cu(1);
                peregrine::set_promote_calls(2);
                peregrine::set_sample_calls(2);
            }
            _ => unreachable!(),
        }
        executable.parrot_compile().expect("parrot_compile");

        let config = executable.get_config();
        let sbpf_version = executable.get_sbpf_version();
        let mut stack = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(config.stack_size());
        let stack_len = stack.len();
        let mut heap = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(32 * 1024);
        let mut input_buf = input_template.to_vec();
        let mut call_frames = vec![CallFrame::default(); config.max_call_depth];

        let mut extra_metas: Vec<Vec<u8>> = (0..27).map(|_| vec![0u8; 96]).collect();
        let mut extra_datas: Vec<Vec<u8>> = (0..27).map(|_| vec![0u8; 11264]).collect();

        let mut regions = Vec::new();
        regions.extend_from_slice(&executable.get_ro_regions());
        regions.push(MemoryRegion::new(
            &raw mut stack.as_slice_mut()[..],
            ebpf::MM_STACK_START,
        ));
        regions.push(MemoryRegion::new(
            &raw mut heap.as_slice_mut()[..],
            ebpf::MM_HEAP_START,
        ));

        let mut cold_reinit = false;
        let mut pass_r2 = 0u64;
        match input_mode {
            InputMode::SingleRegion => {
                regions.push(MemoryRegion::new(
                    &raw mut input_buf[..],
                    ebpf::MM_INPUT_START,
                ));
            }
            InputMode::DirectMapped30Accts { cold_reinit: cr } => {
                cold_reinit = cr;
                let base_ptr = input_buf.as_mut_ptr();
                for &(start, len) in spans {
                    let slice = std::ptr::slice_from_raw_parts_mut(unsafe { base_ptr.add(start) }, len);
                    regions.push(MemoryRegion::new(
                        slice,
                        ebpf::MM_INPUT_START + start as u64,
                    ));
                }
                let mut vm_cursor = ebpf::MM_INPUT_START + ((input_buf.len() as u64 + 63) & !63);
                for i in 0..27 {
                    regions.push(MemoryRegion::new(&raw mut extra_metas[i][..], vm_cursor));
                    vm_cursor += extra_metas[i].len() as u64;
                    regions.push(MemoryRegion::new(&raw mut extra_datas[i][..], vm_cursor));
                    vm_cursor += extra_datas[i].len() as u64;
                }
                pass_r2 = ebpf::MM_INPUT_START + ix_data_off as u64;
            }
        }

        let mut ctx = TestContextObject::new(10_000_000);
        ctx.memory_mapping =
            unsafe { MemoryMapping::from_regions(regions, config, sbpf_version) }
                .expect("from_regions");

        let mut run_one = || -> (u64, u8) {
            for &(off, val) in mutated_offsets {
                input_buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
            }
            heap.as_slice_mut()[..16].fill(0);
            if cold_reinit {
                let _ = ctx.memory_mapping.initialize();
            }
            ctx.remaining = 10_000_000;
            let mut vm = EbpfVm::new(
                executable.get_loader().clone(),
                executable.get_sbpf_version(),
                &mut ctx,
                stack_len,
            );
            vm.registers[1] = ebpf::MM_INPUT_START;
            if pass_r2 != 0 {
                vm.registers[2] = pass_r2;
            }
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

        let mut last_tier = 0u8;
        let mut measured_cu = 0u64;
        for _ in 0..warmup {
            let (cu, t) = run_one();
            measured_cu = cu;
            last_tier = t;
        }
        if let Some(exp) = expected_cu {
            assert_eq!(measured_cu, exp);
        } else {
            expected_cu = Some(measured_cu);
        }

        match tier {
            "parrot_t0" => assert_eq!(last_tier, aviary::TIER_T0_PARROT),
            "condor_t1" => assert_eq!(last_tier, aviary::TIER_T1_CONDOR),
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
                    "{} did not promote to T2 (last_tier={})",
                    name,
                    last_tier
                );
                for _ in 0..20 {
                    let (_, t) = run_one();
                    assert_eq!(t, aviary::TIER_T2_PEREGRINE);
                }
            }
            _ => {}
        }

        condor::prof_reset();
        let mut total_exec_ns = 0u128;
        if cold_reinit {
            for _ in 0..iters {
                for &(off, val) in mutated_offsets {
                    input_buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
                }
                heap.as_slice_mut()[..16].fill(0);
                let _ = ctx.memory_mapping.initialize();
                ctx.remaining = 10_000_000;
                let mut vm = EbpfVm::new(
                    executable.get_loader().clone(),
                    executable.get_sbpf_version(),
                    &mut ctx,
                    stack_len,
                );
                vm.registers[1] = ebpf::MM_INPUT_START;
                if pass_r2 != 0 {
                    vm.registers[2] = pass_r2;
                }
                let mut mode = ExecutionMode::Jit;
                let t0 = Instant::now();
                let (_cu, res) = vm.execute_program(&executable, &mut mode, &mut call_frames);
                total_exec_ns += t0.elapsed().as_nanos();
                debug_assert!(matches!(res, ProgramResult::Ok(0)));
            }
        } else {
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = run_one();
            }
            total_exec_ns = t0.elapsed().as_nanos();
        }
        let elapsed_ns = total_exec_ns as f64;
        let ns_per_call = elapsed_ns / (iters as f64);
        let ns_per_1k_cu = ns_per_call * 1000.0 / (measured_cu as f64);
        if tier == "parrot_t0" {
            baseline_ns = ns_per_call;
        }
        let speedup = baseline_ns / ns_per_call;
        println!(
            "  {:<13} | {:>9.1} ns ({:>6.1} ns/1kCU) | {:>5.2}x vs parrot-opt | cu={}",
            tier, ns_per_call, ns_per_1k_cu, speedup, measured_cu
        );
        if std::env::var("CONDOR_PROFILE").is_ok() {
            condor::prof_print();
            condor::prof_reset();
        }
    }
}

fn main() {
    let falcon_elf = fs::read(
        "/home/ubuntu/dev/seashell/crates/seashell-core/tests/fixtures/falcon512-blueshift/falcon512_program.so",
    )
    .expect("read falcon512_program.so");
    let falcon_input = build_falcon512_input();
    bench_one(
        "falcon512",
        &falcon_elf,
        &falcon_input,
        &[],
        0,
        &[],
        InputMode::SingleRegion,
        1_000,
        15,
    );

    let token_elf = fs::read("/tmp/study_elfs/TokenzQd.so").expect("read TokenzQd.so");
    let (token_input, token_spans, ix_data_off) = build_token2022_transfer_input();
    let token_muts = [
        (8 + 88 + 64, 1_000_000_000_000u64),
        (8 + 88 + 165 + 10240 + 3 + 8 + 88 + 64, 500_000u64),
    ];

    bench_one(
        "token2022_single_region",
        &token_elf,
        &token_input,
        &token_spans,
        ix_data_off,
        &token_muts,
        InputMode::SingleRegion,
        50_000,
        50,
    );

    bench_one(
        "token2022_direct_30accts_warm",
        &token_elf,
        &token_input,
        &token_spans,
        ix_data_off,
        &token_muts,
        InputMode::DirectMapped30Accts { cold_reinit: false },
        50_000,
        50,
    );

    bench_one(
        "token2022_direct_30accts_cold_map",
        &token_elf,
        &token_input,
        &token_spans,
        ix_data_off,
        &token_muts,
        InputMode::DirectMapped30Accts { cold_reinit: true },
        20_000,
        50,
    );
}
