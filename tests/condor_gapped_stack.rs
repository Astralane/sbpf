#![cfg(all(feature = "jit", target_arch = "x86_64", target_os = "linux"))]

use solana_sbpf::{
    assembler::assemble,
    aviary::{self, condor::CondorSlot},
    ebpf,
    memory_region::{MemoryMapping, MemoryRegion},
    program::{BuiltinProgram, SBPFVersion},
    test_utils::TestContextObject,
    verifier::RequisiteVerifier,
    vm::{CallFrame, Config, EbpfVm, ExecutionMode},
};
use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

#[test]
#[ignore = "requires opt, llc and clang on PATH"]
fn nested_v0_frames_match_interpreter_before_and_after_promotion() {
    let config = Config {
        enable_stack_frame_gaps: true,
        enabled_sbpf_versions: SBPFVersion::V0..=SBPFVersion::V0,
        ..Config::default()
    };
    let loader = Arc::new(BuiltinProgram::<TestContextObject>::new_loader(config));
    let program = assemble(
        "mov64 r1, r10
         stdw [r1-8], 42
         call function_nested
         exit
         function_nested:
         stdw [r10-8], 7
         ldxdw r0, [r1-8]
         add64 r0, r10
         exit",
        loader,
    )
    .unwrap();
    program.verify::<RequisiteVerifier>().unwrap();
    program.jit_compile().unwrap();
    let run = |mut mode| {
        let cfg = program.get_config();
        let mut stack = vec![0u8; cfg.stack_size()];
        let mut ctx = TestContextObject::new(100);
        let regions = vec![
            program.get_ro_region(),
            MemoryRegion::new_gapped(
                &raw mut stack[..],
                ebpf::MM_STACK_START,
                cfg.stack_frame_size as u64,
            ),
            MemoryRegion::new_empty(ebpf::MM_HEAP_START),
            MemoryRegion::new_empty(ebpf::MM_INPUT_START),
        ];
        // SAFETY: program and stack outlive the mapping and the VM.
        ctx.memory_mapping =
            unsafe { MemoryMapping::from_regions(regions, cfg, SBPFVersion::V0) }.unwrap();
        let mut vm = EbpfVm::new(
            program.get_loader().clone(),
            SBPFVersion::V0,
            &mut ctx,
            cfg.stack_size(),
        );
        let (cu, result) = vm.execute_program(
            &program,
            &mut mode,
            &mut vec![CallFrame::default(); cfg.max_call_depth],
        );
        assert_eq!(
            result.unwrap(),
            ebpf::MM_STACK_START + 3 * cfg.stack_frame_size as u64 + 42
        );
        cu
    };
    let reference = run(ExecutionMode::Interpreted);
    assert_eq!(run(ExecutionMode::PreferJit), reference);
    assert_eq!(
        aviary::take_last_exec_info().actual_tier,
        aviary::TIER_T0_LEGACY
    );
    CondorSlot::precompile_condor(&program);
    let start = Instant::now();
    while !program.condor.is_ready() {
        assert_eq!(aviary::pool_stats().t1_failed, 0);
        assert!(start.elapsed() < Duration::from_secs(15));
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(run(ExecutionMode::PreferJit), reference);
    assert_eq!(
        aviary::take_last_exec_info().actual_tier,
        aviary::TIER_T1_CONDOR
    );
}
