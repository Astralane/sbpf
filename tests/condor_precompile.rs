#![cfg(all(feature = "jit", target_arch = "x86_64", target_os = "linux"))]

use solana_sbpf::{
    assembler::assemble,
    aviary::{self, condor::CondorSlot, AviaryConfig},
    program::BuiltinProgram,
    test_utils::TestContextObject,
    verifier::RequisiteVerifier,
    vm::Config,
};
use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

#[test]
#[ignore = "requires opt, llc and clang on PATH"]
fn precompile_once_before_first_invocation() {
    let settings = AviaryConfig::default();
    assert!(settings.condor_enabled && settings.async_compile && !settings.peregrine_enabled);
    aviary::initialize(settings).unwrap();
    assert!(aviary::initialize(AviaryConfig::default()).is_err());
    let loader = Arc::new(BuiltinProgram::<TestContextObject>::new_loader(
        Config::default(),
    ));
    let program = assemble("mov64 r0, 42\nexit", loader).unwrap();
    program.verify::<RequisiteVerifier>().unwrap();
    program.jit_compile().unwrap();
    assert!(program.condor.get_compiled_ref().is_none());
    CondorSlot::precompile_condor(&program);
    CondorSlot::precompile_condor(&program);
    let start = Instant::now();
    while program.condor.get_compiled_ref().is_none() {
        assert_eq!(aviary::pool_stats().t1_failed, 0);
        assert!(start.elapsed() < Duration::from_secs(15));
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(aviary::pool_stats().t1_ready, 1);
}
