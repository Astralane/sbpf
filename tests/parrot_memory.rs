#![cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
//! The inline memory accesses of the parrot JIT and the parrot interpreter against the
//! interpreter, which translates every access through the memory mapping.

use solana_sbpf::{
    assembler::assemble,
    declare_builtin_function, ebpf,
    elf::Executable,
    memory_region::{MemoryMapping, MemoryRegion},
    program::{BuiltinFunctionDefinition, BuiltinProgram, SBPFVersion},
    test_utils::{TestAccessViolationHandler, TestContextObject},
    verifier::RequisiteVerifier,
    vm::{CallFrame, Config, EbpfVm, ExecutionMode},
};
use std::{cell::Cell, ptr, sync::Arc};

/// The versions where calls move the frame pointer, which get the `r10`-relative fast path. V0
/// and V3 use the unaligned memory mapping and V4 the aligned one.
const VERSIONS: [SBPFVersion; 3] = [SBPFVersion::V0, SBPFVersion::V3, SBPFVersion::V4];

const STACK: u64 = ebpf::MM_STACK_START;
const HEAP: u64 = ebpf::MM_HEAP_START;
const INPUT: u64 = ebpf::MM_INPUT_START;

/// See [`Case::accounts`].
const ACCOUNT_LEN: u64 = 48;
const ACCOUNT_SPACING: u64 = 256;

/// The address of an account region of [`Case::accounts`].
fn account_addr(index: u64) -> u64 {
    INPUT + (index + 1) * ACCOUNT_SPACING
}

/// Redirect the region to its alternate buffer.
const REDIRECT: u64 = 0;
/// Make the region read-only.
const PROTECT: u64 = 1;
/// Redirect the region to the first `len` bytes of its alternate buffer.
const TRUNCATE: u64 = 2;

thread_local! {
    /// The alternate buffers of the stack, of the heap and of the input of the VM running on
    /// this thread.
    static ALTERNATES: Cell<[*mut [u8]; 3]> =
        const { Cell::new([ptr::slice_from_raw_parts_mut(ptr::null_mut(), 0); 3]) };
}

/// Change the region at `vm_addr` (`STACK`, `HEAP` or `INPUT`) in the middle of an execution.
fn remap(mapping: &mut MemoryMapping, vm_addr: u64, action: u64, len: u64) {
    let alternate = ALTERNATES.get()[match vm_addr {
        STACK => 0,
        HEAP => 1,
        INPUT => 2,
        _ => panic!("no alternate for {:#x}", vm_addr),
    }];
    let (index, region) = mapping.find_region(vm_addr).unwrap();
    let mut region = region.clone();
    // SAFETY: The alternate buffers outlive the mapping (see `Case::run`) and nothing else
    // accesses them while the VM runs.
    unsafe {
        match action {
            REDIRECT => region.redirect(alternate),
            PROTECT => region.make_immutable(),
            TRUNCATE => {
                assert!(len as usize <= alternate.len());
                region.redirect(ptr::slice_from_raw_parts_mut(
                    alternate.cast::<u8>(),
                    len as usize,
                ))
            }
            _ => panic!("unknown action {}", action),
        }
        mapping.replace_region(index, region).unwrap();
    }
}

declare_builtin_function!(
    /// `change_region(vm_addr, action, len)`, see [`remap`].
    SyscallRemap,
    fn rust(
        context_object: &mut TestContextObject,
        vm_addr: u64,
        action: u64,
        len: u64,
        _arg4: u64,
        _arg5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        remap(&mut context_object.memory_mapping, vm_addr, action, len);
        Ok(0)
    }
);

/// Assembly that sets `reg` to `value`, the same way in every SBPF version.
fn imm64(reg: &str, value: u64) -> String {
    format!(
        "mov64 {reg}, {}
        lsh64 {reg}, 16
        or64 {reg}, {}
        lsh64 {reg}, 16
        or64 {reg}, {}
        lsh64 {reg}, 16
        or64 {reg}, {}",
        value >> 48,
        value >> 32 & 0xffff,
        value >> 16 & 0xffff,
        value & 0xffff,
    )
}

/// Assembly of the syscall that changes the region at `vm_addr`. Clobbers `r0` to `r3`.
fn remap_asm(vm_addr: u64, action: u64, len: u64) -> String {
    format!(
        "{}
        mov64 r2, {action}
        mov64 r3, {len}
        syscall change_region",
        imm64("r1", vm_addr)
    )
}

/// A program and the memory it runs against.
#[derive(Clone)]
struct Case {
    version: SBPFVersion,
    asm: String,
    max_call_depth: usize,
    stack_frame_size: usize,
    stack_writable: bool,
    /// Length and writability of the heap region. `None` leaves the heap unmapped.
    heap: Option<(usize, bool)>,
    alternate_stack_len: usize,
    alternate_heap_len: usize,
    /// Whether the input region (of 64 bytes) starts out writable.
    input_writable: bool,
    /// The alternate buffer of the input region is writable.
    alternate_input_len: usize,
    /// How many more regions follow the input region, `ACCOUNT_SPACING` apart and of
    /// `ACCOUNT_LEN` bytes each: more than a set of the translation cache of the mapping holds,
    /// all in the same set. The odd ones are read-only. Not for the aligned memory mapping.
    accounts: usize,
    /// What the access violation handler does to the stack or to the heap, as `(vm_addr, action,
    /// len)`, when the program stores to the read-only input region. The handler makes the input
    /// region writable as well, so that the store succeeds.
    handler: Option<(u64, u64, u64)>,
    /// What to start the execution with in `r10` instead of the top of the first stack frame.
    frame_pointer: Option<u64>,
    budget: u64,
}

impl Case {
    fn new(version: SBPFVersion, asm: impl Into<String>) -> Self {
        let config = Config::default();
        Self {
            version,
            asm: asm.into(),
            max_call_depth: config.max_call_depth,
            stack_frame_size: config.stack_frame_size,
            stack_writable: true,
            heap: Some((1024, true)),
            alternate_stack_len: config.stack_size(),
            alternate_heap_len: 1024,
            input_writable: false,
            alternate_input_len: 64,
            accounts: 0,
            handler: None,
            frame_pointer: None,
            budget: 10_000,
        }
    }

    fn config(&self) -> Config {
        Config {
            enabled_sbpf_versions: self.version..=self.version,
            max_call_depth: self.max_call_depth,
            stack_frame_size: self.stack_frame_size,
            ..Config::default()
        }
    }

    fn executable(&self) -> Executable<TestContextObject> {
        let mut loader = BuiltinProgram::new_loader(self.config());
        SyscallRemap::register(&mut loader, "change_region").unwrap();
        let executable = assemble::<TestContextObject>(&self.asm, Arc::new(loader))
            .unwrap_or_else(|error| panic!("{error}:\n{}", self.asm));
        executable.verify::<RequisiteVerifier>().unwrap();
        executable
    }

    fn run(&self, executable: &Executable<TestContextObject>, mode: ExecutionMode) -> Outcome {
        fn region(buffer: &mut [u8], vm_addr: u64, writable: bool) -> MemoryRegion {
            if writable {
                MemoryRegion::new(&raw mut *buffer, vm_addr)
            } else {
                MemoryRegion::new(&raw const *buffer, vm_addr)
            }
        }
        // Distinct contents everywhere, so that an access landing in the wrong buffer or at the
        // wrong offset shows up in what the program computes.
        fn buffer(len: usize, seed: u8) -> Vec<u8> {
            (0..len)
                .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
                .collect()
        }
        let config = self.config();
        let mut stack = buffer(config.stack_size(), 1);
        let mut heap = buffer(self.heap.map_or(0, |(len, _)| len), 2);
        let mut alternate_stack = buffer(self.alternate_stack_len, 3);
        let mut alternate_heap = buffer(self.alternate_heap_len, 4);
        let mut input = buffer(64, 5);
        let mut writable_input = buffer(64, 6);
        let mut alternate_input = buffer(self.alternate_input_len, 7);
        let mut accounts = buffer(self.accounts * ACCOUNT_LEN as usize, 8);
        ALTERNATES.set([
            &raw mut alternate_stack[..],
            &raw mut alternate_heap[..],
            &raw mut alternate_input[..],
        ]);

        let mut regions = vec![
            executable.get_ro_region(),
            region(&mut stack, STACK, self.stack_writable),
            region(&mut input, INPUT, self.input_writable),
        ];
        for (index, account) in accounts.chunks_mut(ACCOUNT_LEN as usize).enumerate() {
            regions.push(region(account, account_addr(index as u64), index % 2 == 0));
        }
        if let Some((_, writable)) = self.heap {
            regions.push(region(&mut heap, HEAP, writable));
        }
        let handler = self.handler;
        let writable_input_ptr = &raw mut writable_input[..];
        let handler: TestAccessViolationHandler =
            Box::new(move |context_object, region, _, _, vm_addr, _| {
                let Some((remapped, action, len)) = handler else {
                    return;
                };
                if !(INPUT..INPUT + 64).contains(&vm_addr) {
                    return;
                }
                // SAFETY: The mapping is not borrowed while the handler runs, and
                // `writable_input` outlives it.
                unsafe {
                    remap(&mut context_object.memory_mapping, remapped, action, len);
                    region.redirect(writable_input_ptr);
                }
            });
        let mut context_object = TestContextObject::new(self.budget);
        // SAFETY: The buffers of the regions outlive the mapping and hold plain bytes.
        context_object.memory_mapping =
            unsafe { MemoryMapping::from_regions(regions, &config, self.version) }.unwrap();
        context_object.access_violation_handler = Some(handler);
        let mut vm = EbpfVm::new(
            executable.get_loader().clone(),
            self.version,
            &mut context_object,
            config.stack_size(),
        );
        if let Some(frame_pointer) = self.frame_pointer {
            vm.registers[ebpf::FRAME_PTR_REG] = frame_pointer;
        }
        let mut call_frames = vec![CallFrame::default(); config.max_call_depth];
        let mut mode = mode;
        let (instruction_count, result) =
            vm.execute_program(executable, &mut mode, &mut call_frames);
        let pc = vm.registers[11];
        drop(context_object);
        ALTERNATES.set([ptr::slice_from_raw_parts_mut(ptr::null_mut(), 0); 3]);
        Outcome {
            instruction_count,
            result: format!("{result:?}"),
            pc,
            memory: [
                stack,
                heap,
                alternate_stack,
                alternate_heap,
                input,
                writable_input,
                alternate_input,
                accounts,
            ],
        }
    }

    /// Run the program with the interpreter, the parrot JIT and the parrot interpreter, which
    /// must all agree. Returns the result.
    fn check(&self) -> String {
        let executable = self.executable();
        let expected = self.run(&executable, ExecutionMode::Interpreted);
        executable.parrot_compile().unwrap();
        for (name, mode) in [
            ("parrot jit", ExecutionMode::Jit),
            ("parrot interpreter", ExecutionMode::ParrotInterpreted),
        ] {
            let outcome = self.run(&executable, mode);
            let context = || format!("{name}, {:?}:\n{}", self.version, self.asm);
            assert_eq!(outcome.result, expected.result, "{}", context());
            assert_eq!(
                outcome.instruction_count,
                expected.instruction_count,
                "{}",
                context()
            );
            assert_eq!(outcome.pc, expected.pc, "{}", context());
            const NAMES: [&str; 8] = [
                "stack",
                "heap",
                "alternate stack",
                "alternate heap",
                "input",
                "writable input",
                "alternate input",
                "accounts",
            ];
            // Once the budget runs out, the modes may disagree about how many of the stores
            // preceding the exhaustion reached memory.
            let memories = outcome.memory.iter().zip(&expected.memory);
            let compared = !expected.result.contains("ExceededMaxInstructions");
            for ((memory, expected), buffer) in memories.zip(NAMES).filter(|_| compared) {
                let difference = memory.iter().zip(expected).position(|(a, b)| a != b);
                assert_eq!(difference, None, "{buffer} differs, {}", context());
            }
        }
        expected.result
    }
}

struct Outcome {
    instruction_count: u64,
    result: String,
    pc: u64,
    /// The contents of the buffers after the execution.
    memory: [Vec<u8>; 8],
}

/// Accesses to a stack frame through `r10` and through a pointer derived from it, before and
/// after `change`.
fn stack_accesses_around(change: &str) -> String {
    format!(
        "mov64 r6, r10
        add64 r6, -64
        mov64 r7, 0x11
        stxdw [r10-8], r7
        stxdw [r6+48], r7
        {}
        mov64 r8, 0
        {change}
        ldxdw r0, [r10-8]
        ldxdw r7, [r6+48]
        add64 r0, r7
        ldxw r7, [r10-24]
        add64 r0, r7
        stdw [r10-32], 0x77
        stxdw [r6+24], r0
        sth [r6+16], 0x55
        stxb [r10-56], r0
        ldxdw r7, [r10-32]
        add64 r0, r7
        ldxh r7, [r6+16]
        add64 r0, r7
        exit",
        imm64("r9", INPUT),
    )
}

/// Likewise for the heap.
fn heap_accesses_around(change: &str) -> String {
    format!(
        "{}
        mov64 r7, 0x11
        stxdw [r6+8], r7
        {}
        {change}
        ldxdw r0, [r6+8]
        ldxw r7, [r6+16]
        add64 r0, r7
        stdw [r6+24], 0x77
        stxh [r6+32], r0
        ldxdw r7, [r6+24]
        add64 r0, r7
        ldxb r7, [r6+1016]
        add64 r0, r7
        exit",
        imm64("r6", HEAP),
        imm64("r9", INPUT),
    )
}

/// The store that makes the access violation handler of `Case::handler` run.
const INVOKE_HANDLER: &str = "stb [r9+3], 0x33";

/// What replaces a region in the middle of an execution, by the syscall or by the access violation
/// handler: `(action, len of the alternate buffer, len argument, whether the accesses after it
/// succeed)`.
fn changes(len: usize) -> Vec<(u64, usize, u64, bool)> {
    vec![
        (REDIRECT, len, 0, true),
        // A longer and a shorter buffer.
        (REDIRECT, len * 2, 0, true),
        (TRUNCATE, len, len as u64 / 2, true),
        (PROTECT, len, 0, false),
        (TRUNCATE, len, 0, false),
    ]
}

#[test]
fn test_stack_region_changed_by_syscall() {
    for version in VERSIONS {
        let stack_len = Config::default().stack_size();
        for (action, alternate_len, len, succeeds) in changes(stack_len) {
            let mut case = Case::new(
                version,
                stack_accesses_around(&remap_asm(STACK, action, len)),
            );
            case.alternate_stack_len = alternate_len;
            let result = case.check();
            assert_eq!(result.starts_with("Ok"), succeeds, "{result}");
        }
        // Too short for the accesses that follow, by a byte.
        let frame = Config::default().stack_frame_size as u64;
        for (len, succeeds) in [(frame, true), (frame - 1, false)] {
            let case = Case::new(
                version,
                stack_accesses_around(&remap_asm(STACK, TRUNCATE, len)),
            );
            let result = case.check();
            assert_eq!(result.starts_with("Ok"), succeeds, "{result}");
        }
    }
}

#[test]
fn test_stack_region_changed_by_access_violation_handler() {
    for version in VERSIONS {
        let stack_len = Config::default().stack_size();
        for (action, alternate_len, len, succeeds) in changes(stack_len) {
            let mut case = Case::new(version, stack_accesses_around(INVOKE_HANDLER));
            case.alternate_stack_len = alternate_len;
            case.handler = Some((STACK, action, len));
            let result = case.check();
            assert_eq!(result.starts_with("Ok"), succeeds, "{result}");
        }
    }
}

#[test]
fn test_stack_region_made_writable() {
    // The stack starts out read-only, so that nothing can be accessed inline, until the region is
    // replaced with a writable one.
    for version in VERSIONS {
        let stack_len = Config::default().stack_size();
        let mut case = Case::new(
            version,
            format!(
                "ldxdw r6, [r10-8]
                {}
                ldxdw r0, [r10-8]
                stxdw [r10-16], r6
                mov64 r7, r10
                stdw [r7-24], 0x77
                ldxdw r7, [r7-16]
                add64 r0, r7
                exit",
                remap_asm(STACK, REDIRECT, 0)
            ),
        );
        case.stack_writable = false;
        assert!(case.check().starts_with("Ok"));
        // Without the change the first store fails.
        case.asm = "ldxdw r6, [r10-8]\nstxdw [r10-16], r6\nexit".to_string();
        assert!(case.check().starts_with("Err"));
        case.asm = "mov64 r6, r10\nldxdw r0, [r6-8]\nstdw [r6-16], 1\nexit".to_string();
        assert!(case.check().starts_with("Err"));
        // The frame pointer is only in the region once it has been replaced with a longer one.
        let mut case = Case::new(
            version,
            format!(
                "{}
                ldxdw r0, [r10-8]
                stxdw [r10-16], r0
                exit",
                remap_asm(STACK, REDIRECT, 0)
            ),
        );
        case.alternate_stack_len = stack_len * 2;
        case.frame_pointer = Some(STACK + stack_len as u64 + 4096);
        case.max_call_depth = 2;
        assert!(case.check().starts_with("Ok"));
        case.asm = "ldxdw r0, [r10-8]\nexit".to_string();
        assert!(case.check().starts_with("Err"));
    }
}

/// A program that recurses `depth + 1` calls deep, runs `change` there and then accesses every stack
/// frame on the way back, through `r10` and through a pointer derived from it.
fn recursion_around(depth: u64, change: &str) -> String {
    format!(
        "mov64 r6, {depth}
        mov64 r8, 0
        {}
        call function_recurse
        ldxdw r7, [r10-8]
        add64 r8, r7
        stxdw [r10-16], r8
        mov64 r0, r8
        exit
        function_recurse:
        stxdw [r10-8], r6
        mov64 r7, r10
        stxb [r7-24], r6
        jeq r6, 0, +9
        add64 r6, -1
        call function_recurse
        ldxdw r7, [r10-8]
        add64 r8, r7
        mov64 r7, r10
        ldxb r7, [r7-24]
        add64 r8, r7
        stxdw [r10-16], r8
        exit
        {change}
        ldxdw r7, [r10-8]
        add64 r8, r7
        stw [r10-32], 0x77
        exit",
        imm64("r9", INPUT),
    )
}

#[test]
fn test_stack_region_changed_during_calls() {
    for version in VERSIONS {
        // With 20 frames of 4096 bytes the frame pointer is in the high mode of
        // `FastStackAccess` from a call depth of 11 on.
        for (max_call_depth, depths) in [(20, vec![0, 5, 12, 18]), (64, vec![1, 30, 62])] {
            let stack_len = max_call_depth * Config::default().stack_frame_size;
            let mut lens = vec![stack_len / 2, stack_len - 4096, stack_len - 1];
            // The length that moves the frame pointer of the deepest frame from the high mode to
            // the low mode and back.
            lens.extend([stack_len + 32768 - 4096, stack_len + 32768 + 8]);
            for depth in depths {
                let mut cases = changes(stack_len);
                cases.extend(
                    lens.iter()
                        .map(|&len| (TRUNCATE, stack_len * 2, len as u64, true)),
                );
                for (action, alternate_len, len, succeeds) in cases {
                    // A truncated stack must still hold all the frames, which are accessed on
                    // the way back.
                    let succeeds = if action == TRUNCATE {
                        len >= (depth + 2) * 4096
                    } else {
                        succeeds
                    };
                    for by_handler in [false, true] {
                        let change = if by_handler {
                            INVOKE_HANDLER.to_string()
                        } else {
                            remap_asm(STACK, action, len)
                        };
                        let mut case = Case::new(version, recursion_around(depth, &change));
                        case.max_call_depth = max_call_depth;
                        case.alternate_stack_len = alternate_len;
                        case.handler = by_handler.then_some((STACK, action, len));
                        let result = case.check();
                        assert_eq!(result.starts_with("Ok"), succeeds, "{result}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_heap_region_changed() {
    for version in VERSIONS {
        for (action, alternate_len, len, succeeds) in changes(1024) {
            // The accesses reach up to the end of the heap.
            let succeeds = succeeds && !(action == TRUNCATE && len < 1024);
            for by_handler in [false, true] {
                let change = if by_handler {
                    INVOKE_HANDLER.to_string()
                } else {
                    remap_asm(HEAP, action, len)
                };
                let mut case = Case::new(version, heap_accesses_around(&change));
                case.alternate_heap_len = alternate_len;
                case.handler = by_handler.then_some((HEAP, action, len));
                let result = case.check();
                assert_eq!(result.starts_with("Ok"), succeeds, "{result}");
            }
        }
        // A read-only heap that is replaced with a writable one.
        let mut case = Case::new(
            version,
            heap_accesses_around(&remap_asm(HEAP, REDIRECT, 0)).replace("stxdw [r6+8], r7", ""),
        );
        case.heap = Some((1024, false));
        assert!(case.check().starts_with("Ok"));
    }
}

const ACCESS_SIZES: [(&str, u64); 4] = [("b", 1), ("h", 2), ("w", 4), ("dw", 8)];

/// The memory of the cases of `check_region_boundaries`: `(region, length of the heap, whether
/// the region is writable)`.
const BOUNDARY_SETUPS: [(u64, Option<usize>, bool); 7] = [
    (STACK, Some(1024), true),
    (STACK, Some(1024), false),
    (HEAP, Some(1024), true),
    (HEAP, Some(1024), false),
    // Shorter than the widest access.
    (HEAP, Some(5), true),
    (HEAP, Some(0), true),
    (HEAP, None, true),
];

/// Every kind of access of every size around the start and the end of the stack region and of the
/// heap region, and to addresses that wrap around.
fn check_region_boundaries(version: SBPFVersion) {
    // The smallest stack of 4096 byte frames that `FastStackAccess` applies to.
    let max_call_depth = 17;
    let stack_len = (max_call_depth * Config::default().stack_frame_size) as u64;
    for (region, heap_len, writable) in BOUNDARY_SETUPS {
        let (start, len) = match region {
            STACK => (STACK, stack_len),
            _ => (HEAP, heap_len.unwrap_or(0) as u64),
        };
        let end = start + len;
        // Around the start, around the end (which covers the accesses ending exactly at and one
        // byte past the end of the region for each size, and the last 7 bytes), and the
        // addresses where the access or the offset wraps around.
        let mut addrs = vec![start - 8, start - 1, start, start + 1];
        addrs.extend((0..=10).map(|below| (end + 1).wrapping_sub(below)));
        addrs.extend([u64::MAX - 8, u64::MAX - 7, u64::MAX - 3, u64::MAX, 0, 1]);
        for addr in addrs {
            for (size, bytes) in ACCESS_SIZES {
                // Whether the access is within the region. `None` if this is about another
                // region.
                let within = (addr.wrapping_sub(start) <= len + 8)
                    .then(|| addr >= start && addr + bytes <= end);
                for (base, off) in [
                    (addr, 0i64),
                    (addr.wrapping_sub(0x7fff), 0x7fff),
                    (addr.wrapping_add(0x8000), -0x8000),
                ] {
                    for (access, is_store) in [
                        (format!("ldx{size} r0, [r1{off:+}]"), false),
                        (format!("stx{size} [r1{off:+}], r2"), true),
                        (format!("st{size} [r1{off:+}], -0x12345678"), true),
                        (format!("st{size} [r1{off:+}], 0x12345678"), true),
                    ] {
                        let mut case = Case::new(
                            version,
                            format!(
                                "{}\n{}\n{access}\nexit",
                                imm64("r1", base),
                                imm64("r2", 0x8877665544332211)
                            ),
                        );
                        case.max_call_depth = max_call_depth;
                        case.alternate_stack_len = 0;
                        case.alternate_heap_len = 0;
                        case.heap = heap_len.map(|len| (len, region != HEAP || writable));
                        case.stack_writable = region != STACK || writable;
                        let result = case.check();
                        if let Some(within) = within {
                            let succeeds = within && (writable || !is_store);
                            assert_eq!(
                                result.starts_with("Ok"),
                                succeeds,
                                "{:?} {:#x} {}: {}",
                                version,
                                addr,
                                access,
                                result
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_region_boundaries_v0() {
    check_region_boundaries(SBPFVersion::V0);
}

#[test]
fn test_region_boundaries_v1() {
    check_region_boundaries(SBPFVersion::V1);
}

#[test]
fn test_region_boundaries_v2() {
    check_region_boundaries(SBPFVersion::V2);
}

#[test]
fn test_region_boundaries_v3() {
    check_region_boundaries(SBPFVersion::V3);
}

#[test]
fn test_region_boundaries_v4() {
    check_region_boundaries(SBPFVersion::V4);
}

#[test]
fn test_loads_zero_extend_and_stores_truncate() {
    for &version in SBPFVersion::ALL {
        for (region, offset) in [(STACK, 512), (HEAP, 64)] {
            for (size, bytes) in ACCESS_SIZES {
                let mask = u64::MAX >> (64 - 8 * bytes);
                // Every store leaves the bytes next to it alone, and every load clears the upper
                // bits of the register. The immediate is sign extended to 64 bits.
                let case = Case::new(
                    version,
                    format!(
                        "{}
                        {}
                        {}
                        stxdw [r1+0], r3
                        stxdw [r1+8], r3
                        stxdw [r1+16], r3
                        stx{size} [r1+0], r2
                        st{size} [r1+8], -2
                        st{size} [r1+16], 0x7edcba98
                        ldxdw r4, [r1+0]
                        ldxdw r5, [r1+8]
                        ldxdw r6, [r1+16]
                        xor64 r4, r5
                        xor64 r4, r6
                        mov64 r0, -1
                        ldx{size} r0, [r1+8]
                        add64 r0, r4
                        exit",
                        imm64("r1", region + offset),
                        imm64("r2", 0x8877665544332211),
                        imm64("r3", 0x5555555555555555),
                    ),
                );
                let ones = 0x5555555555555555 & !mask;
                let expected = ((ones | (0x8877665544332211 & mask))
                    ^ (ones | (-2i64 as u64 & mask))
                    ^ (ones | (0x7edcba98 & mask)))
                    .wrapping_add(-2i64 as u64 & mask);
                assert_eq!(
                    case.check(),
                    format!("Ok({expected})"),
                    "{version:?} {size}"
                );
            }
        }
    }
}

#[test]
fn test_exceeded_budget_takes_precedence() {
    for &version in SBPFVersion::ALL {
        // Whether a load from and a store to the address succeed.
        for (addr, loads, stores) in [
            (STACK + 512, true, true),
            (HEAP + 64, true, true),
            (HEAP + 1024, false, false),
            (INPUT, true, false),
        ] {
            for (access, succeeds) in [
                ("ldxdw r0, [r1+0]", loads),
                ("stxdw [r1+0], r1", stores),
                ("stdw [r1+0], 1", stores),
            ] {
                // The access is the 8th instruction, and running out of budget at it takes
                // precedence over its failure.
                for budget in 6..=9 {
                    let mut case =
                        Case::new(version, format!("{}\n{access}\nexit", imm64("r1", addr)));
                    case.budget = budget;
                    let result = case.check();
                    if budget < 8 || (budget < 9 && succeeds) {
                        assert_eq!(result, "Err(ExceededMaxInstructions)");
                    } else {
                        assert_eq!(result.starts_with("Ok"), succeeds, "{result}");
                    }
                }
            }
        }
    }
}

/// Accesses to the stack (through `r10` and through a pointer derived from it), to the heap and
/// to the input region, before and after `change`. Between them they take every way there is to
/// a load or a store: the `r10`-relative check, the inline check of the stack and of the heap
/// regions, and for everything else the support function, which probes the translation cache of
/// the mapping before it calls into it.
fn mixed_accesses_around(change: &str) -> String {
    format!(
        "mov64 r6, r10
        add64 r6, -64
        {}
        {}
        mov64 r7, 0x11
        stxdw [r10-8], r7
        stxdw [r6+48], r7
        stxdw [r8+8], r7
        ldxdw r4, [r9+8]
        ldxw r5, [r9+60]
        add64 r4, r5
        ldxb r5, [r8+1023]
        add64 r4, r5
        {change}
        ldxdw r0, [r10-8]
        ldxdw r7, [r6+48]
        add64 r0, r7
        ldxdw r7, [r8+8]
        add64 r0, r7
        ldxdw r7, [r9+8]
        add64 r0, r7
        ldxb r7, [r9+33]
        add64 r0, r7
        add64 r0, r4
        stdw [r10-32], 0x77
        stxdw [r6+24], r0
        stxw [r8+16], r0
        sth [r8+1016], 0x55
        ldxh r7, [r8+1016]
        add64 r0, r7
        ldxb r7, [r8+1023]
        add64 r0, r7
        stxb [r9+5], r0
        ldxdw r7, [r9+0]
        add64 r0, r7
        exit",
        imm64("r8", HEAP),
        imm64("r9", INPUT),
    )
}

#[test]
fn test_any_region_changed_between_mixed_accesses() {
    let stack_len = Config::default().stack_size();
    for version in VERSIONS {
        // Nothing changes: the reference for the results below.
        let mut unchanged = Case::new(version, mixed_accesses_around(""));
        unchanged.input_writable = true;
        let unchanged = unchanged.check();
        assert!(unchanged.starts_with("Ok"), "{}", unchanged);
        for (target, target_len) in [(STACK, stack_len), (HEAP, 1024), (INPUT, 64)] {
            for (action, alternate_len, len, _) in changes(target_len) {
                // `(changed by the handler, the input region starts out writable)`. The handler
                // only runs for a store to a read-only input region, which it then redirects
                // to a writable buffer on top of what it does to `target`.
                let mut ways = vec![(false, false), (false, true)];
                if target != INPUT {
                    ways.push((true, false));
                }
                for (by_handler, input_writable) in ways {
                    let change = if by_handler {
                        INVOKE_HANDLER.to_string()
                    } else {
                        remap_asm(target, action, len)
                    };
                    let mut case = Case::new(version, mixed_accesses_around(&change));
                    case.input_writable = input_writable;
                    match target {
                        STACK => case.alternate_stack_len = alternate_len,
                        HEAP => case.alternate_heap_len = alternate_len,
                        _ => case.alternate_input_len = alternate_len,
                    }
                    case.handler = by_handler.then_some((target, action, len));
                    let result = case.check();
                    // The accesses reach up to the end of the heap, and the last store needs a
                    // writable input region, which the alternate buffer is.
                    let all_succeed = (action == REDIRECT
                        || (action == TRUNCATE && target == STACK && len > 0))
                        && (input_writable || by_handler || target == INPUT);
                    assert_eq!(
                        result.starts_with("Ok"),
                        all_succeed,
                        "{version:?} {target:#x} {action} {len} {by_handler}: {result}"
                    );
                    // The buffers differ in their contents, so the accesses after the change
                    // did not see the old ones.
                    if all_succeed {
                        assert_ne!(result, unchanged, "{version:?} {target:#x} {action}");
                    }
                }
            }
        }
    }
}

/// The versions with the unaligned memory mapping, which is the one with a translation cache.
const UNALIGNED_VERSIONS: [SBPFVersion; 4] = [
    SBPFVersion::V0,
    SBPFVersion::V1,
    SBPFVersion::V2,
    SBPFVersion::V3,
];

#[test]
fn test_account_regions_evict_each_other_around_changes() {
    const ACCOUNTS: u64 = 7;
    // Every account is accessed in every round, so the cache set that they share keeps evicting.
    let round = |order: &[u64]| -> String {
        order
            .iter()
            .map(|&index| {
                let store = if index % 2 == 0 {
                    "stxw [r8+8], r7\nstb [r8+47], 0x21"
                } else {
                    ""
                };
                format!(
                    "{}
                    ldxdw r5, [r8+0]
                    add64 r7, r5
                    ldxb r5, [r8+47]
                    add64 r7, r5
                    ldxw r5, [r8+44]
                    add64 r7, r5
                    {store}
                    ldxdw r5, [r9+0]
                    add64 r7, r5
                    ldxdw r5, [r10-8]
                    add64 r7, r5\n",
                    imm64("r8", account_addr(index))
                )
            })
            .collect()
    };
    let forward: Vec<u64> = (0..ACCOUNTS).collect();
    let backward: Vec<u64> = (0..ACCOUNTS).rev().collect();
    for version in UNALIGNED_VERSIONS {
        for by_handler in [false, true] {
            let change = |target: u64| {
                if by_handler {
                    INVOKE_HANDLER.to_string()
                } else {
                    remap_asm(target, REDIRECT, 0)
                }
            };
            for target in [STACK, HEAP, INPUT] {
                if by_handler && target == INPUT {
                    continue;
                }
                let mut case = Case::new(
                    version,
                    format!(
                        "{}
                        mov64 r7, 0
                        stdw [r10-8], 0x31
                        {}
                        {}
                        {}
                        {}
                        {}
                        mov64 r0, r7
                        exit",
                        imm64("r9", INPUT),
                        round(&forward),
                        round(&backward),
                        change(target),
                        round(&forward),
                        round(&backward),
                    ),
                );
                case.accounts = ACCOUNTS as usize;
                case.handler = by_handler.then_some((target, REDIRECT, 0));
                let result = case.check();
                assert!(
                    result.starts_with("Ok"),
                    "{:?} {:#x}: {}",
                    version,
                    target,
                    result
                );
            }
        }
    }
}

/// Every kind of access of every size around the start and the end of a region that only the
/// support functions translate (see `check_region_boundaries` for the stack and the heap), with
/// the translation cache of the mapping in the states given by `warm_ups`: assembly for `r1`
/// pointing at the region.
fn check_cached_region_boundaries(
    version: SBPFVersion,
    start: u64,
    len: u64,
    setups: &[(bool, usize)],
    warm_ups: &[String],
) {
    let end = start + len;
    let mut addrs = vec![start - 8, start - 1, start, start + 1];
    addrs.extend((0..=10).map(|below| (end + 1).wrapping_sub(below)));
    for &(writable, accounts) in setups {
        for warm_up in warm_ups {
            for &addr in &addrs {
                for (size, bytes) in ACCESS_SIZES {
                    let within = addr >= start && addr + bytes <= end;
                    for (base, off) in [(addr, 0i64), (addr.wrapping_add(0x8000), -0x8000)] {
                        for (access, is_store) in [
                            (format!("ldx{size} r0, [r4{off:+}]"), false),
                            (format!("stx{size} [r4{off:+}], r2"), true),
                            (format!("st{size} [r4{off:+}], -0x12345678"), true),
                        ] {
                            let mut case = Case::new(
                                version,
                                format!(
                                    "{}\n{warm_up}\n{}\n{}\n{access}\nexit",
                                    imm64("r1", start),
                                    imm64("r4", base),
                                    imm64("r2", 0x8877665544332211)
                                ),
                            );
                            case.input_writable = writable;
                            case.accounts = accounts;
                            let result = case.check();
                            let succeeds = within && (writable || !is_store);
                            assert_eq!(
                                result.starts_with("Ok"),
                                succeeds,
                                "{:?} {:#x} {} after {:?}: {}",
                                version,
                                addr,
                                access,
                                warm_up,
                                result
                            );
                        }
                    }
                }
            }
        }
    }
}

fn check_input_boundaries(version: SBPFVersion) {
    // Not in the cache, and cached by a load or by a (possibly failing) store.
    let warm_ups = [
        String::new(),
        "ldxb r3, [r1+0]".to_string(),
        "ldxdw r3, [r1+56]".to_string(),
    ];
    check_cached_region_boundaries(version, INPUT, 64, &[(false, 0), (true, 0)], &warm_ups);
}

#[test]
fn test_input_boundaries_v0() {
    check_input_boundaries(SBPFVersion::V0);
}

#[test]
fn test_input_boundaries_v1() {
    check_input_boundaries(SBPFVersion::V1);
}

#[test]
fn test_input_boundaries_v2() {
    check_input_boundaries(SBPFVersion::V2);
}

#[test]
fn test_input_boundaries_v3() {
    check_input_boundaries(SBPFVersion::V3);
}

#[test]
fn test_input_boundaries_v4() {
    check_input_boundaries(SBPFVersion::V4);
}

/// Likewise for one of several regions that share a set of the translation cache.
fn check_account_boundaries(version: SBPFVersion) {
    const ACCOUNTS: u64 = 6;
    // Loads from every other account, which leave the one that `r1` points at (if it was cached
    // before them) in a later way of the set or evicted from it.
    let others = |target: u64| -> String {
        (0..ACCOUNTS)
            .filter(|&index| index != target)
            .map(|index| format!("{}\nldxb r3, [r5+1]\n", imm64("r5", account_addr(index))))
            .collect()
    };
    // A writable account and a read-only one.
    for target in [2, 3] {
        let warm_ups = [
            String::new(),
            "ldxb r3, [r1+0]".to_string(),
            format!("ldxb r3, [r1+0]\n{}", others(target)),
            format!("{}ldxb r3, [r1+0]", others(target)),
        ];
        check_cached_region_boundaries(
            version,
            account_addr(target),
            ACCOUNT_LEN,
            &[(target % 2 == 0, ACCOUNTS as usize)],
            &warm_ups,
        );
    }
}

#[test]
fn test_account_boundaries_v0() {
    check_account_boundaries(SBPFVersion::V0);
}

#[test]
fn test_account_boundaries_v1() {
    check_account_boundaries(SBPFVersion::V1);
}

#[test]
fn test_account_boundaries_v2() {
    check_account_boundaries(SBPFVersion::V2);
}

#[test]
fn test_account_boundaries_v3() {
    check_account_boundaries(SBPFVersion::V3);
}

/// Number of instructions in `asm`, none of which may take two slots.
fn insn_count(asm: &str) -> usize {
    asm.lines().filter(|line| !line.trim().is_empty()).count()
}

/// A program that recurses until `depth` calls are nested, runs `change` there and returns.
///
/// `probes` are `(call depth, after the call of that depth has returned, assembly)`: what to run
/// at that call depth (0 being where the execution starts), either before it calls the next one
/// (or runs `change`) or after that has returned.
fn nested_calls_with_probes(depth: u64, change: &str, probes: &[(u64, bool, String)]) -> String {
    let probe = |at: u64, after: bool| -> String {
        probes
            .iter()
            .filter(|probe| probe.0 == at && probe.1 == after)
            .map(|probe| format!("{}\n", probe.2))
            .collect()
    };
    // `r6` is how many more calls to nest, so `depth + 1 - r6` is the call depth in the function.
    // Each probe is guarded by a jump over it.
    let guarded = |after: bool| -> String {
        (1..=depth)
            .map(|at| {
                let probe = probe(at, after);
                match insn_count(&probe) {
                    0 => String::new(),
                    count => format!("jne r6, {}, +{count}\n{probe}", depth + 1 - at),
                }
            })
            .collect()
    };
    format!(
        "{}
        mov64 r6, {depth}
        {}
        call function_nest
        {}
        mov64 r0, 0
        exit
        function_nest:
        {}
        jne r6, 1, +{}
        {change}
        ja +3
        add64 r6, -1
        call function_nest
        add64 r6, 1
        {}
        exit",
        imm64("r9", INPUT),
        probe(0, false),
        probe(0, true),
        guarded(false),
        insn_count(change) + 1,
        guarded(true),
    )
}

/// Accesses of one and of eight bytes at the lowest and at the highest addresses of the range
/// `start..end` and right outside of it, as `(assembly for an access at r5 + off, address,
/// whether it is within the range)`.
fn accesses_at_bounds(start: u64, end: u64) -> Vec<(&'static str, u64, bool)> {
    let mut accesses = Vec::new();
    for (load, store, bytes) in [("ldxb r0", "stb", 1), ("ldxdw r0", "stdw", 8)] {
        for (addr, within) in [
            (start, true),
            (start - 1, false),
            (end - bytes, true),
            (end - bytes + 1, false),
        ] {
            accesses.push((load, addr, within));
            accesses.push((store, addr, within));
        }
    }
    accesses
}

/// The access `insn` at `addr`, relative to the frame pointer `r10` (if the offset is within
/// reach) and to a register holding `addr - off`.
fn access_asm(insn: &str, addr: u64, r10: u64, off: i64) -> Vec<String> {
    let format = |base: &str, off: i64| match insn.split_once(' ') {
        Some((load, register)) => format!("{load} {register}, [{base}{off:+}]"),
        None => format!("{insn} [{base}{off:+}], 0x5a"),
    };
    let mut asm = vec![format!(
        "{}\n{}",
        imm64("r5", addr.wrapping_sub(off as u64)),
        format("r5", off)
    )];
    let from_r10 = addr.wrapping_sub(r10) as i64;
    if (i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&from_r10) {
        asm.push(format("r10", from_r10));
    }
    asm
}

#[test]
fn test_stack_bounds_at_every_call_depth() {
    // The smallest stack of 4096 byte frames that `FastStackAccess` applies to. Its low mode
    // covers the call depths up to 7 and the high mode the ones from 8 on, and the 16-bit offsets
    // reach the start of the stack from the depths up to 6 and its end from 9 on.
    let max_call_depth = 17;
    let depth = 16;
    let stack_len = (max_call_depth * Config::default().stack_frame_size) as u64;
    for version in VERSIONS {
        for at in 0..=depth {
            let r10 = STACK + 4096 * (at + 1);
            for (insn, addr, within) in accesses_at_bounds(STACK, STACK + stack_len) {
                for access in access_asm(insn, addr, r10, 0x40) {
                    for after in [false, true] {
                        if at == depth && after {
                            continue;
                        }
                        let probes = [(at, after, access.clone())];
                        let mut case =
                            Case::new(version, nested_calls_with_probes(depth, "", &probes));
                        case.max_call_depth = max_call_depth;
                        let result = case.check();
                        assert_eq!(
                            result.starts_with("Ok"),
                            within,
                            "{:?} depth {} after {}: {}: {}",
                            version,
                            at,
                            after,
                            access,
                            result
                        );
                    }
                }
            }
        }
        // One call too many.
        let mut case = Case::new(version, nested_calls_with_probes(depth + 1, "", &[]));
        case.max_call_depth = max_call_depth;
        assert!(case.check().contains("CallDepthExceeded"));
    }
}

/// A syscall or the access violation handler changes the stack region while calls are nested,
/// and the callers find the bounds of the new region on the way back.
fn check_stack_bounds_after_change_in_nested_call(version: SBPFVersion) {
    let max_call_depth = 17;
    let stack_len = (max_call_depth * Config::default().stack_frame_size) as u64;
    {
        // How deep the calls are nested when the stack changes. The frame pointer is in the low
        // mode of `FastStackAccess` up to the call depth of 7.
        for depth in [1, 3, 9, 16] {
            // The stack region gets shorter (which leaves the frame pointer of the deepest call
            // the limit allows outside of it) or longer.
            for (alternate_len, len) in [
                (stack_len, stack_len - 4096),
                (stack_len, stack_len - 37),
                (stack_len, 4096 * 12 + 5),
                (stack_len * 2, stack_len + 5),
                (stack_len * 2, stack_len * 2),
            ] {
                let end = STACK + len;
                for by_handler in [false, true] {
                    let change = if by_handler {
                        INVOKE_HANDLER.to_string()
                    } else {
                        remap_asm(STACK, TRUNCATE, len)
                    };
                    // On the way back, at every call depth.
                    let mut ats = vec![0, 1, depth / 2, depth - 1];
                    ats.retain(|&at| at < depth);
                    ats.dedup();
                    for at in ats {
                        let r10 = STACK + 4096 * (at + 1);
                        for (insn, addr, within) in accesses_at_bounds(STACK, end) {
                            for access in access_asm(insn, addr, r10, -0x40) {
                                let probes = [(at, true, access.clone())];
                                let mut case = Case::new(
                                    version,
                                    nested_calls_with_probes(depth, &change, &probes),
                                );
                                case.max_call_depth = max_call_depth;
                                case.alternate_stack_len = alternate_len as usize;
                                case.handler = by_handler.then_some((STACK, TRUNCATE, len));
                                let result = case.check();
                                assert_eq!(
                                    result.starts_with("Ok"),
                                    within,
                                    "{:?} {} at {} of {}, {}: {}: {}",
                                    version,
                                    len,
                                    at,
                                    depth,
                                    by_handler,
                                    access,
                                    result
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_stack_bounds_after_change_in_nested_call_v0() {
    check_stack_bounds_after_change_in_nested_call(SBPFVersion::V0);
}

#[test]
fn test_stack_bounds_after_change_in_nested_call_v3() {
    check_stack_bounds_after_change_in_nested_call(SBPFVersion::V3);
}

#[test]
fn test_stack_bounds_after_change_in_nested_call_v4() {
    check_stack_bounds_after_change_in_nested_call(SBPFVersion::V4);
}
