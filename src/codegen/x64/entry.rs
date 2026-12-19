//! Starting the execution of the guest BPF code.

use super::host_abi;
use super::supporting_code::{address, load_bpf_register, Asm, SupportingCode};
use crate::codegen::generate::{self, Reg, TemplateOpcode};
use crate::codegen::host;
use crate::codegen::{finish_execution, initial_meter};
use crate::ebpf;
use crate::elf::Executable;
use crate::memory_region::MemoryMapping;
use crate::program::JitProgram;
use crate::vm::{ContextObject, EbpfVm};
use dynasmrt::{DynasmApi, DynasmLabelApi};
use std::convert::TryFrom;
use std::num::NonZeroU64;

/// Run `executable` starting at `vm.registers[11]`, with `vm.previous_instruction_meter` as the
/// budget.
///
/// `jit` is the `pc_section` and the machine code (in executable memory) of the JIT output for the
/// `executable`, or `None` to interpret it.
///
/// This function implements the host-side logic for starting the execution of the guest.
pub(in crate::codegen) fn enter<C: ContextObject>(
    executable: &Executable<C>,
    jit: Option<&JitProgram>,
    vm: &mut EbpfVm<C>,
) {
    let version = executable.get_sbpf_version();
    let (bpf_vm_addr, bpf) = executable.get_text_bytes();
    let pc = vm.registers[11] as usize;
    let (start_addr, insn, jit_pc_section, code, mem_offset_key) = match jit {
        Some(program) => {
            let (pc_section, text_section) = (program.pc_section(), program.text_section());
            (
                (text_section.as_ptr() as usize).wrapping_add(pc_section[pc] as usize),
                bpf.as_ptr()
                    .wrapping_add(ebpf::INSN_SIZE.wrapping_add(program.random_key as usize)),
                pc_section.as_ptr(),
                text_section.as_ptr(),
                super::mem_offset_key(program.random_key),
            )
        }
        None => {
            // `pc` is bounds checked by the indexing below.
            let starting_insn = bpf.as_chunks::<{ ebpf::INSN_SIZE }>().0[pc];
            let opcode = TemplateOpcode::of(u64::from_le_bytes(starting_insn));
            (
                generate::interpreter_step(version, opcode) as usize,
                bpf.as_ptr()
                    .wrapping_add(pc.wrapping_add(1).wrapping_mul(ebpf::INSN_SIZE)),
                std::ptr::null(),
                generate::interpreter(version).steps.as_ptr(),
                // The interpreter reads the offsets from the instructions.
                0,
            )
        }
    };
    let entry_point = SupportingCode::get().entry_point;
    let config = executable.get_config();
    let meter = initial_meter(bpf, vm);
    let (max_call_depth, stack_frame_size) = (config.max_call_depth, config.stack_frame_size);
    let stack_frame_bump = if version.manual_stack_frame_bump() {
        0
    } else {
        stack_frame_size as u64
    };
    let frame_ptr = vm.registers[ebpf::FRAME_PTR_REG];
    let frame_ptr_span = if version.manual_stack_frame_bump() {
        FRAME_PTR_UNMANAGED
    } else {
        // Calls move the frame pointer up by a stack frame each.
        let span = (max_call_depth.saturating_sub(1) as u64).checked_mul(stack_frame_size as u64);
        // `FastStackAccess::disabled` relies on this to keep every access at every call depth on
        // the slow path.
        assert!(
            span.is_some_and(|span| span <= (1 << 63) - 2 * STACK_ACCESS_REACH),
            "the stack frames are too large"
        );
        span.unwrap()
    };
    // The depth limit counts the frame that the execution starts in.
    let calls_allowed = max_call_depth.saturating_sub(1) as u64;
    // The limit on the stack pointer for that number of calls, see `CALL_STACK`. It is an offset
    // below the frame pointer of `entry_point` here, which turns it into an address: the guest
    // code starts past the `Frame` and a return address, and from there every level of calls
    // takes `CALL_STACK`.
    let guest_stack = (std::mem::size_of::<Frame>() as u64).wrapping_add(8);
    let inline_call_limit = guest_stack.saturating_add(calls_allowed.saturating_mul(CALL_STACK));
    let call_depth_limit = inline_call_limit.saturating_add(SUPPORT_STACK);
    let memory: *mut MemoryMapping = vm.context().active_mapping();
    vm.memory_mapping = memory;
    let mut frame = Frame {
        stack_check_origin: 0,
        stack_check_neg_switch: 0,
        stack_check_k: 0,
        vm: std::ptr::from_mut(vm).cast(),
        memory,
        memory_generation: 0,
        stack_region_hint: 0,
        heap_region_hint: 0,
        frame_ptr_entry: frame_ptr,
        frame_ptr_span,
        text_section_len: bpf.len() as u64,
        text_section_host_to_vm: bpf_vm_addr.wrapping_sub(bpf.as_ptr() as u64),
        jit_pc_section,
        // From the loader of the executable rather than `vm.loader` (they are meant to be the
        // same), as that one is certain to outlive the execution.
        syscalls: executable.get_loader().syscall_table().as_ptr(),
        invoke_builtin: host::invoke_builtin::<C> as *const u8,
        memory_functions: host::MemoryFunctions::<C>::get(),
        function_registry: std::ptr::from_ref(executable.get_function_registry()).cast(),
        mem_offset_key,
        exit: std::ptr::null(),
        next_insn: bpf
            .as_ptr()
            .wrapping_add(pc.wrapping_add(1).wrapping_mul(ebpf::INSN_SIZE)),
        text_section: bpf.as_ptr(),
        text_section_limit: bpf.as_ptr_range().end,
        code,
        inline_call_limit,
        call_depth_limit,
        stack_frame_bump,
        stack_check: 0,
        stack_host_delta: 0,
        stack_start: 0,
        stack_limit: 0,
        stack_host: 0,
        heap_delta: 0,
        heap_limit: 0,
        heap_host_delta: 0,
    };
    frame.cache_memory(vm.memory(), frame_ptr);
    let exit_code: u64;
    let last_pc_address: u64;
    let remaining: u64;
    let r0: u64;
    // SAFETY:
    //
    // Contract from `asm!`: r[asm.rules.reg-not-input]: Any registers not specified as inputs will
    // contain an undefined value on entry to the assembly code.
    //
    // Contract from `asm!`: r[asm.rules.reg-not-output]: Any registers not specified as outputs
    // must have the same value upon exiting the assembly code as they had on entry, otherwise
    // behavior is undefined.
    //
    // Contract from `asm!`: r[asm.rules.unwind]: Behavior is undefined if execution unwinds out of
    // the assembly code. This also applies if the assembly code calls a function which then
    // unwinds.
    //
    // Contract from `asm!`: r[asm.rules.mem-same-as-ffi]: The set of memory locations that assembly
    // code is allowed to read and write are the same as those allowed for an FFI function. If the
    // `readonly` option is set, then only memory reads are allowed. If the `nomem` option is set
    // then no reads or writes to memory are allowed.
    //
    // Contract from `asm!`: r[asm.rules.stack-below-sp]: Unless the `nostack` option is set,
    // assembly code is allowed to use stack space below the stack pointer. On entry to the assembly
    // code the stack pointer is guaranteed to be suitably aligned (according to the target ABI) for
    // a function call. You are responsible for making sure you don't overflow the stack (e.g. use
    // stack probing to ensure you hit a guard page). You should adjust the stack pointer when
    // allocating stack memory as required by the target ABI. The stack pointer must be restored to
    // its original value before leaving the assembly code.
    //
    // Contract from `asm!`: r[asm.rules.x86-df]: On x86, the direction flag (DF in `EFLAGS`) is
    // clear on entry to the assembly code and must be clear on exit.
    //
    // Contract from `asm!`: r[asm.rules.x86-x87]: On x86, the x87 floating-point register stack
    // must remain unchanged unless all of the `st([0-7])` registers have been marked as clobbered
    // with `out("st(0)") _, out("st(1)") _, ...`.
    //
    // Contract from `asm!`: r[asm.rules.x86-prefix-restriction]: On x86, inline assembly must not
    // end with an instruction prefix (such as `LOCK`) that would apply to instructions generated by
    // the compiler.
    //
    // Evidence: The code only relies on the values of the registers that are inputs (`rsi`, `r8`,
    // `rax`, `rcx` and `rdx`). Of the general purpose registers, `rbx` is pushed and popped,
    // `entry_point` restores `rbp` and `rsp` (with `leave`, whichever depth of internal calls
    // `exit` or `terminate` jumps back from), and the rest are outputs, as are all the registers
    // `clobber_abi("sysv64")` covers, so nothing else is changed on exit. The host functions that
    // the generated code calls are `extern "sysv64"`, which does not unwind (a panic in them
    // aborts). The memory the code accesses is reachable from the pointers passed in, just like for
    // an FFI function. The stack is used below the stack pointer with pushes and calls. Nothing the
    // code emits sets the direction flag or uses x87.
    unsafe {
        std::arch::asm!(
            "push rbx",
            "call r8",
            "pop rbx",
            inout("rsi") &raw mut frame => r0,
            inout("r8") entry_point => _,
            inout("rax") insn => exit_code,
            inout("rcx") start_addr => last_pc_address,
            inout("rdx") meter => remaining,
            lateout("rdi") _,
            lateout("r9") _,
            lateout("r10") _,
            lateout("r11") _,
            lateout("r12") _,
            lateout("r13") _,
            lateout("r14") _,
            lateout("r15") _,
            clobber_abi("sysv64")
        );
    }
    let last_pc = last_pc_address.wrapping_sub(bpf.as_ptr() as u64)
        / const { NonZeroU64::new(ebpf::INSN_SIZE as u64).unwrap() };
    finish_execution(vm, exit_code as i8, remaining, r0, last_pc);
}

/// Reach of the 16-bit offsets in `r10`-relative accesses.
const STACK_ACCESS_REACH: u64 = i16::MIN.unsigned_abs() as u64;

/// [`Frame::frame_ptr_span`] of the SBPF versions where the programs move `r10` themselves, which
/// rules out [`FastStackAccess`].
const FRAME_PTR_UNMANAGED: u64 = u64::MAX;

/// The data needed for fast `r10`-relative stack accesses.
///
/// The approach used here depends on the stack being longer than twice `STACK_ACCESS_REACH` (plus 7
/// for the width of an access of up to 8 bytes). Because of this property each access has to test
/// at most one boundary:
///
/// * If `r10 ± STACK_ACCESS_REACH` cannot go past either end of the stack region, no check is
///   necessary;
/// * If `r10 - STACK_ACCESS_REACH` can go past the start of the stack region, only the start needs
///   to be checked (low mode);
/// * If `r10 + STACK_ACCESS_REACH` can go past the end of the stack region, only the end needs to
///   be checked (high mode).
///
/// Which of the three cases above applies can be determined at the time when `r10` changes, which
/// is a much rarer operation compared to stack accesses.
///
/// We construct and maintain some shadow state: [`Frame::stack_check`] such that
/// `sign(off - stack_check) = 0` indicates an in-bounds access of up to 8 bytes at `r10 + off`,
/// the host address of which is then `host_delta + r10 + off`.
///
/// The JIT templates do not have `off` but `off + key` (see [`Frame::mem_offset_key`]), so `key`
/// is added to `stack_check` and subtracted from `host_delta`, which the description of the
/// fields below leaves out.
///
/// `stack_check` is a function of `r10` and of the fields here alone (see [`Self::check`]), and
/// the fields here in turn describe the stack region of the memory mapping as of
/// [`Frame::memory_generation`]. Nothing derived from them is kept anywhere else (in particular,
/// nothing is saved across calls), so that [`Frame::cache_memory`] can bring all of it up to date
/// at any call depth when the mapping changes in the middle of an execution.
struct FastStackAccess {
    /// `stack_check` is `origin - r10` in the low mode: the guest address of the start of the
    /// stack region, as `sign(off - (start - r10)) = 0` exactly if `r10 + off >= start`.
    origin: u64,
    /// `r10` is in the high mode if `origin - r10 <= neg_switch`, comparing as signed: minus the
    /// lowest offset of `r10` into the stack region in the high mode.
    neg_switch: u64,
    /// `stack_check` is `origin - r10 - k` in the high mode: with `lim` being the length of the
    /// stack region minus 7, `k = 2^63 - lim`, as `sign(off + (r10 - start) + k) = 0` exactly if
    /// `r10 + off - start < lim`.
    k: u64,
    /// The host address of the start of the stack region minus its guest address.
    host_delta: u64,
}

impl FastStackAccess {
    /// For when the stack region is not suitable for this scheme: `stack_check` keeps
    /// `sign(off - stack_check) = 1` for every access at every call depth, so that all of them
    /// take the slow path.
    ///
    /// `r10` is `frame_ptr_entry` plus at most `frame_ptr_span <= 2^63 - 2 * STACK_ACCESS_REACH`
    /// (asserted by `enter`), so `off - stack_check = off + (r10 - frame_ptr_entry) + 2^63 +
    /// STACK_ACCESS_REACH` stays within `2^63..2^64`. The low mode is never left: either
    /// `origin - r10` is above `i64::MIN`, or `k = 0` makes the high mode the same.
    fn disabled(frame_ptr_entry: u64, key: u64) -> Self {
        Self {
            origin: frame_ptr_entry
                .wrapping_sub(1 << 63)
                .wrapping_sub(STACK_ACCESS_REACH)
                .wrapping_add(key),
            neg_switch: i64::MIN as u64,
            k: 0,
            host_delta: 0,
        }
    }

    /// For the writable region of `len` bytes at the host address `host` which starts at the guest
    /// address [`ebpf::MM_STACK_START`] (as described by
    /// [`MemoryMapping::direct_access_region`]), given the range of `r10` over all call depths.
    fn new(host: u64, len: u64, frame_ptr_entry: u64, frame_ptr_span: u64, key: u64) -> Self {
        let start = ebpf::MM_STACK_START;
        // `r10` must be in the stack region at every call depth, as only then one of the two
        // modes applies to it. With that, the offset of `r10` into the region is at most `len`,
        // and `switch >= STACK_ACCESS_REACH`. The upper bound of `len` keeps the comparison with
        // `neg_switch` from overflowing.
        let deepest = frame_ptr_entry.checked_add(frame_ptr_span);
        if frame_ptr_span == FRAME_PTR_UNMANAGED
            || !(2 * STACK_ACCESS_REACH + 7..1 << 62).contains(&len)
            || frame_ptr_entry < start
            || deepest.is_none_or(|deepest| deepest.wrapping_sub(start) > len)
        {
            return Self::disabled(frame_ptr_entry, key);
        }
        let lim = len.wrapping_sub(7);
        let switch = lim.wrapping_sub(STACK_ACCESS_REACH).wrapping_add(1);
        Self {
            origin: start.wrapping_add(key),
            neg_switch: switch.wrapping_neg().wrapping_add(key),
            k: (1u64 << 63).wrapping_sub(lim),
            host_delta: host.wrapping_sub(start).wrapping_sub(key),
        }
    }

    /// [`Frame::stack_check`] for the frame pointer `r10`.
    ///
    /// Keep in sync with [`recompute_stack_check`], which is how the generated code does this
    /// after it has moved `r10`.
    fn check(&self, r10: u64) -> u64 {
        let low = self.origin.wrapping_sub(r10);
        if low as i64 <= self.neg_switch as i64 {
            low.wrapping_sub(self.k)
        } else {
            low
        }
    }
}

impl Frame {
    /// Bring what the frame caches about `memory` (the mapping at [`Self::memory`]) up to date,
    /// with `r10` being the current frame pointer.
    ///
    /// The inline memory accesses of the generated code rely on this cache alone, so this must run
    /// before any of them does whenever the mapping may have changed. Only what the generated code
    /// calls out to can change it (the syscalls and the access violation handler); the supporting
    /// code calls [`refresh_memory_cache`] after each of them returns with a new
    /// [`MemoryMapping::generation`].
    fn cache_memory(&mut self, memory: &MemoryMapping, r10: u64) {
        self.memory_generation = memory.generation();
        // The regions are only described if every access the inline checks accept is one that
        // `MemoryMapping::map_fast` would resolve to the same host memory, for loads and stores
        // alike. Otherwise their length is 0.
        let (stack_host, stack_len) =
            memory.direct_access_region(ebpf::MM_STACK_START, &mut self.stack_region_hint);
        let (heap_host, heap_len) =
            memory.direct_access_region(ebpf::MM_HEAP_START, &mut self.heap_region_hint);

        let key = self.mem_offset_key;
        let stack = FastStackAccess::new(
            stack_host,
            stack_len,
            self.frame_ptr_entry,
            self.frame_ptr_span,
            key,
        );
        self.stack_check_origin = stack.origin;
        self.stack_check_neg_switch = stack.neg_switch;
        self.stack_check_k = stack.k;
        self.stack_host_delta = stack.host_delta;
        self.stack_check = stack.check(r10);

        // An access of up to 8 bytes at an offset below `len - 7` is within the region. That
        // leaves the narrower accesses to the last 7 bytes to the slow path, in exchange for one
        // limit for all the access sizes.
        self.stack_start = ebpf::MM_STACK_START.wrapping_add(key);
        self.stack_limit = stack_len.saturating_sub(7);
        self.stack_host = stack_host;
        self.heap_delta = ebpf::MM_HEAP_START.wrapping_sub(ebpf::MM_STACK_START);
        self.heap_limit = heap_len.saturating_sub(7);
        self.heap_host_delta = heap_host.wrapping_sub(stack_host);
    }
}

host_abi! {
    /// [`Frame::cache_memory`] for the supporting code, which calls this once it has seen the
    /// [`MemoryMapping::generation`] differ from [`Frame::memory_generation`].
    pub(super) fn refresh_memory_cache(frame: &mut Frame, r10: u64) {
        // SAFETY: `memory` is the mapping of the VM that `enter` is running, which outlives the
        // execution. The generated code calls this in between its own accesses to the mapping,
        // when no other reference to it is live.
        let memory = unsafe { &*frame.memory };
        frame.cache_memory(memory, r10);
    }
}

/// The displacement [`Frame`]'s `field` from `rbp` base.
///
/// This will verify that the optimal type for displacement is used and that the displacement fits
/// into the selected type. If fields were to be reordered such that any of the displacements would
/// become invalid the compilation will fail.
///
/// # Examples
///
/// ```ignore
/// x64asm!(out
///     ; mov rax, [ BYTE frame_disp!(exit) + rbp ]
///     ; mov rax, [ frame_disp!(DWORD vm) + rbp ]
/// )
/// ```
macro_rules! frame_disp {
    ($field:ident) => {
        const {
            use $crate::codegen::x64::entry::Frame;
            let displacement = (std::mem::offset_of!(Frame, $field) as isize)
                .wrapping_sub(std::mem::size_of::<Frame>() as isize);
            assert!(
                displacement >= i8::MIN as isize,
                "the frame field is out of reach of a byte displacement"
            );
            displacement as i8
        }
    };
    (DWORD $field:ident) => {
        const {
            use $crate::codegen::x64::entry::Frame;
            let displacement = (std::mem::offset_of!(Frame, $field) as isize)
                .wrapping_sub(std::mem::size_of::<Frame>() as isize);
            assert!(
                displacement < i8::MIN as isize,
                "the frame field is within reach of a byte displacement, use `frame_disp!(field)`"
            );
            assert!(displacement >= i32::MIN as isize);
            displacement as i32
        }
    };
}
pub(super) use frame_disp;

/// The state of an execution.
///
/// [`SupportingCode::entry_point`] copies it right below its frame pointer.
///
/// These fields can be referred at any time in guest code with `[BYTE frame_disp!(field) + rbp]` or
/// `[frame_disp!(DWORD field) + rbp]` depending on the field offset.
#[repr(C, align(16))]
pub(super) struct Frame {
    /// The [`EbpfVm`].
    pub(super) vm: *mut u8,
    /// An inline copy of [`EbpfVm::memory_mapping`].
    ///
    /// This allows memory operations reference this field directly without having to suffer a
    /// dependent-load through the `vm` field.
    pub(super) memory: *mut MemoryMapping,
    /// The [`MemoryMapping::generation`] that the fields describing the regions of `memory` are
    /// valid for, see [`Frame::cache_memory`].
    pub(super) memory_generation: u64,
    /// Where [`MemoryMapping::direct_access_region`] found the stack region the last time.
    stack_region_hint: usize,
    /// Likewise for the heap region.
    heap_region_hint: usize,
    /// `r10` at the call depth the execution started at.
    frame_ptr_entry: u64,
    /// How far above `frame_ptr_entry` the deepest call can move `r10`, or
    /// [`FRAME_PTR_UNMANAGED`].
    frame_ptr_span: u64,
    pub(super) text_section: *const u8,
    /// Length of `text_section` in bytes.
    pub(super) text_section_len: u64,
    /// Translates host addresses within `text_section` to VM addresses.
    pub(super) text_section_host_to_vm: u64,
    /// For the JIT output: offset in `jit_text_section` of the machine code for each instruction
    /// of `text_section`. Null for the interpreter.
    pub(super) jit_pc_section: *const u32,
    /// Code being executed. For JIT the generated machine code, for interpreter the steps base.
    pub(super) code: *const u8,
    /// The [`SyscallTable`](crate::codegen::SyscallTable) of the loader.
    pub(super) syscalls: *const u64,
    /// See [`host::invoke_builtin`]. Unused where the built-in functions are called directly.
    pub(super) invoke_builtin: *const u8,
    /// See [`host::MemoryFunctions`].
    pub(super) memory_functions: *const u8,
    /// The `FunctionRegistry<usize>` of the executable.
    pub(super) function_registry: *const u8,
    /// What the code being executed has added to the offsets of its loads and stores, see
    /// `TemplateRelocationKind::MemOffset`. The fields that those offsets are checked against or
    /// added to (`stack_check`, `stack_host_delta` and `stack_start`) make up for it.
    mem_offset_key: u64,
    /// An internal call fails with `CallDepthExceeded` unless the stack pointer in the supporting
    /// code is above this, see [`CALL_STACK`]. This is the same depth as `inline_call_limit`,
    /// for the stack pointer of the supporting code.
    pub(super) call_depth_limit: u64,

    // The fields from here on are within reach of a byte displacement, which the instruction
    // templates depend on for their size. There is no room for more of them (`frame_disp!`
    // fails to compile when a field gets pushed out of reach).
    /// Where `terminate` jumps to. Set up by [`SupportingCode::entry_point`].
    pub(super) exit: *const u8,
    /// The address of the instruction following the target of the call (or the call just executed)
    /// in anticipation of possible invalid instruction exception.
    pub(super) next_insn: *const u8,
    /// The end of `text_section`.
    pub(super) text_section_limit: *const u8,
    /// The inline internal calls of the JIT leave the call to the supporting code unless the stack
    /// pointer of the guest code is above this, see [`CALL_STACK`]. That is for the calls beyond
    /// the depth limit, to fail with `CallDepthExceeded`.
    pub(super) inline_call_limit: u64,
    /// How much a call moves the frame pointer by.
    pub(super) stack_frame_bump: u64,
    /// See [`FastStackAccess::origin`].
    pub(super) stack_check_origin: u64,
    /// See [`FastStackAccess::neg_switch`].
    pub(super) stack_check_neg_switch: u64,
    /// See [`FastStackAccess::k`].
    pub(super) stack_check_k: u64,
    /// An access of up to 8 bytes at `r10 + off` is done directly at
    /// `stack_host_delta + r10 + off` if `off - stack_check` is below `2^63`, with `off`
    /// including `mem_offset_key`. Follows `r10`, see [`FastStackAccess`] and
    /// [`recompute_stack_check`].
    pub(super) stack_check: u64,
    /// See [`FastStackAccess::host_delta`].
    pub(super) stack_host_delta: u64,
    /// The guest address of the start of the stack region, plus `mem_offset_key`.
    ///
    /// This and the fields below are for the inline accesses through any register: an access of
    /// up to 8 bytes at the guest address `addr` is done directly at `stack_host + (addr -
    /// stack_start)` if `addr - stack_start < stack_limit`, or else at `stack_host +
    /// heap_host_delta + (addr - stack_start - heap_delta)` if `addr - stack_start - heap_delta <
    /// heap_limit`, with `addr` including `mem_offset_key`. See [`Frame::cache_memory`].
    pub(super) stack_start: u64,
    /// The length of the stack region minus 7, or 0 if it cannot be accessed directly.
    pub(super) stack_limit: u64,
    /// The host address of the start of the stack region.
    pub(super) stack_host: u64,
    /// The guest address of the start of the heap region minus `stack_start`.
    pub(super) heap_delta: u64,
    /// The length of the heap region minus 7, or 0 if it cannot be accessed directly.
    pub(super) heap_limit: u64,
    /// The host address of the start of the heap region minus `stack_host`.
    pub(super) heap_host_delta: u64,
}

// `entry_point` copies the frame in 8 byte words, and the byte displacements of `frame_disp!`
// reach the last 128 bytes of it, all of which are taken.
const _: () = assert!(
    std::mem::size_of::<Frame>().is_multiple_of(16)
        && std::mem::offset_of!(Frame, exit).wrapping_add(128) == std::mem::size_of::<Frame>()
        && std::mem::offset_of!(Frame, heap_host_delta).wrapping_add(8)
            == std::mem::size_of::<Frame>()
);

/// THE per-call bookkeeping of the fast stack accesses: set [`Frame::stack_check`] for the frame
/// pointer in `r10`.
///
/// This is the only code that the generated code has for it. Everything that moves `r10` on
/// behalf of the program runs it right after: an internal call once it has set up the frame
/// pointer of the callee and again once it has restored that of the caller, both in
/// `SupportingCode::internal_call` and in the inline internal calls of the JIT (`insn::
/// enter_stack_frame` and `insn::leave_stack_frame`). Nothing is saved across a call and nothing
/// is adjusted incrementally, so the result only depends on `r10` and on the description of the
/// stack region in the frame, which `Frame::cache_memory` may replace at any call depth in the
/// middle of an execution (it computes `stack_check` for the current `r10` itself, with
/// [`FastStackAccess::check`], which this must be kept in sync with).
///
/// `$out` is the supporting code or a `Generator`. Clobbers the register `$scratch` and the
/// flags.
macro_rules! recompute_stack_check {
    ($out:expr, $scratch:expr) => {{
        let low_mode = $out.new_dynamic_label();
        let scratch: u8 = $scratch;
        x64asm!($out
            ; mov Rq(scratch), [BYTE frame_disp!(stack_check_origin) + rbp]
            ; sub Rq(scratch), R10
            ; cmp Rq(scratch), [BYTE frame_disp!(stack_check_neg_switch) + rbp]
            ; jg BYTE =>low_mode
            ; sub Rq(scratch), [BYTE frame_disp!(stack_check_k) + rbp]
            ; =>low_mode
            ; mov [BYTE frame_disp!(stack_check) + rbp], Rq(scratch)
        );
    }};
}
pub(super) use recompute_stack_check;

/// How much of the host stack every level of internal calls takes, between the guest code of the
/// caller and that of the callee.
///
/// The depth of the calls is not counted. As every way of calling a BPF function takes exactly
/// this much stack, the stack pointer tells the depth instead, and the limits on the depth are
/// addresses to compare it to: [`Frame::inline_call_limit`] and [`Frame::call_depth_limit`].
///
/// That is 10 slots: `RINSN` and the return address of `invoke_support`, then the 7 slots and
/// the return address of `SupportingCode::internal_call`; or the 9 slots and the return address
/// of `jit_internal_call`. None of them holds anything about the fast stack accesses, see
/// [`recompute_stack_check`].
pub(super) const CALL_STACK: u64 = 80;

/// How much of the host stack `invoke_support` takes: `RINSN` and the return address. The stack
/// pointer that the supporting code compares to [`Frame::call_depth_limit`] is this much below
/// the one of the guest code.
const SUPPORT_STACK: u64 = 16;

/// The guest-side part of starting the execution of the guest code.
///
/// The supporting function generated here (see [`SupportingCode`]) is called by [`enter`].
pub(super) fn entry_point(out: &mut Asm, base: u32) -> u32 {
    // Expects `rsi` to point at the `Frame`, `RINSN` and `RMETER` to be initialized to their
    // namesakes, and `rcx` to the machine code (jitted or interpreter step) for the first BPF
    // instruction to execute.
    let start = address(out, base, true);
    let after_dispatch = out.new_dynamic_label();
    let frame_size = i32::try_from(std::mem::size_of::<Frame>()).unwrap();
    x64asm!(out
        ; push rbp
        ; mov rbp, rsp
        ; sub rsp, frame_size
        ; push rcx
        ; lea rdi, [rbp + frame_size.wrapping_neg()]
        ; mov ecx, frame_size / 8
        ; rep movsq // SYSV ABI: The direction flag is clear on function entry.
        // `exit` jumps to `after_dispatch` from whatever depth of internal calls it's at.
        ; lea rdi, [ => after_dispatch ]
        ; mov [BYTE frame_disp!(exit) + rbp], rdi
        // The limits of the calls are offsets below `rbp` up to here, see `enter`. One that is out
        // of the address space is no limit at all. `rep movsq` left zero in `rcx`.
        ; mov rdi, rbp
        ; sub rdi, [BYTE frame_disp!(inline_call_limit) + rbp]
        ; cmovb rdi, rcx
        ; mov [BYTE frame_disp!(inline_call_limit) + rbp], rdi
        ; mov rdi, rbp
        ; sub rdi, [DWORD frame_disp!(DWORD call_depth_limit) + rbp]
        ; cmovb rdi, rcx
        ; mov [DWORD frame_disp!(DWORD call_depth_limit) + rbp], rdi
        ; mov rcx, [DWORD frame_disp!(DWORD vm) + rbp]
        ;; for reg in Reg::ALL { load_bpf_register(out, reg) }
        // Faster to pop+call than call a stack slot.
        ; pop rcx
        ; call rcx
        // `terminate` and exit leave the exit code in `al`, the address of the instruction
        // following the last one executed in `RTEMP`, and r0 is in `rsi`.
        ;=>after_dispatch
        ; leave
        ; ret
    );

    start
}
