//! The helpers for `CALL_IMM` and `CALL_REG`: internal calls of BPF functions and syscalls.

use super::*;
use crate::codegen::SyscallTable;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Callee {
    /// Absolute address, not yet known to be within the text section.
    AbsoluteAddress,
    /// The relative offset in the text section, known to be within it.
    CheckedOffset,
}

impl SupportingCode {
    /// Call the BPF function given in `rax`.
    ///
    /// The meter must have been validated already.
    fn internal_call(out: &mut Asm, callee: Callee) {
        let [outside, too_deep, interpreted, resolved] =
            std::array::from_fn(|_| out.new_dynamic_label());
        let insn_mask = (ebpf::INSN_SIZE as i8).checked_neg().unwrap();
        x64asm!(out
            // The stack pointer tells the depth of the calls, see `entry::CALL_STACK`.
            ; cmp rsp, [DWORD frame_disp!(DWORD call_depth_limit) + rbp]
            ; jbe =>too_deep
        );
        if callee == Callee::AbsoluteAddress {
            x64asm!(out
                ; sub rax, [DWORD frame_disp!(DWORD text_section) + rbp]
                ; cmp rax, [DWORD frame_disp!(DWORD text_section_len) + rbp]
                ; jae =>outside
                ; and rax, BYTE insn_mask
            );
        }
        x64asm!(out
            // For converting the meter back once the callee returns.
            ; push RTEMP
            ; mov RTEMP, rax
            ; add rax, [DWORD frame_disp!(DWORD text_section) + rbp]
            // Meter adjustments mirror the logic of the taken branch instruction.
            ; add RMETER, rax
            ; sub RMETER, [rsp]
            ; cmp QWORD [DWORD frame_disp!(DWORD jit_pc_section) + rbp], 0
            ; je =>interpreted

            ; shr RTEMP, 1
            ; add RTEMP, [DWORD frame_disp!(DWORD jit_pc_section) + rbp]
            ; mov WTEMP, [RTEMP]
            ; add RTEMP, [DWORD frame_disp!(DWORD code) + rbp]
            ; add rax, BYTE ebpf::INSN_SIZE as i8
            ; mov [BYTE frame_disp!(next_insn) + rbp], rax
            ; mov RINSN, [rsp + 16]
            ; jmp =>resolved

            ; =>interpreted
            ; movzx RTEMP, WORD [rax]
            ; shl RTEMP, InterpreterGenerator::STEP_SIZE_LOG2 as i8
            ; add RTEMP, [DWORD frame_disp!(DWORD code) + rbp]
            ; add RINSN, BYTE ebpf::INSN_SIZE as i8

            ; =>resolved
            ; push R6
            ; push R7
            ; push R8
            ; push R9
            // Depending on sBPF version, `r10` can be managed by the runtime or by the guest code.
            // This code currently handles both variants at the same time, but could be split out
            // into separate implementations as a minor optimization.
            ; push R10
            // The slot keeps the stack aligned and completes the `entry::CALL_STACK` that every
            // level of calls takes, and `rax` makes room for a scratch register.
            ; push rax
            ; add R10, [BYTE frame_disp!(stack_frame_bump) + rbp]
            // PER-CALL STACK BOOKKEEPING, entering the callee: `stack_check` follows `r10`. It
            // is recomputed rather than saved across the call, as the memory mapping may change
            // during the call. The inline internal calls of the JIT do the same in
            // `insn::enter_stack_frame` and `insn::leave_stack_frame`.
            ;; entry::recompute_stack_check!(out, RAX)
            ; mov rax, [rsp]

            ;; debug_assert_bpf_call_stack_alignment(out)
            ; call RTEMP
            ; pop RTEMP
            ; pop R10
            // PER-CALL STACK BOOKKEEPING, back in the caller.
            ;; entry::recompute_stack_check!(out, RTEMP)
            ; pop R9
            ; pop R8
            ; pop R7
            ; pop R6
            ; pop RTEMP
            // `EXIT` left the remaining budget in `RMETER`, convert back to the instruction
            // limit.
            ; add RMETER, RTEMP
            ; ret

            ; =>outside
            ;; terminate(out, SIG_CALL_OUTSIDE_TEXT_SEGMENT)

            ; =>too_deep
            ;; terminate(out, SIG_CALL_DEPTH_EXCEEDED)
        );
    }

    pub(super) fn call_imm(out: &mut Asm, base: u32) -> u32 {
        let start = address(out, base, true);
        let invalid = out.new_dynamic_label();
        validate_meter(out);
        x64asm!(out
            ; movsxd rax, DWORD [RTEMP - 4]
            ; lea rax, [RTEMP + rax * 8]
            ; sub rax, [DWORD frame_disp!(DWORD text_section) + rbp]
            ; cmp rax, [DWORD frame_disp!(DWORD text_section_len) + rbp]
            ; jae =>invalid
            ;; Self::internal_call(out, Callee::CheckedOffset)

            ; =>invalid
            ;; terminate(out, SIG_INVALID_INSN)
        );
        start
    }

    pub(super) fn callx(out: &mut Asm, base: u32) -> (u32, [u32; Reg::COUNT]) {
        const STUB_SIZE: usize = 8;
        let common = out.new_dynamic_label();
        let stubs = address(out, base, true);
        let mut callx = [0; Reg::COUNT];
        for reg in Reg::ALL {
            callx[usize::from(reg.0)] = address(out, base, false);
            let stub_start = out.offset().0;
            x64asm!(out
                ; mov rax, Rq(reg)
                ; jmp =>common
                ; .align STUB_SIZE
            );
            assert_eq!(out.offset().0.checked_sub(stub_start).unwrap(), STUB_SIZE);
        }
        x64asm!(out
            ; =>common
            ;; validate_meter(out)
            ; sub rax, [DWORD frame_disp!(DWORD text_section_host_to_vm) + rbp]
            ;; Self::internal_call(out, Callee::AbsoluteAddress)
        );

        // v0 and v1 store the register in the immediate field.
        // We have to do a table dispatch based on the register number.
        let v0v1_callx = address(out, base, true);
        let invalid = out.new_dynamic_label();
        let stubs = i32::try_from(stubs as usize).expect("supports in the first 2 GiB");
        let last_register = (GPREG_MAP.len() as i32).checked_sub(1).unwrap();
        x64asm!(out
            ; mov eax, [RTEMP - 4]
            ; cmp eax, last_register
            ; ja =>invalid
            // Scale part of SIB has to be a literal. Change both lines at the same time.
            ;; const { assert!(STUB_SIZE == 8) }
            ; lea rax, [ DWORD stubs + rax * 8 ]
            ; jmp rax

            ; =>invalid
            ;; validate_meter(out)
            ;; terminate(out, SIG_INVALID_INSN)
        );
        (v0v1_callx, callx)
    }

    pub(super) fn v0v1v2_call_imm(out: &mut Asm, base: u32) -> u32 {
        let start = address(out, base, true);
        let [not_syscall, unsupported] = [(); 2].map(|()| out.new_dynamic_label());
        x64asm!(out
            ;; validate_meter(out)
            // Syscalls take precedence over the functions of the program.
            ;; Self::lookup_syscall(out, not_syscall)
            ; jmp ->invoke_syscall

            ; =>not_syscall
            ;; spill_for_sysv64_call(out)
            ; mov rdi, [DWORD frame_disp!(DWORD function_registry) + rbp]
            ; mov esi, [RTEMP - 4]
            ; mov rax, QWORD host::resolve_internal_call as *const u8 as i64
            ;; debug_assert_sysv64_call_stack_alignment(out)
            ; call rax
            ; cmp dl, HostCallStatus::Ok as i8
            ;; reload_after_sysv64_call(out)
            ; jne =>unsupported
            ; shl rax, 3
            ; add rax, [DWORD frame_disp!(DWORD text_section) + rbp]
            ;; Self::internal_call(out, Callee::AbsoluteAddress)

            ; =>unsupported
            ;; terminate(out, SIG_INVALID_INSN)
        );
        start
    }

    /// Returns the values of the `syscall` and `jit_syscall` fields.
    pub(super) fn syscall(out: &mut Asm, base: u32) -> (u32, u32) {
        let syscall = address(out, base, true);
        let not_syscall = out.new_dynamic_label();
        x64asm!(out
            ;; validate_meter(out)
            ;; Self::lookup_syscall(out, not_syscall)
            ; jmp ->invoke_syscall
        );

        let jit_syscall = address(out, base, true);
        x64asm!(out
            ;; validate_meter(out)
            // No offset is 0, as the table starts with its header.
            ; test eax, eax
            ; jz =>not_syscall
            ; add rax, [DWORD frame_disp!(DWORD syscalls) + rbp]
            // What `lookup_syscall` leaves behind.
            ; push RTEMP
            ; sub RMETER, RTEMP
            ; push QWORD [rax]
            ;; Self::invoke_syscall(out)

            ; =>not_syscall
            ;; terminate(out, SIG_INVALID_INSN)
        );

        let jit_syscall_pointer = address(out, base, true);
        x64asm!(out; .u64 u64::from(jit_syscall));
        (syscall, jit_syscall_pointer)
    }

    /// Look up the key of the `CALL_IMM` preceding `RTEMP` in the [`SyscallTable`] of the loader.
    ///
    /// If it is the key of a syscall, falls through in the state that [`Self::invoke_syscall`]
    /// expects. Otherwise continues at `not_syscall`, having clobbered nothing but `rax` and the
    /// flags.
    fn lookup_syscall(out: &mut Asm, not_syscall: DynamicLabel) {
        let multiplier = i8::try_from(SyscallTable::MULTIPLIER_OFFSET).unwrap();
        let mask = i8::try_from(SyscallTable::MASK_OFFSET).unwrap();
        let slots = i8::try_from(SyscallTable::SLOTS_OFFSET).unwrap();
        let function = i8::try_from(SyscallTable::SLOT_FUNCTION_OFFSET).unwrap();
        let found = out.new_dynamic_label();
        x64asm!(out
            // The only register to spare is `rax`. `RTEMP` makes room for a second one, once
            // everything else that needs it is done.
            ; push RTEMP
            ; mov eax, [RTEMP - 4]
            ; sub RMETER, RTEMP
            ;; const { assert!(RTEMP == RCX) }
            ; mov rcx, [DWORD frame_disp!(DWORD syscalls) + rbp]
            // See `SyscallTable::hash`.
            ; imul rax, [BYTE rcx + multiplier]
            ; shr rax, 32
            ; and rax, [BYTE rcx + mask]
            ; lea rax, [BYTE rcx + rax + slots]
            // The slot holds the key zero-extended to 64 bits if (and only if) it is registered.
            ; mov rcx, [rsp]
            ; mov ecx, [rcx - 4]
            ; cmp [rax], rcx
            ; je =>found
            ; pop RTEMP
            ; add RMETER, RTEMP
            ; jmp =>not_syscall

            ; =>found
            ; push QWORD [BYTE rax + function]
        );
    }

    /// Call a built-in function with the BPF registers r1 to r5 as its arguments and return its
    /// result in r0, or terminate if it fails.
    ///
    /// Expects on the stack, past the return address of the support, the address of the next BPF
    /// instruction and on top of it the function (a `BuiltinFunction<C>`), which keeps the stack
    /// aligned for the call, and in `RMETER` the distance from that instruction to the (validated)
    /// meter. `RTEMP` is free.
    ///
    /// What the function gets to see is what `Interpreter::dispatch_syscall` shows it:
    ///
    /// - r0 to r5 are in `vm.registers`.
    /// - `vm.due_insn_count` is the part of the budget used up since
    ///   `vm.previous_instruction_meter` was last updated. `EncryptedHostAddressToEbpfVm::with_vm`
    ///   consumes it from the context object and updates `vm.previous_instruction_meter` with what
    ///   remains after the function has run.
    ///
    /// The function may change anything it can reach through the VM and the context object,
    /// including the memory mapping, so nothing derived from those is kept across the call: the
    /// meter is converted back from `vm.previous_instruction_meter` whether the function failed
    /// or not, and r1 to r5 are reloaded from `vm.registers`. The only things kept in host
    /// registers are r6 to r10 and the frame pointer, which the function has no access to.
    fn invoke_syscall(out: &mut Asm) {
        let failed = out.new_dynamic_label();
        let previous_meter = i32::try_from(host::PREVIOUS_INSTRUCTION_METER).unwrap();
        let due_insn_count = i32::try_from(host::DUE_INSN_COUNT).unwrap();
        let program_result = i32::try_from(host::PROGRAM_RESULT).unwrap();
        let ok_value = i32::try_from(host::PROGRAM_RESULT_OK_VALUE).unwrap();
        let encryption_key = crate::vm::get_runtime_environment_key();
        // Both `BuiltinFunction` (see `host::DIRECT_BUILTIN_CALLS`) and `host::invoke_builtin`
        // take these in the first six argument registers.
        const { assert!(BPF_SYSV64_CLOBBERED == reg_mask(&[RSI, RDI, R8, R9, R10, R11])) };
        x64asm!(out
            ; ->invoke_syscall:
            ; mov rax, [DWORD frame_disp!(DWORD vm) + rbp]
            // Every BPF register that the call clobbers. The function does not get to see the
            // rest of them.
            ;; for reg in Reg::ALL {
                if is_clobbered_by_sysv64(reg) {
                    store_bpf_register(out, reg);
                }
            }
            // vm.due_insn_count = vm.previous_instruction_meter.saturating_sub(remaining)
            ; shr RMETER, 3
            ; xor ecx, ecx
            ; mov rsi, [rax + previous_meter]
            ; sub rsi, RMETER
            ; cmovb rsi, rcx
            ; mov [rax + due_insn_count], rsi
            // The arguments: the encrypted address of the VM, then r1 to r5. The meter and the
            // temporary are done with.
            ;; const { assert!(RMETER == RDX && RTEMP == RCX) }
            ; mov rsi, R1
            ; mov rdx, R2
            ; mov rcx, R3
            ; mov r8, R4
            ; mov r9, R5
            ; lea rdi, [rax + encryption_key]
            ;; debug_assert_sysv64_call_stack_alignment(out)
            ;; if host::DIRECT_BUILTIN_CALLS {
                x64asm!(out; call QWORD [rsp]);
            } else {
                // The function on top of the stack is the seventh argument.
                x64asm!(out; call QWORD [DWORD frame_disp!(DWORD invoke_builtin) + rbp]);
            }
            // POST-SYSCALL REVALIDATION POINT: the function has just returned, and nothing has
            // been read back yet. Whatever is derived from state that a syscall can change (such
            // as the memory mapping) has to be revalidated here.
            //
            // The description of the memory mapping in the frame is: the stack is still aligned
            // as it was for the call above, `r10` is the frame pointer of the current call depth
            // (the function cannot reach it) and nothing else is live in the registers that
            // `refresh_memory` clobbers.
            ; call ->refresh_memory
            ; mov rcx, [DWORD frame_disp!(DWORD vm) + rbp]
            // r1 to r5 are taken back from where the function saw them. r0 is the result.
            ;; for reg in Reg::ALL {
                if is_clobbered_by_sysv64(reg) && reg != Reg(0) {
                    load_bpf_register(out, reg);
                }
            }
            ; mov rax, rcx
            // The function, then the next instruction.
            ; pop RTEMP
            ; pop RTEMP
            // The function consumed from the budget, whether it failed or not.
            ; mov RMETER, [rax + previous_meter]
            ; lea RMETER, [RTEMP + RMETER * 8]
            ; cmp QWORD [rax + program_result], 0
            ; jne =>failed
            ; mov R0, [rax + ok_value]
            ;; store_bpf_register(out, Reg(0))
            ; ret

            ; =>failed
            ;; terminate(out, SIG_PROGRAM_RESULT)
        );
    }
}
