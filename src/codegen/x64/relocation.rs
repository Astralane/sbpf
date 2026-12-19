//! Relocations within the JIT templates.

use super::{IslandEntry, Relocation};
use crate::codegen::generate::PatchFields;
use crate::codegen::templates::{internal_call_target, Instantiation, PADDING_DUE};
use crate::ebpf;
use dynasmrt::relocations::{Relocation as _, RelocationKind};
use std::convert::TryFrom;

/// Every template reserves this many relocations, so keep it at the maximum that any template
/// needs (`templates_fit_max_relocations` checks both directions).
pub(in crate::codegen) const MAX_RELOCATIONS: usize = if cfg!(feature = "tracer") { 5 } else { 4 };

/// The longest template is the head of an inline internal call (`insn::jit_internal_call`), by a
/// byte over the stores of an immediate (`insn::inline_access`). The `tracer` feature prepends a
/// call to every template. `templates_fit_max_size` checks that this is neither too little nor
/// more than the templates need.
pub(in crate::codegen) const MAX_JIT_TEMPLATE_SIZE: usize =
    if cfg!(feature = "tracer") { 96 } else { 80 };

#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub(in crate::codegen) enum TemplateRelocationKind {
    /// Offset from address in `RINSN` to the BPF instruction. Can be used to determine where the
    /// offset or immediate fields of the "current" BPF instruction are.
    InsnOffset,
    /// When BPF instruction represents a branch, and the branch is taken, the control flow has to
    /// transfer to the machine code representing the target BPF instruction's code. Offset to this
    /// machine code is what this relocation overwrites based on the BPF instruction being
    /// templated.
    TakenBranch,
    /// `call ->call_target`, the last instruction of the head of an inline internal call (see
    /// `jit_internal_call`): the machine code of the BPF instruction that the BPF instruction
    /// being templated calls.
    ///
    /// Also appends `AuxTemplate::InternalCallReturn` right after the call.
    CallTarget,
    /// The conditional jump in the head of an inline internal call that leaves the call to the
    /// supporting code. Made unconditional where the target of the call is not an instruction of
    /// the program, for the supporting code to fail on it. Applies to the opcode of the jump,
    /// which has a 8-bit displacement.
    CallGuard,
    /// `jmp ->sig_invalid_insn`.
    SigInvalidInsn,
    /// `jmp ->sig_meter_exceeded`.
    SigMeterExceeded,
    /// The offset field of a load or a store, sign extended, plus [`mem_offset_key`].
    ///
    /// The offsets are chosen by the program, so they do not make it into the machine code as
    /// they are. The code that uses the field makes up for the key with what it takes from the
    /// `Frame`, see `Frame::cache_memory`.
    MemOffset,
    /// Where in the `SyscallTable` of the loader the built-in function is that the `imm` of the
    /// BPF instruction is the key of, see `SyscallTable::function_offset`.
    SyscallFunction,
}

/// The key of [`TemplateRelocationKind::MemOffset`] for a program with the given
/// `JitProgram::random_key`.
pub(in crate::codegen) fn mem_offset_key(random_key: u32) -> u64 {
    // The offsets are within `i16`, and the key is below 2^28, so that the sum fits the field.
    u64::from(random_key)
}

/// A relocation that can only be resolved once the template is instantiated for a specific eBPF
/// instruction at a specific location: a 32-bit field in the template, which holds the addend, to
/// which the target of the relocation is added.
#[derive(Clone, Copy, Debug)]
pub(in crate::codegen) struct TemplateRelocation {
    /// Offset of the field within the template.
    field: u8,
    kind: TemplateRelocationKind,
}

impl TemplateRelocationKind {
    /// For a reference to the global label `name` in a template.
    pub(in crate::codegen) fn of_global(name: &str) -> Self {
        match name {
            "template_taken_branch" => Self::TakenBranch,
            "call_target" => Self::CallTarget,
            _ => match IslandEntry::of_global(name) {
                Some(IslandEntry::SigInvalidInsn) => Self::SigInvalidInsn,
                Some(IslandEntry::SigMeterExceeded) => Self::SigMeterExceeded,
                Some(IslandEntry::InvalidCallTarget) | None => {
                    panic!("global reference to an unknown symbol {}", name)
                }
            },
        }
    }
}

impl TemplateRelocation {
    /// Placeholder for unused entries.
    pub(in crate::codegen) const UNUSED: Self = Self {
        field: 0,
        kind: TemplateRelocationKind::InsnOffset,
    };

    /// `patch` is a relocation reported by `dynasm` at the end of `code`, the template generated so
    /// far.
    pub(in crate::codegen) fn new(
        kind: TemplateRelocationKind,
        patch: PatchFields<Relocation>,
        code: &mut [u8],
    ) -> Self {
        let location = code.len();
        if let TemplateRelocationKind::CallGuard = kind {
            // Not a field to add to: the opcode of a `jcc rel8`.
            let field = location
                .checked_sub(usize::from(patch.field_offset))
                .unwrap();
            assert!(
                patch.field_offset == 2 && matches!(code[field], JCC_REL8_FIRST..=JCC_REL8_LAST),
                "unsupported template relocation"
            );
            return Self {
                field: u8::try_from(field).unwrap(),
                kind,
            };
        }
        let relative = match kind {
            TemplateRelocationKind::TakenBranch
            | TemplateRelocationKind::CallTarget
            | TemplateRelocationKind::SigInvalidInsn
            | TemplateRelocationKind::SigMeterExceeded => true,
            TemplateRelocationKind::InsnOffset
            | TemplateRelocationKind::MemOffset
            | TemplateRelocationKind::SyscallFunction => false,
            TemplateRelocationKind::CallGuard => unreachable!(),
        };
        assert!(
            match patch.relocation.kind() {
                RelocationKind::Relative => relative,
                RelocationKind::Absolute => !relative,
                RelocationKind::RelToAbs | RelocationKind::AbsToRel => false,
            },
            "unsupported template relocation"
        );
        assert_eq!(
            patch.relocation.size(),
            4,
            "unsupported template relocation"
        );
        let reference = if relative {
            location.checked_sub(usize::from(patch.ref_offset)).unwrap()
        } else {
            0
        };
        let field = location
            .checked_sub(usize::from(patch.field_offset))
            .unwrap();
        // The template ends no earlier than `location`, so the field is within it. `apply` relies
        // on this.
        assert!(
            field.checked_add(4).unwrap() <= location,
            "unsupported template relocation"
        );
        let addend =
            i32::try_from(patch.target_offset.checked_sub(reference as isize).unwrap()).unwrap();
        code[field..field.wrapping_add(4)].copy_from_slice(&addend.to_le_bytes());
        Self {
            field: u8::try_from(field).unwrap(),
            kind,
        }
    }

    /// The length of the head of an inline internal call, if this is its `CallTarget`: the call
    /// is where the head ends.
    pub(in crate::codegen) fn call_head_len(&self) -> Option<usize> {
        matches!(self.kind, TemplateRelocationKind::CallTarget)
            .then(|| usize::from(self.field).wrapping_add(4))
    }

    /// `out` is where the template has been copied to, and `beyond` the output that follows it.
    #[inline(always)]
    pub(in crate::codegen) fn apply<const SIZE: usize>(
        &self,
        template: &[u8; SIZE],
        out: &mut [u8; SIZE],
        beyond: &mut [u8],
        at: &Instantiation,
    ) {
        // Computed in `i64` to avoid overflow concerns.
        let target = match self.kind {
            TemplateRelocationKind::InsnOffset => (at.pc as i64)
                .wrapping_mul(ebpf::INSN_SIZE as i64)
                .wrapping_sub(at.random_key as u64 as i64),
            TemplateRelocationKind::MemOffset => {
                i64::from(at.off).wrapping_add(mem_offset_key(at.random_key) as i64)
            }
            TemplateRelocationKind::TakenBranch => {
                // The verifier rejects invalid jump offsets, but checking them is cheap.
                let target = at
                    .pc
                    .checked_add_signed(isize::from(at.off).wrapping_add(1))
                    .and_then(|target_pc| at.pc_section.get(target_pc))
                    .copied()
                    .unwrap_or(at.island[IslandEntry::InvalidCallTarget as usize] as u32);
                i64::from(target & !PADDING_DUE).wrapping_sub(at.position as i64)
            }
            TemplateRelocationKind::CallTarget => {
                let head_len = self.call_head_len().unwrap();
                append(out, beyond, head_len, at.call_return);
                // `CallGuard` makes the call unreachable if it has no valid target.
                let target = internal_call_target(at.pc_section, at.pc, at.imm)
                    .unwrap_or(at.island[IslandEntry::InvalidCallTarget as usize] as u32);
                i64::from(target).wrapping_sub(at.position as i64)
            }
            TemplateRelocationKind::CallGuard => {
                if internal_call_target(at.pc_section, at.pc, at.imm).is_none() {
                    out[usize::from(self.field)] = JMP_REL8;
                }
                return;
            }
            TemplateRelocationKind::SigInvalidInsn => {
                (at.island[IslandEntry::SigInvalidInsn as usize] as i64)
                    .wrapping_sub(at.position as i64)
            }
            TemplateRelocationKind::SigMeterExceeded => {
                (at.island[IslandEntry::SigMeterExceeded as usize] as i64)
                    .wrapping_sub(at.position as i64)
            }
            TemplateRelocationKind::SyscallFunction => {
                i64::from(at.syscalls.function_offset(at.imm))
            }
        };
        add_to_field(template, out, usize::from(self.field), target);
    }
}

/// The opcodes of `jcc rel8`.
const JCC_REL8_FIRST: u8 = 0x70;
const JCC_REL8_LAST: u8 = 0x7f;

/// The opcode of `jmp rel8`.
const JMP_REL8: u8 = 0xeb;

/// Write `code` at `offset` of the output that starts with `out` and continues with `beyond`.
fn append<const SIZE: usize>(out: &mut [u8; SIZE], beyond: &mut [u8], offset: usize, code: &[u8]) {
    let out = &mut out[offset..];
    let (first, rest) = code.split_at(out.len().min(code.len()));
    out[..first.len()].copy_from_slice(first);
    beyond[..rest.len()].copy_from_slice(rest);
}

#[inline(always)]
fn add_to_field<const SIZE: usize>(
    template: &[u8; SIZE],
    out: &mut [u8; SIZE],
    field: usize,
    value: i64,
) {
    debug_assert!(field.wrapping_add(4) <= SIZE);
    unsafe {
        // SAFETY:
        //
        // Contract from `<*const u8>::add`: The offset in bytes, `count * size_of::<T>()`, computed
        // on mathematical integers (without "wrapping around"), must fit in an `isize`.
        //
        // Contract from `<*const u8>::add`: If the computed offset is non-zero, then `self` must be
        // derived from a pointer to some allocation, and the entire memory range between `self` and
        // the result must be in bounds of that allocation. In particular, this range must not "wrap
        // around" the edge of the address space.
        //
        // Contract from `<*const i32>::read_unaligned`: See `ptr::read_unaligned` for safety
        // concerns and examples.
        //
        // Contract from `ptr::read_unaligned`: `src` must be valid for reads.
        //
        // Contract from `ptr::read_unaligned`: `src` must point to a properly initialized value of
        // type `T`.
        //
        // Contract from `<*mut u8>::add`: The offset in bytes, `count * size_of::<T>()`, computed
        // on mathematical integers (without "wrapping around"), must fit in an `isize`.
        //
        // Contract from `<*mut u8>::add`: If the computed offset is non-zero, then `self` must be
        // derived from a pointer to some allocation, and the entire memory range between `self` and
        // the result must be in bounds of that allocation. In particular, this range must not "wrap
        // around" the edge of the address space.
        //
        // Contract from `<*mut i32>::write_unaligned`: See `ptr::write_unaligned` for safety
        // concerns and examples.
        //
        // Contract from `ptr::write_unaligned`: `dst` must be valid for writes.
        //
        // Evidence: `TemplateRelocation::new` asserts that a field ends within its template, so
        // `field + 4` is at most the length of the template. That is at most `SIZE`, so `field` is
        // an offset within the arrays `template` and `out`, which fits an `isize`, and the 4 bytes
        // at it are within either array. They are initialized bytes, and any 4 of them are a valid
        // `i32`. `out` is borrowed mutably, so writing to it is allowed.
        let addend = template.as_ptr().add(field).cast::<i32>().read_unaligned();
        debug_assert!(
            i32::try_from(i64::from(addend).wrapping_add(value)).is_ok(),
            "impossible relocation"
        );
        let field = out.as_mut_ptr().add(field).cast::<i32>();
        field.write_unaligned(addend.wrapping_add(value as i32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::generate::{jit_templates, TemplateOpcode};
    use crate::codegen::templates::AuxTemplate;
    use crate::elf::Executable;
    use crate::program::{BuiltinProgram, FunctionRegistry, SBPFVersion};
    use crate::static_analysis::DummyContextObject;
    use crate::vm::Config;
    use std::sync::Arc;

    #[test]
    fn inline_internal_calls() {
        const EXIT: [u8; 8] = [0x95, 0, 0, 0, 0, 0, 0, 0];
        const LDDW: [[u8; 8]; 2] = [[0x18, 0, 0, 0, 0, 0, 0, 0], [0; 8]];
        let call = |imm: i32| {
            let mut insn = [0x85, 0x10, 0, 0, 0, 0, 0, 0];
            insn[4..].copy_from_slice(&imm.to_le_bytes());
            insn
        };
        for &version in SBPFVersion::ALL {
            let templates = jit_templates(version);
            let head = TemplateOpcode::of(u64::from_le_bytes(call(0)));
            let layout = templates.insn_layout(head);
            let relocations =
                &templates.relocations[head.index()][..usize::from(layout.num_relocations)];
            let field = |kind: fn(&TemplateRelocationKind) -> bool| {
                let mut fields = relocations
                    .iter()
                    .filter(|relocation| kind(&relocation.kind));
                let field = fields
                    .next()
                    .map(|relocation| usize::from(relocation.field));
                assert!(fields.next().is_none());
                field
            };
            let guard = field(|kind| matches!(kind, TemplateRelocationKind::CallGuard));
            let call_field = field(|kind| matches!(kind, TemplateRelocationKind::CallTarget));
            // Only the versions with static syscalls know the targets of their calls.
            assert_eq!(guard.is_some(), version.static_syscalls());
            assert_eq!(call_field.is_some(), version.static_syscalls());
            let (Some(guard), Some(call_field)) = (guard, call_field) else {
                continue;
            };
            let return_layout = templates.aux_layout(AuxTemplate::InternalCallReturn);
            let call_return =
                &templates.code[AuxTemplate::InternalCallReturn.index()][..return_layout.len()];
            // The call ends the code of the head, and the layout accounts for what is appended.
            let head_len = call_field + 4;
            assert_eq!(layout.len(), head_len + call_return.len());
            assert!(head_len <= MAX_JIT_TEMPLATE_SIZE);

            // Calls, and the pc of the target for those that have an instruction of the program
            // for one.
            let calls = [
                (5, Some(6)),
                (5, None),
                (5, Some(8)),
                (-4, Some(0)),
                (-6, None),
                (3, None),
            ];
            let program: Vec<[u8; 8]> = calls
                .iter()
                .map(|&(imm, _)| call(imm))
                .chain([LDDW[0], LDDW[1], EXIT])
                .collect();
            let text = program.concat();
            let config = Config {
                enabled_sbpf_versions: version..=version,
                noop_instruction_rate: 0,
                ..Config::default()
            };
            let executable = Executable::<DummyContextObject>::from_text_bytes(
                &text,
                Arc::new(BuiltinProgram::new_loader(config)),
                version,
                FunctionRegistry::default(),
            )
            .unwrap();
            let compiled = templates.compile(&executable).unwrap();
            let (pc_section, code) = (compiled.pc_section(), compiled.text_section());
            let jcc = templates.code[head.index()][guard];
            assert!(matches!(jcc, JCC_REL8_FIRST..=JCC_REL8_LAST));
            for (pc, (_, target_pc)) in calls.iter().enumerate() {
                let start = pc_section[pc] as usize;
                let expected_guard = if target_pc.is_some() { jcc } else { JMP_REL8 };
                assert_eq!(code[start + guard], expected_guard, "{pc}");
                let appended = &code[start + head_len..][..call_return.len()];
                assert_eq!(appended, call_return, "{pc}");
                assert_eq!(pc_section[pc + 1] as usize, start + layout.len(), "{pc}");
                if let Some(target_pc) = *target_pc {
                    let mut displacement = [0; 4];
                    displacement.copy_from_slice(&code[start + call_field..][..4]);
                    let displacement = i32::from_le_bytes(displacement) as isize;
                    assert_eq!(
                        (start + head_len).wrapping_add_signed(displacement),
                        pc_section[target_pc] as usize,
                        "{pc}"
                    );
                }
            }
        }
    }
}
