//! Assembling the JIT output out of the machine code templates.

use super::arch::{self, TemplateRelocation, MAX_RELOCATIONS};
use super::generate::TemplateOpcode;
use super::syscall_table::SyscallTable;
use crate::ebpf;
use crate::elf::Executable;
use crate::error::EbpfError;
use crate::program::{JitProgram, UnsealedJitProgram};
use crate::vm::ContextObject;
use rand::rngs::SmallRng;
use rand::{thread_rng, Rng, RngCore, SeedableRng};
use std::convert::TryInto;

/// Where a template is instantiated, for [`arch::TemplateRelocation::apply`].
pub(super) struct Instantiation<'a> {
    /// The mapping of offsets from BPF instructions to their machine code.
    pub(super) pc_section: &'a [u32],
    /// The offsets of the entries of the latest island.
    pub(super) island: arch::IslandEntries,
    /// The offset in the output this template is at.
    pub(super) position: usize,
    /// BPF instruction index.
    pub(super) pc: usize,
    /// The `off` field of the instruction.
    pub(super) off: i16,
    /// The `imm` field of the instruction.
    pub(super) imm: u32,
    /// The syscalls of the loader that the program is compiled for.
    pub(super) syscalls: &'a SyscallTable,
    /// The machine code of [`AuxTemplate::InternalCallReturn`].
    pub(super) call_return: &'a [u8],
    /// See [`JitProgram::random_key`].
    pub(super) random_key: u32,
}

/// What the first pass of [`JitTemplates::compile`] needs to know about a template.
#[derive(Clone, Copy, Debug)]
pub(super) struct TemplateLayout {
    /// How much machine code instantiating the template makes.
    ///
    /// That is the length of the code of the template, except for the head of an inline internal
    /// call: its relocations append [`AuxTemplate::InternalCallReturn`] to it, which this
    /// includes. That way the passes of [`JitTemplates::compile`] have nothing to do for the
    /// calls that they do not do for every instruction.
    pub(super) bytes: u8,
    pub(super) num_relocations: u8,
    /// Size of the BPF instruction this template is for, minus one.
    ///
    /// `LD_DW_IMM` template holds a 1, all others 0.
    pub(super) extra_bpf_insns: u8,
    /// Does the code check the instruction meter itself?
    pub(super) checks_meter: bool,
}

impl TemplateLayout {
    /// Length of the machine code, see [`Self::bytes`].
    pub(super) fn len(self) -> usize {
        usize::from(self.bytes)
    }
}

/// The auxiliary JIT templates.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum AuxTemplate {
    /// To be appended after the last instruction, to detect execution runaway.
    ExecutionOverrun,
    /// Randomly inserted between other templates to diversify the output.
    Noop,
    /// Inserted ahead of an instruction to check the instruction meter.
    MeterCheckpoint,
    /// Where the callee of an inline internal call returns to. Not instantiated on its own: the
    /// relocations of the head of the call append it, see [`TemplateLayout::bytes`].
    InternalCallReturn,
}

impl AuxTemplate {
    const COUNT: usize = 4;
    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::ExecutionOverrun,
        Self::Noop,
        Self::MeterCheckpoint,
        Self::InternalCallReturn,
    ];

    /// Index within `JitTemplates`.
    pub(super) const fn index(self) -> usize {
        TemplateOpcode::COUNT.wrapping_add(self as usize)
    }
}

/// Index of the island template within `JitTemplates`.
///
/// The island contains supporting, usually cold, code that main logic can jump to instead of
/// generating equivalent code inline. There is one before the guest code on all targets, and
/// further copies may be inserted as needed by the architecture (such as the aarch64 backend.)
const ISLAND_TEMPLATE: usize = TemplateOpcode::COUNT + AuxTemplate::COUNT;

pub(super) const NUM_TEMPLATES: usize = ISLAND_TEMPLATE + 1;

/// Machine code templates the JIT output is assembled from.
pub struct JitTemplates<const SIZE: usize> {
    pub(super) layouts: Box<[TemplateLayout; NUM_TEMPLATES]>,
    pub(super) code: Box<[[u8; SIZE]; NUM_TEMPLATES]>,
    pub(super) relocations: Box<[[TemplateRelocation; MAX_RELOCATIONS]; NUM_TEMPLATES]>,
    pub(super) island_entries: arch::IslandEntries,
}

/// The result of [`JitTemplates::analyze`].
struct Layout {
    /// The `pc_section`, with `PADDING_DUE` flags in it.
    pc_section: Vec<u32>,
    /// The length of the machine code.
    len: usize,
    /// The number of no-ops at the beginning.
    start_padding: usize,
}

/// A bitflag set in `pc_section` by `JitTemplates::analyze` for the instructions that must be
/// preceded by a meter checkpoint.
const CHECKPOINT_DUE: u32 = 1 << 31;

/// Likewise for a no-op ahead of the instruction.
const NOOP_DUE: u32 = 1 << 30;

/// Likewise for an island ahead of the instruction.
const ISLAND_DUE: u32 = 1 << 29;

pub(super) const PADDING_DUE: u32 = CHECKPOINT_DUE | NOOP_DUE | ISLAND_DUE;

/// Longest run of no-ops `JitTemplates::compile` may insert at the beginning.
const MAX_START_PADDING_LENGTH: usize = 256;

/// Bound of [`JitProgram::random_key`].
///
/// `MAX_RANDOM_KEY + max_size_of_generated_program` should fit within 2^31 (for x64.)
const MAX_RANDOM_KEY: u32 = 1 << 28;

impl<const SIZE: usize> JitTemplates<SIZE> {
    pub(super) fn empty() -> Self {
        let layout = TemplateLayout {
            bytes: 0,
            num_relocations: 0,
            extra_bpf_insns: 0,
            checks_meter: false,
        };
        const { assert!(SIZE <= u8::MAX as usize) };
        Self {
            layouts: vec![layout; NUM_TEMPLATES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            code: vec![[0; SIZE]; NUM_TEMPLATES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            relocations: vec![[TemplateRelocation::UNUSED; MAX_RELOCATIONS]; NUM_TEMPLATES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            island_entries: [0; arch::IslandEntry::COUNT],
        }
    }

    /// The offsets of the entries of an island at `start`.
    fn island_at(&self, start: usize) -> arch::IslandEntries {
        self.island_entries.map(|entry| start.wrapping_add(entry))
    }

    fn builder(&mut self, index: usize) -> TemplateBuilder<'_, SIZE> {
        TemplateBuilder {
            layout: &mut self.layouts[index],
            code: &mut self.code[index],
            relocations: &mut self.relocations[index],
        }
    }

    pub(super) fn insn_builder(&mut self, opcode: TemplateOpcode) -> TemplateBuilder<'_, SIZE> {
        self.builder(opcode.index())
    }

    pub(super) fn aux_builder(&mut self, template: AuxTemplate) -> TemplateBuilder<'_, SIZE> {
        self.builder(template.index())
    }

    pub(super) fn island_builder(&mut self) -> TemplateBuilder<'_, SIZE> {
        self.builder(ISLAND_TEMPLATE)
    }

    /// First pass analysis of the program to be compiled.
    fn analyze<C: ContextObject>(&self, executable: &Executable<C>) -> Layout {
        let bpf = executable.get_text_bytes().1;
        let config = executable.get_config();
        let noop_instruction_rate = config.noop_instruction_rate;
        let instruction_meter_checkpoint_distance = config.instruction_meter_checkpoint_distance;
        let (program, rest) = bpf.as_chunks::<{ ebpf::INSN_SIZE }>();
        assert!(rest.is_empty());
        // The no-ops diversify the output to make the locations of specific code slightly less
        // predictable.
        // FIXME: Unlike the old JIT, which counts the host instructions, the rate counts the
        // BPF instructions, so there are fewer no-ops inserted for the same rate.
        let mut rng = SmallRng::from_rng(thread_rng()).expect("failed to seed the rng");
        let noop_threshold = u32::MAX.checked_div(noop_instruction_rate).unwrap_or(0);
        let start_padding = rng
            .gen_range(0..MAX_START_PADDING_LENGTH)
            .wrapping_mul((noop_threshold != 0) as usize);

        let mut pc_section = Vec::with_capacity(program.len());
        // The entries of the latest island, which the instructions emitted after it refer to.
        let mut latest_island = self.island_at(0);
        let mut position = self.layouts[ISLAND_TEMPLATE].len();
        let mut next_island = arch::ISLAND_INTERVAL;
        position = position
            .wrapping_add(start_padding.wrapping_mul(self.aux_layout(AuxTemplate::Noop).len()));
        // Introduce checkpoints at certain points in the code; the instruction meter is otherwise
        // only checked on control flow, so straight-line code could run arbitrarily far past the
        // budget.
        let mut until_checkpoint = instruction_meter_checkpoint_distance;
        let mut program_iter = program.iter();
        while let Some(insn) = program_iter.next() {
            let insn = u64::from_le_bytes(*insn);
            let layout = self.insn_layout(TemplateOpcode::of(insn));
            let island = if position >= next_island {
                latest_island = self.island_at(position);
                position = position.wrapping_add(self.layouts[ISLAND_TEMPLATE].len());
                next_island = position.saturating_add(arch::ISLAND_INTERVAL);
                ISLAND_DUE
            } else {
                0
            };
            let noop = if rng.next_u32() < noop_threshold {
                position = position.wrapping_add(self.aux_layout(AuxTemplate::Noop).len());
                NOOP_DUE
            } else {
                0
            };
            let checkpoint = if layout.checks_meter {
                until_checkpoint = instruction_meter_checkpoint_distance;
                0
            } else if let Some(remaining) = until_checkpoint.checked_sub(1) {
                until_checkpoint = remaining;
                0
            } else {
                until_checkpoint = instruction_meter_checkpoint_distance;
                position =
                    position.wrapping_add(self.aux_layout(AuxTemplate::MeterCheckpoint).len());
                CHECKPOINT_DUE
            };
            // Once the final `position` is known we double check that these bits are okay to use.
            pc_section.push(position as u32 | island | noop | checkpoint);
            position = position.wrapping_add(layout.len());
            for _ in 0..layout.extra_bpf_insns {
                program_iter.next();
                pc_section
                    .push(latest_island[arch::IslandEntry::InvalidCallTarget as usize] as u32);
            }
        }
        position = position.wrapping_add(self.aux_layout(AuxTemplate::ExecutionOverrun).len());
        assert!(position < ISLAND_DUE as usize, "JIT output too large");
        Layout {
            pc_section,
            len: position,
            start_padding,
        }
    }

    /// Compile the text section of `executable` into machine code.
    ///
    /// The first pass determines where the machine code of each instruction will be, so that the
    /// second pass can resolve all relocations, including forward jumps, as it copies the
    /// templates.
    pub fn compile<C: ContextObject>(
        &self,
        executable: &Executable<C>,
    ) -> Result<JitProgram, EbpfError> {
        let Layout {
            pc_section: mut pc_sec,
            len: output_len,
            start_padding,
        } = self.analyze(executable);
        let bpf = executable.get_text_bytes().1;
        assert!(
            bpf.len() <= MAX_RANDOM_KEY as usize,
            "text section too large for the JIT"
        );
        let random_key = thread_rng().gen_range(0..MAX_RANDOM_KEY);
        // Templates are always written out in large chunks to employ SIMD and avoid memcpy calls.
        // This necessitates some additional padding so we don't stomp other allocations.
        let code_capacity = output_len.wrapping_add(SIZE);
        let mut program = UnsealedJitProgram::pooled_uninit(pc_sec.len(), code_capacity);

        let text = program.text_section_mut();
        let call_return = AuxTemplate::InternalCallReturn;
        let mut at = Instantiation {
            pc_section: &pc_sec,
            island: [0; arch::IslandEntry::COUNT],
            position: 0,
            pc: 0,
            off: 0,
            imm: 0,
            // The compiled program can only be executed along with `executable`, that is, with the
            // very same table (see `arch::enter`).
            syscalls: executable.get_loader().syscall_table(),
            call_return: &self.code[call_return.index()][..self.aux_layout(call_return).len()],
            random_key,
        };
        self.emit_island(text, &mut at);
        for _ in 0..start_padding {
            self.emit_aux(text, &mut at, AuxTemplate::Noop);
        }

        let (program_insns, _) = bpf.as_chunks::<{ ebpf::INSN_SIZE }>();
        let mut program_iter = program_insns.iter().zip(&pc_sec).enumerate();
        while let Some((pc, (insn, &entry))) = program_iter.next() {
            let insn = u64::from_le_bytes(*insn);
            let opcode = TemplateOpcode::of(insn);
            for _ in 0..self.insn_layout(opcode).extra_bpf_insns {
                program_iter.next();
            }
            at.pc = pc;
            at.off = (insn >> 16) as i16;
            at.imm = (insn >> 32) as u32;
            if entry & PADDING_DUE != 0 {
                if entry & ISLAND_DUE != 0 {
                    self.emit_island(text, &mut at);
                }
                if entry & NOOP_DUE != 0 {
                    self.emit_aux(text, &mut at, AuxTemplate::Noop);
                }
                if entry & CHECKPOINT_DUE != 0 {
                    self.emit_aux(text, &mut at, AuxTemplate::MeterCheckpoint);
                }
            }
            self.emit(text, &mut at, opcode.index());
        }
        at.pc = program_insns.len();
        self.emit_aux(text, &mut at, AuxTemplate::ExecutionOverrun);
        debug_assert_eq!(at.position, output_len);
        for entry in &mut pc_sec {
            *entry &= !PADDING_DUE;
        }
        program.pc_section_mut().copy_from_slice(&pc_sec);
        let mut program = program.seal(output_len)?;
        program.parrot = true;
        program.random_key = random_key;
        Ok(program)
    }

    pub(super) fn insn_layout(&self, opcode: TemplateOpcode) -> TemplateLayout {
        self.layouts[opcode.index()]
    }

    pub(super) fn aux_layout(&self, template: AuxTemplate) -> TemplateLayout {
        self.layouts[template.index()]
    }

    /// Write an island to `text`, making it the latest one in `at`.
    fn emit_island(&self, text: &mut [u8], at: &mut Instantiation) {
        at.island = self.island_at(at.position);
        self.emit(text, at, ISLAND_TEMPLATE);
    }

    /// Write the `template` to `text`, see `emit`.
    #[inline(always)]
    fn emit_aux(&self, text: &mut [u8], at: &mut Instantiation, template: AuxTemplate) {
        self.emit(text, at, template.index());
    }

    /// Write the template at `index` to `text`, instantiated as `at` describes.
    ///
    /// `text` must have at least `SIZE` bytes available.
    #[inline(always)]
    fn emit(&self, text: &mut [u8], at: &mut Instantiation, index: usize) {
        let layout = self.layouts[index];
        let len = layout.len();
        let start = at.position;
        let (out, beyond) = text
            .get_mut(start..)
            .and_then(|rest| rest.split_first_chunk_mut::<SIZE>())
            .expect("JIT output size miscalculated!");
        // Most of the templates are short, so they only get the first (fixed size) copy. The two
        // copies are disjoint so that they do not get merged into a single variable size memcpy.
        const SHORT: usize = 16;
        const { assert!(SIZE >= SHORT) };
        let (out_short, out_rest) = out.split_at_mut(SHORT);
        let (short, rest) = self.code[index].split_at(SHORT);
        out_short.copy_from_slice(short);
        if len > SHORT {
            out_rest.copy_from_slice(rest);
        }
        let relocations = &self.relocations[index][..usize::from(layout.num_relocations)];
        for relocation in relocations {
            relocation.apply(&self.code[index], out, beyond, at);
        }
        at.position = start.wrapping_add(len);
    }
}

/// Where in `pc_section` (of [`JitTemplates::analyze`]) is the machine code of the instruction
/// that the `CALL_IMM` at `pc` with the relative target `imm` calls. `None` if that is not an
/// instruction of the program.
///
/// The targets outside of the program, and the second halves of the 16 byte instructions, are for
/// the supporting code to fail on.
pub(super) fn internal_call_target(pc_section: &[u32], pc: usize, imm: u32) -> Option<u32> {
    let target_pc = pc
        .checked_add_signed((imm as i32 as isize).wrapping_add(1))
        .filter(|&target_pc| target_pc < pc_section.len())?;
    // The machine code of the instructions is in the order of the instructions, so the entries of
    // `pc_section` never decrease from one instruction to the next. The only exception is the
    // entry of the second half of a 16 byte instruction, as it refers to the island preceding the
    // instruction.
    let offset = |pc: usize| pc_section[pc] & !PADDING_DUE;
    target_pc
        .checked_sub(1)
        .is_none_or(|previous_pc| offset(previous_pc) <= offset(target_pc))
        .then(|| offset(target_pc))
}

pub(super) struct TemplateBuilder<'a, const SIZE: usize> {
    pub(super) layout: &'a mut TemplateLayout,
    pub(super) code: &'a mut [u8; SIZE],
    pub(super) relocations: &'a mut [TemplateRelocation; arch::MAX_RELOCATIONS],
}

impl<const SIZE: usize> TemplateBuilder<'_, SIZE> {
    pub(super) fn code_mut(&mut self) -> &mut [u8] {
        &mut self.code[..self.layout.len()]
    }

    pub(super) fn add_relocation(&mut self, relocation: TemplateRelocation) {
        let slot = self
            .relocations
            .get_mut(usize::from(self.layout.num_relocations))
            .expect("template needs more relocations than MAX_RELOCATIONS");
        *slot = relocation;
        self.layout.num_relocations = self.layout.num_relocations.checked_add(1).unwrap();
    }

    #[track_caller]
    pub(super) fn extend(&mut self, buffer: &[u8]) {
        for &byte in buffer {
            self.push(byte);
        }
    }

    pub(super) fn offset(&self) -> usize {
        self.layout.len()
    }

    #[track_caller]
    pub(super) fn push(&mut self, byte: u8) {
        self.code[self.layout.len()] = byte;
        self.layout.bytes = self.layout.bytes.checked_add(1).unwrap();
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::codegen::generate::jit_templates;
    use crate::program::SBPFVersion;

    /// The offsets of the loads and stores are chosen by the program, so they must only make it
    /// into the machine code with the key of the program added.
    #[test]
    fn memory_offsets_are_keyed() {
        fn contains(code: &[u8], value: i32) -> bool {
            code.windows(4).any(|window| window == value.to_le_bytes())
        }
        const OFF: i16 = 0x1234;
        const KEY: u32 = 0x0abc_0000;
        let syscalls = SyscallTable::new(&[]);
        for &version in SBPFVersion::ALL {
            let templates = jit_templates(version);
            let (load, store_imm, store_reg) = if version.move_memory_instruction_classes() {
                (ebpf::LD_8B_REG, ebpf::ST_8B_IMM, ebpf::ST_8B_REG)
            } else {
                (ebpf::LD_DW_REG, ebpf::ST_DW_IMM, ebpf::ST_DW_REG)
            };
            for op in [load, store_imm, store_reg] {
                // Through `r10` and through another register.
                for (dst, src) in [(1, 10), (10, 1), (1, 2)] {
                    let opcode = TemplateOpcode(u16::from(op) | dst << 8 | src << 12);
                    if opcode.is_invalid(version) {
                        continue;
                    }
                    let instantiate = |off: i16, random_key: u32| {
                        let mut text = vec![0; 2 * arch::MAX_JIT_TEMPLATE_SIZE];
                        let mut at = Instantiation {
                            pc_section: &[],
                            island: templates.island_at(0),
                            position: 0,
                            pc: 0,
                            off,
                            imm: 0,
                            syscalls: &syscalls,
                            call_return: &[],
                            random_key,
                        };
                        templates.emit(&mut text, &mut at, opcode.index());
                        text.truncate(at.position);
                        text
                    };
                    let code = instantiate(OFF, KEY);
                    assert!(!contains(&code, i32::from(OFF)));
                    assert!(!contains(&code, i32::from(OFF) + 1));
                    // The field is there, and nothing else depends on the offset.
                    let keyed = i32::from(OFF) + KEY as i32;
                    assert!(contains(&code, keyed) || contains(&code, keyed + 1));
                    let other = instantiate(OFF + 0x100, KEY);
                    assert_eq!(code.len(), other.len());
                    let differing = code.iter().zip(&other).filter(|(a, b)| a != b).count();
                    assert!((1..=2).contains(&differing), "{}", differing);
                }
            }
        }
    }

    #[test]
    fn internal_call_targets() {
        // Two instructions, a 16 byte one that the island at 8 precedes, one without any machine
        // code, and two more.
        let pc_section = [
            40,
            44 | NOOP_DUE,
            48,
            8,
            60 | CHECKPOINT_DUE | NOOP_DUE,
            60,
            63,
        ];
        let target = |pc: usize, target_pc: isize| {
            let imm = target_pc.wrapping_sub(pc as isize).wrapping_sub(1);
            internal_call_target(&pc_section, pc, imm as u32)
        };
        for pc in 0..pc_section.len() {
            for target_pc in -2..9 {
                let expected = matches!(target_pc, 0 | 1 | 2 | 4 | 5 | 6)
                    .then(|| pc_section[target_pc as usize] & !PADDING_DUE);
                assert_eq!(target(pc, target_pc), expected, "{pc} to {target_pc}");
            }
            for imm in [i32::MIN as u32, i32::MAX as u32] {
                assert_eq!(internal_call_target(&pc_section, pc, imm), None);
            }
        }
    }
}
