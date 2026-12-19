//! Generation of the JIT templates.

use super::{Generator, LabelRelocs, PatchFields, TemplateOpcode};
use crate::codegen::arch::{
    self, TemplateRelocation, TemplateRelocationKind, MAX_JIT_TEMPLATE_SIZE,
};
use crate::codegen::templates::{AuxTemplate, JitTemplates, TemplateBuilder};
use crate::program::SBPFVersion;
use dynasmrt::DynamicLabel;
use std::convert::TryFrom;
use std::sync::LazyLock;

struct JITGenerator<'a> {
    version: SBPFVersion,
    template: TemplateBuilder<'a, MAX_JIT_TEMPLATE_SIZE>,
    /// `None` for an `AuxTemplate`.
    opcode: Option<TemplateOpcode>,
    /// Temporary relocations within the code that will be resolved before the template is
    /// finalized.
    ///
    /// Template can have further relocations after finalization, however those relocations may
    /// only be specific to the eBPF instruction being instantiated.
    relocs: LabelRelocs<arch::Relocation>,
    /// The length of [`AuxTemplate::InternalCallReturn`], and what
    /// [`arch::jit_internal_call_return`] returned for it.
    call_return: (usize, usize),
    /// How much machine code the relocations of the template append to it, see
    /// [`TemplateLayout::bytes`](crate::codegen::templates::TemplateLayout::bytes).
    appended: usize,
}

impl<'a> JITGenerator<'a> {
    fn new(
        version: SBPFVersion,
        template: TemplateBuilder<'a, MAX_JIT_TEMPLATE_SIZE>,
        opcode: Option<TemplateOpcode>,
        call_return: (usize, usize),
    ) -> Self {
        Self {
            version,
            template,
            opcode,
            relocs: LabelRelocs::new(),
            call_return,
            appended: 0,
        }
    }

    /// Generator for a BPF instruction.
    fn for_insn(
        version: SBPFVersion,
        templates: &'a mut JitTemplates<MAX_JIT_TEMPLATE_SIZE>,
        opcode: TemplateOpcode,
        call_return: (usize, usize),
    ) -> Self {
        let template = templates.insn_builder(opcode);
        template.layout.extra_bpf_insns = ((crate::ebpf::opcode_size(opcode.op(), version) / 8)
            as u8)
            .checked_sub(1)
            .unwrap();
        Self::new(version, template, Some(opcode), call_return)
    }

    /// Resolve all the relocations that can be resolved without knowing the specific eBPF
    /// instruction.
    fn finalize(mut self) {
        self.relocs.resolve(self.template.code_mut(), 0);
        let layout = &mut self.template.layout;
        layout.bytes = u8::try_from(layout.len().checked_add(self.appended).unwrap()).unwrap();
    }
}

impl Generator for JITGenerator<'_> {
    #[track_caller]
    fn extend(&mut self, buffer: &[u8]) {
        self.template.extend(buffer);
    }

    fn offset(&self) -> usize {
        self.template.offset()
    }

    fn global_reloc(
        &mut self,
        name: &'static str,
        target_offset: isize,
        field_offset: u8,
        ref_offset: u8,
        encoding: u8,
    ) {
        let kind = TemplateRelocationKind::of_global(name);
        self.template_reloc(kind, target_offset, field_offset, ref_offset, encoding);
    }

    fn template_reloc(
        &mut self,
        kind: TemplateRelocationKind,
        target_offset: isize,
        field_offset: u8,
        ref_offset: u8,
        encoding: u8,
    ) {
        let patch = PatchFields::new(target_offset, field_offset, ref_offset, encoding);
        let relocation = TemplateRelocation::new(kind, patch, self.template.code_mut());
        self.template.add_relocation(relocation);
    }

    fn dynamic_reloc(
        &mut self,
        id: DynamicLabel,
        target_offset: isize,
        field_offset: u8,
        ref_offset: u8,
        kind: u8,
    ) {
        let patch = PatchFields::new(target_offset, field_offset, ref_offset, kind);
        self.relocs.dynamic_reloc(self.offset(), id, patch);
    }

    fn new_dynamic_label(&mut self) -> DynamicLabel {
        self.relocs.new_dynamic_label()
    }

    fn dynamic_label(&mut self, id: DynamicLabel) {
        self.relocs.dynamic_label(id, self.offset());
    }

    fn version(&self) -> SBPFVersion {
        self.version
    }

    fn opcode(&self) -> TemplateOpcode {
        self.opcode
            .expect("not generating the template for an instruction")
    }

    fn bpf_taken_branch(&mut self, next_insn_in_temp: bool) {
        arch::jit_taken_branch(self, next_insn_in_temp);
    }

    fn bpf_static_syscall(&mut self) {
        arch::jit_static_syscall(self);
    }

    fn bpf_internal_call(&mut self) {
        let (call_return_len, outlined_call) = self.call_return;
        arch::jit_internal_call(self, outlined_call);
        self.appended = call_return_len;
    }

    fn meter_checked(&mut self) {
        self.template.layout.checks_meter = true;
    }

    fn is_template(&self) -> bool {
        true
    }
}

// TODO: when dynasm supports const codegen, we can make these be generated at compile time into an
// array.
static JIT_TEMPLATES: [LazyLock<JitTemplates<MAX_JIT_TEMPLATE_SIZE>>; 5] = [
    LazyLock::new(|| generate_jit_templates(SBPFVersion::V0)),
    LazyLock::new(|| generate_jit_templates(SBPFVersion::V1)),
    LazyLock::new(|| generate_jit_templates(SBPFVersion::V2)),
    LazyLock::new(|| generate_jit_templates(SBPFVersion::V3)),
    LazyLock::new(|| generate_jit_templates(SBPFVersion::V4)),
];

/// JIT templates for the SBPF `version`.
pub fn jit_templates(version: SBPFVersion) -> &'static JitTemplates<MAX_JIT_TEMPLATE_SIZE> {
    &JIT_TEMPLATES[version as usize]
}

fn generate_jit_templates(version: SBPFVersion) -> JitTemplates<MAX_JIT_TEMPLATE_SIZE> {
    let mut templates = JitTemplates::empty();
    // The inline internal calls jump into the code of their return path, so it comes first.
    let builder = templates.aux_builder(AuxTemplate::InternalCallReturn);
    let mut generator = JITGenerator::new(version, builder, None, (0, 0));
    let outlined_call = arch::jit_internal_call_return(&mut generator);
    generator.finalize();
    let layout = templates.aux_layout(AuxTemplate::InternalCallReturn);
    assert_eq!(layout.num_relocations, 0, "the code is appended as it is");
    let call_return = (layout.len(), outlined_call);
    for opcode in TemplateOpcode::all() {
        let mut generator = JITGenerator::for_insn(version, &mut templates, opcode, call_return);
        arch::bpf_insn(&mut generator);
        generator.finalize();
    }
    for template in AuxTemplate::ALL {
        if matches!(template, AuxTemplate::InternalCallReturn) {
            continue;
        }
        let builder = templates.aux_builder(template);
        let mut generator = JITGenerator::new(version, builder, None, call_return);
        arch::aux_template(&mut generator, template);
        generator.finalize();
    }
    let mut generator = JITGenerator::new(version, templates.island_builder(), None, call_return);
    let island_entries = arch::island(&mut generator);
    generator.finalize();
    templates.island_entries = island_entries;
    templates
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generating the templates panics if any of them needs more than `MAX_RELOCATIONS`, but we
    /// want this number to also be the lowest possible as well.
    #[test]
    fn templates_fit_max_relocations() {
        for &version in SBPFVersion::ALL {
            let templates = jit_templates(version);
            assert!(templates
                .layouts
                .iter()
                .any(|layout| usize::from(layout.num_relocations) == arch::MAX_RELOCATIONS));
        }
    }

    /// Likewise for `MAX_JIT_TEMPLATE_SIZE`, which every template is copied up to: the longest
    /// template of any version must not leave more than the last 8 bytes of it unused.
    ///
    /// What counts is the code of the template itself. For the head of an inline internal call
    /// that ends with the call, see `TemplateLayout::bytes`.
    #[test]
    fn templates_fit_max_size() {
        let mut longest = 0;
        for &version in SBPFVersion::ALL {
            let templates = jit_templates(version);
            for (layout, relocations) in templates.layouts.iter().zip(templates.relocations.iter())
            {
                let head_len = relocations[..usize::from(layout.num_relocations)]
                    .iter()
                    .find_map(|relocation| relocation.call_head_len());
                let len = head_len.unwrap_or(layout.len());
                assert!(len <= MAX_JIT_TEMPLATE_SIZE);
                longest = longest.max(len);
            }
        }
        assert!(longest + 8 > MAX_JIT_TEMPLATE_SIZE, "{}", longest);
    }
}
