//! The host functions that the generated code calls.

use super::arch::host_abi;
use super::generate::Reg;
use crate::aligned_memory::Pod;
use crate::ebpf;
use crate::error::ProgramResult;
use crate::memory_region::MemoryMapping;
use crate::program::{BuiltinFunction, FunctionRegistry};
use crate::vm::{ContextObject, EbpfVm, EncryptedHostAddressToEbpfVm};

/// Returned by the host functions, in two registers.
#[repr(C)]
pub(super) struct HostCallResult {
    pub(super) value: u64,
    pub(super) status: HostCallStatus,
}

#[repr(u8)]
pub(super) enum HostCallStatus {
    Ok = 0,
    /// Error (if any) has been stored in `vm.program_result`.
    Failed = 1,
}

impl HostCallResult {
    /// Failure with the error (if any) already in place.
    fn failed() -> Self {
        Self {
            value: 0,
            status: HostCallStatus::Failed,
        }
    }

    /// The outcome that `vm.program_result` has been set to.
    fn of_program_result<C: ContextObject>(vm: &mut EbpfVm<C>) -> Self {
        match vm.program_result {
            ProgramResult::Ok(value) => Self {
                value,
                status: HostCallStatus::Ok,
            },
            ProgramResult::Err(_) => Self::failed(),
        }
    }

    /// Success with the given value.
    fn ok(value: u64) -> Self {
        Self {
            value,
            status: HostCallStatus::Ok,
        }
    }
}

host_abi! {
    /// The pc of the internal function that a sBPFv0~v2 `CALL_IMM` with `key` calls, for keys
    /// that are not a syscall.
    ///
    /// Fails if there is no such function. No error is stored.
    pub(super) fn resolve_internal_call(
        internal_functions: &FunctionRegistry<usize>,
        key: u32,
    ) -> HostCallResult {
        match internal_functions.lookup_by_key(key) {
            Some((_, target_pc)) => HostCallResult::ok(target_pc as u64),
            None => HostCallResult::failed(),
        }
    }
}

/// Whether the generated code calls a [`BuiltinFunction`] directly, as if it were declared with
/// [`host_abi`], rather than through [`invoke_builtin`].
///
/// The Rust ABI comes with no guarantees, but for a function with six integer arguments it is the
/// C ABI of the target in practice, which the other JIT compiler has always relied on (see
/// `JitCompiler::emit_external_call`). That is the ABI of the host functions everywhere but on
/// Windows.
pub(super) const DIRECT_BUILTIN_CALLS: bool = cfg!(not(target_os = "windows"));

host_abi! {
    /// Call the built-in `function` of a syscall, for when the generated code cannot (see
    /// [`DIRECT_BUILTIN_CALLS`]).
    // The function pointer is only passed through.
    #[allow(improper_ctypes_definitions)]
    pub(super) fn invoke_builtin<C: ContextObject>(
        vm: EncryptedHostAddressToEbpfVm<C>,
        arg1: u64,
        arg2: u64,
        arg3: u64,
        arg4: u64,
        arg5: u64,
        function: BuiltinFunction<C>,
    ) {
        function(vm, arg1, arg2, arg3, arg4, arg5)
    }
}

#[cfg(feature = "tracer")]
host_abi! {
    pub(super) fn push_register_trace(
        vm: &mut EbpfVm<crate::static_analysis::DummyContextObject>,
    ) {
        vm.register_trace.push(vm.registers);
    }
}

/// For addressing `EbpfVm` fields regardless of the context object.
pub(super) type Vm = EbpfVm<'static, crate::static_analysis::DummyContextObject>;

/// Offset of [`EbpfVm::previous_instruction_meter`].
pub(super) const PREVIOUS_INSTRUCTION_METER: usize =
    std::mem::offset_of!(Vm, previous_instruction_meter);

/// Offset of [`EbpfVm::due_insn_count`].
pub(super) const DUE_INSN_COUNT: usize = std::mem::offset_of!(Vm, due_insn_count);

/// Offset of the discriminant of [`EbpfVm::program_result`], which is 0 for `Ok` (see
/// [`crate::error::StableResult`] for the layout).
pub(super) const PROGRAM_RESULT: usize = std::mem::offset_of!(Vm, program_result);

/// Offset of the value of [`EbpfVm::program_result`] when it is `Ok`.
pub(super) const PROGRAM_RESULT_OK_VALUE: usize = PROGRAM_RESULT.wrapping_add(8);

/// Offset of the slot for `reg` in [`EbpfVm::registers`].
pub(super) const fn register_slot(reg: Reg) -> usize {
    std::mem::offset_of!(Vm, registers).wrapping_add((reg.0 as usize).wrapping_mul(8))
}

/// Offset of the slot for the pc in [`EbpfVm::registers`].
#[cfg(feature = "tracer")]
pub(super) const PC_SLOT: usize = register_slot(Reg(Reg::COUNT as u8));

/// The size of a memory access.
#[derive(Clone, Copy)]
pub(super) enum AccessSize {
    B,
    H,
    W,
    DW,
}

impl AccessSize {
    pub(super) const ALL: [Self; 4] = [Self::B, Self::H, Self::W, Self::DW];

    /// The size of the access done by the load or store with the opcode `op`.
    pub(super) fn of(op: u8) -> Self {
        match op & ebpf::BPF_SIZE_MASK {
            ebpf::BPF_B => Self::B,
            ebpf::BPF_H => Self::H,
            ebpf::BPF_W => Self::W,
            ebpf::BPF_DW => Self::DW,
            _ => unreachable!(),
        }
    }

    /// Size of a sBPFv2 load/store opcode.
    pub(super) fn of_v2_opcode(op: u8) -> Self {
        match op & (ebpf::BPF_1B | ebpf::BPF_2B | ebpf::BPF_4B | ebpf::BPF_8B) {
            ebpf::BPF_1B => Self::B,
            ebpf::BPF_2B => Self::H,
            ebpf::BPF_4B => Self::W,
            ebpf::BPF_8B => Self::DW,
            _ => unreachable!(),
        }
    }

    /// Offset of the function for this access size in [`MemoryFunctions`] for loads.
    pub(super) fn load_offset(self) -> usize {
        std::mem::offset_of!(MemoryFunctions<DummyContextObject>, load)
            .wrapping_add((self as usize).wrapping_mul(8))
    }

    /// Likewise for stores.
    pub(super) fn store_offset(self) -> usize {
        std::mem::offset_of!(MemoryFunctions<DummyContextObject>, store)
            .wrapping_add((self as usize).wrapping_mul(8))
    }

    /// Number of bytes accessed.
    pub(super) fn len(self) -> u8 {
        1 << self as u8
    }

    /// The first attempt of a load of this size, for an address which is not in the translation
    /// cache of the mapping (see [`MemoryMapping::CACHE_SETS_OFFSET`]).
    pub(super) fn load_first_attempt_uncached(
        self,
    ) -> host_abi!(fn(&mut MemoryMapping, u64) -> HostCallResult) {
        host_abi! {
            fn load<T: Pod + Into<u64>>(memory: &mut MemoryMapping, vm_addr: u64) -> HostCallResult {
                match memory.load_first_attempt_uncached::<T>(vm_addr) {
                    Some(value) => HostCallResult::ok(value),
                    None => HostCallResult::failed(),
                }
            }
        }
        match self {
            Self::B => load::<u8>,
            Self::H => load::<u16>,
            Self::W => load::<u32>,
            Self::DW => load::<u64>,
        }
    }

    /// The first attempt of a store of this size, for an address which is not in the translation
    /// cache of the mapping (see [`MemoryMapping::CACHE_SETS_OFFSET`]).
    pub(super) fn store_first_attempt_uncached(
        self,
    ) -> host_abi!(fn(&mut MemoryMapping, u64, u64) -> bool) {
        host_abi! {
            fn store<T: Pod>(memory: &mut MemoryMapping, vm_addr: u64, value: u64) -> bool {
                memory.store_first_attempt_uncached::<T>(T::truncated_from(value), vm_addr)
            }
        }
        match self {
            Self::B => store::<u8>,
            Self::H => store::<u16>,
            Self::W => store::<u32>,
            Self::DW => store::<u64>,
        }
    }
}

type DummyContextObject = crate::static_analysis::DummyContextObject;

/// The second attempts of the loads and stores, for when the first one (see
/// [`AccessSize::load_first_attempt_uncached`]) fails, as the access violation handler depends on the
/// [`ContextObject`].
#[repr(C)]
pub(super) struct MemoryFunctions<C: ContextObject> {
    load: [host_abi!(fn(&mut EbpfVm<C>, u64, &mut MeterSlots) -> HostCallResult); 4],
    store: [host_abi!(fn(&mut EbpfVm<C>, u64, u64, &mut MeterSlots) -> HostCallStatus); 4],
}

impl<C: ContextObject> MemoryFunctions<C> {
    const FUNCTIONS: Self = Self {
        load: [
            load_slow::<u8, C>,
            load_slow::<u16, C>,
            load_slow::<u32, C>,
            load_slow::<u64, C>,
        ],
        store: [
            store_slow::<u8, C>,
            store_slow::<u16, C>,
            store_slow::<u32, C>,
            store_slow::<u64, C>,
        ],
    };

    /// The address of the table of functions.
    pub(super) fn get() -> *const u8 {
        const { (&Self::FUNCTIONS as *const Self).cast::<u8>() }
    }
}

/// The instruction meter registers, spilled to memory for the memory functions.
#[repr(C)]
pub(super) struct MeterSlots {
    meter: u64,
    next_insn: u64,
}

impl MeterSlots {
    /// Tell the VM how much of the budget has been used up so far, the way the interpreter would
    /// have at the start of the instruction before `next_insn`.
    ///
    /// Returns `false` if the budget was exceeded already, in which case the instruction must not
    /// execute and the VM is left as is.
    fn hand_over_to_vm<C: ContextObject>(&self, vm: &mut EbpfVm<C>) -> bool {
        if self.next_insn > self.meter {
            return false;
        }
        let remaining = self.meter.wrapping_sub(self.next_insn)
            / const { std::num::NonZeroU64::new(ebpf::INSN_SIZE as u64).unwrap() };
        vm.due_insn_count = vm.previous_instruction_meter.saturating_sub(remaining);
        true
    }

    /// Take the budget back after something has consumed from it (and updated
    /// [`EbpfVm::previous_instruction_meter`]).
    fn take_back_from_vm<C: ContextObject>(&mut self, vm: &mut EbpfVm<C>) {
        vm.due_insn_count = 0;
        self.meter = self.next_insn.wrapping_add(
            vm.previous_instruction_meter
                .wrapping_mul(ebpf::INSN_SIZE as u64),
        );
    }
}

host_abi! {
    /// The load for when the first attempt (see [`AccessSize::load_first_attempt_uncached`]) failed.
    fn load_slow<T: Pod + Into<u64>, C: ContextObject>(
        vm: &mut EbpfVm<C>,
        vm_addr: u64,
        meter: &mut MeterSlots,
    ) -> HostCallResult {
        // The access violation handler may consume from the budget, so the VM needs to know how
        // much of it has been used up so far.
        if !meter.hand_over_to_vm(vm) {
            // The budget has been exceeded. That takes precedence over the memory error.
            return HostCallResult::failed();
        }
        MemoryMapping::load_second_attempt::<T, C>(vm_addr, vm.encrypted_host_address());
        meter.take_back_from_vm(vm);
        HostCallResult::of_program_result(vm)
    }
}

host_abi! {
    /// The store for when the first attempt (see [`AccessSize::store_first_attempt_uncached`])
    /// failed.
    ///
    /// Returns just the status, as there is no result.
    fn store_slow<T: Pod, C: ContextObject>(
        vm: &mut EbpfVm<C>,
        vm_addr: u64,
        value: u64,
        meter: &mut MeterSlots,
    ) -> HostCallStatus {
        if !meter.hand_over_to_vm(vm) {
            return HostCallStatus::Failed;
        }
        MemoryMapping::store_second_attempt::<T, C>(
            T::truncated_from(value),
            vm_addr,
            vm.encrypted_host_address(),
        );
        meter.take_back_from_vm(vm);
        HostCallResult::of_program_result(vm).status
    }
}
