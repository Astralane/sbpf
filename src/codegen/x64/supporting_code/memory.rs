//! The helpers for loads and stores.
//!
//! A helper first looks the address up in the translation cache of the [`MemoryMapping`] itself
//! (see [`MemoryMapping::CACHE_SETS_OFFSET`] and [`CacheEntryLayout`] for the contract) and
//! accesses the host memory right away if a cached region translates the access. That needs no
//! more than `rax` and `RTEMP`, so nothing else is saved. This is the first attempt of
//! [`MemoryMapping`] for an address in its cache. Only the accesses the cache does not translate
//! call into Rust:
//!
//! - No entry contains the address: the first attempt of [`MemoryMapping`] continues where it
//!   would after missing its cache (which also caches the region), see
//!   [`AccessSize::load_first_attempt_uncached`].
//! - An entry contains the address, but the access runs past the end of the region or stores to
//!   a read-only region: the first attempt of [`MemoryMapping`] fails in this case, so this goes
//!   on with the second attempt (see [`MemoryFunctions`](crate::codegen::host::MemoryFunctions)),
//!   as it does when the first attempt called above fails.
//!
//! The cache is read through the `memory` pointer of the frame anew on every access and nothing
//! runs between the probe and the access, so the helpers see every flush of the cache.

use super::*;
use crate::codegen::host::AccessSize;
use crate::memory_region::{CacheEntryLayout, MemoryMapping};

/// Where [`spill_for_host_call`] leaves `RMETER`, relative to `rsp` after it: above the BPF
/// registers that [`push_for_sysv64_call`] pushes.
///
/// `RTEMP` is right above, which makes the two slots the
/// [`MeterSlots`](crate::codegen::host::MeterSlots) of the second attempt.
const SPILLED_METER: i8 = (BPF_SYSV64_CLOBBERED.count_ones() * 8) as i8;

/// Where [`spill_for_host_call`] leaves `RTEMP`.
const SPILLED_RTEMP: i8 = SPILLED_METER + 8;

/// Where [`spill_for_host_call`] leaves the address of the access.
const SPILLED_VM_ADDR: i8 = SPILLED_RTEMP + 8;

/// Size of a set of the translation cache in bytes.
const CACHE_SET_SIZE: usize = MemoryMapping::CACHE_WAYS * CacheEntryLayout::SIZE;

// What `generate_helper` needs in order to turn an address into the offset of its set with a
// shift and a mask, and to step from one way to the next.
const _: () = assert!(
    CACHE_SET_SIZE.is_power_of_two()
        && MemoryMapping::CACHE_SETS.is_power_of_two()
        && MemoryMapping::CACHE_SET_SHIFT >= CACHE_SET_SIZE.trailing_zeros()
        && (MemoryMapping::CACHE_SETS - 1) * CACHE_SET_SIZE <= i32::MAX as usize
        && CacheEntryLayout::SIZE <= i8::MAX as usize
        && MemoryMapping::CACHE_SETS_OFFSET + CacheEntryLayout::SIZE <= i32::MAX as usize
);

const ENTRY_SIZE: i8 = CacheEntryLayout::SIZE as i8;

// The fields of a cache entry, relative to the `rcx` of the helpers: the entry minus
// `CACHE_SETS_OFFSET`.
const ENTRY_VM_ADDR: i32 = (MemoryMapping::CACHE_SETS_OFFSET + CacheEntryLayout::VM_ADDR) as i32;
const ENTRY_LEN: i32 = (MemoryMapping::CACHE_SETS_OFFSET + CacheEntryLayout::LEN) as i32;
const ENTRY_HOST: i32 = (MemoryMapping::CACHE_SETS_OFFSET + CacheEntryLayout::HOST) as i32;
const ENTRY_WRITABLE: i32 = (MemoryMapping::CACHE_SETS_OFFSET + CacheEntryLayout::WRITABLE) as i32;

/// What a helper does with the host memory. Other than the register holding the address, this
/// is all that the helpers of an access size differ in.
#[derive(Clone, Copy)]
enum Access {
    /// Load into the register.
    Load(Reg),
    /// Store the register, or the immediate of the instruction if `None`.
    Store(Option<Reg>),
}

/// The code shared by the helpers of an [`Access`], see [`MemoryHelpers::generate_shared`].
struct Shared {
    /// Where to continue with the address in `rax` if the first way of the set does not contain
    /// it.
    more_ways: DynamicLabel,
    /// Where to continue if a way contains the address, but does not allow the access.
    denied: DynamicLabel,
}

/// The helpers for loads and stores.
pub(in crate::codegen) struct MemoryHelpers {
    /// One version for each access size, destination and source register combo.
    load: [[[u32; Reg::COUNT]; Reg::COUNT]; 4],
    /// Stores of the immediate.
    ///
    /// One version for each access size and destination register combo.
    store_imm: [[u32; Reg::COUNT]; 4],
    /// One version for each access size, destination and source register.
    store_reg: [[[u32; Reg::COUNT]; Reg::COUNT]; 4],
}

impl MemoryHelpers {
    pub(in crate::codegen) fn load(&self, size: AccessSize, dst: Reg, src: Reg) -> u32 {
        self.load[size as usize][usize::from(dst.0)][usize::from(src.0)]
    }

    pub(in crate::codegen) fn store_imm(&self, size: AccessSize, dst: Reg) -> u32 {
        self.store_imm[size as usize][usize::from(dst.0)]
    }

    pub(in crate::codegen) fn store_reg(&self, size: AccessSize, dst: Reg, src: Reg) -> u32 {
        self.store_reg[size as usize][usize::from(dst.0)][usize::from(src.0)]
    }

    pub(super) fn generate(out: &mut Asm, base: u32) -> Self {
        let mut load = [[[0; Reg::COUNT]; Reg::COUNT]; 4];
        let mut store_imm = [[0; Reg::COUNT]; 4];
        let mut store_reg = [[[0; Reg::COUNT]; Reg::COUNT]; 4];
        let failed = out.new_dynamic_label();
        for size in AccessSize::ALL {
            let z = size as usize;
            for dst in Reg::ALL {
                load[z][usize::from(dst.0)] =
                    Self::generate_for_access(out, base, size, Access::Load(dst), failed);
            }
            store_imm[z] = Self::generate_for_access(out, base, size, Access::Store(None), failed);
            for src in Reg::ALL {
                let access = Access::Store(Some(src));
                let helpers = Self::generate_for_access(out, base, size, access, failed);
                for dst in Reg::ALL {
                    let d = usize::from(dst.0);
                    store_reg[z][d][usize::from(src.0)] = helpers[d];
                }
            }
        }
        x64asm!(out
            ; =>failed
            // Running out of budget takes precedence over the memory error.
            ;; validate_meter(out)
            ;; terminate(out, SIG_PROGRAM_RESULT)
        );
        Self {
            load,
            store_imm,
            store_reg,
        }
    }

    /// The helpers for an `access` of `size` bytes, one for each register holding the address.
    ///
    /// Jumps to `failed` if the access fails.
    fn generate_for_access(
        out: &mut Asm,
        base: u32,
        size: AccessSize,
        access: Access,
        failed: DynamicLabel,
    ) -> [u32; Reg::COUNT] {
        let shared = Self::generate_shared(out, size, access, failed);
        let next_ways = Reg::ALL.map(|_| out.new_dynamic_label());
        let helpers = Reg::ALL.map(|reg| {
            let next_way = next_ways[usize::from(reg.0)];
            Self::generate_helper(out, base, size, access, reg, next_way, shared.denied)
        });
        // Out of the way of the helpers, where the first way of the set did not contain the
        // address: compute it again for the ways in `shared`. It must not be what is in `rax`
        // plus the start of the region in the cache, as what a miss gets cached is what the next
        // access probes, so the misses of consecutive accesses would have to wait for each other.
        for reg in Reg::ALL {
            x64asm!(out
                ; =>next_ways[usize::from(reg.0)]
                // Where the helper pushed `RTEMP`.
                ; mov rax, [rsp]
                ; movsx rax, WORD [rax - 6]
                ; add rax, Rq(reg)
                ; jmp =>shared.more_ways
            );
        }
        helpers
    }

    /// The helper for an `access` of `size` bytes at the address in `reg` plus the offset of the
    /// instruction preceding the address in `RTEMP`.
    ///
    /// This is the part for an address in the first way of its set, which is where the sets that
    /// only ever hold one region (such as the stack and the heap) have it. The ways are probed
    /// front to back, the rest is behind `next_way`.
    fn generate_helper(
        out: &mut Asm,
        base: u32,
        size: AccessSize,
        access: Access,
        reg: Reg,
        next_way: DynamicLabel,
        denied: DynamicLabel,
    ) -> u32 {
        let start = address(out, base, true);
        // The set is selected by `(vm_addr >> CACHE_SET_SHIFT) % CACHE_SETS`. Shift by less to
        // get the offset of the set instead.
        let shift = MemoryMapping::CACHE_SET_SHIFT
            .checked_sub(CACHE_SET_SIZE.trailing_zeros())
            .unwrap();
        let mask = MemoryMapping::CACHE_SETS
            .checked_sub(1)
            .unwrap()
            .checked_mul(CACHE_SET_SIZE)
            .unwrap();
        x64asm!(out
            // `rax` is free, as `invoke_support` saves `RINSN`.
            ; movsx rax, WORD [RTEMP - 6]
            ; add rax, Rq(reg)
            // One more scratch register, see `access_cached` for where it is restored.
            ; push RTEMP
            ; mov rcx, rax
            ; shr rcx, i8::try_from(shift).unwrap()
            ; and ecx, DWORD i32::try_from(mask).unwrap()
            // `rcx` is the cache entry to look at from here on, see `ENTRY_VM_ADDR`.
            ; add rcx, [DWORD frame_disp!(DWORD memory) + rbp]
            ;; probe_way(out)
            ; jae =>next_way
            ;; access_cached(out, size, access, denied)
        );
        start
    }

    /// The parts of the helpers for an `access` of `size` bytes which do not depend on the
    /// register holding the address.
    ///
    /// Jumps to `failed` if the access fails.
    fn generate_shared(
        out: &mut Asm,
        size: AccessSize,
        access: Access,
        failed: DynamicLabel,
    ) -> Shared {
        let [more_ways, hit, denied, slow] = [(); 4].map(|()| out.new_dynamic_label());
        x64asm!(out
            ; .align 16
            ; =>more_ways
        );
        // The address is to stay in `rax` from here on, so the offset needs another scratch
        // register.
        x64asm!(out; push RMETER);
        for _ in 1..MemoryMapping::CACHE_WAYS {
            x64asm!(out
                ; add rcx, BYTE ENTRY_SIZE
                ; mov rdx, rax
                ; sub rdx, [ DWORD ENTRY_VM_ADDR + rcx ]
                ; cmp rdx, [ DWORD ENTRY_LEN + rcx ]
                ; jb =>hit
            );
        }
        // No cached region contains the address.
        x64asm!(out
            ; pop RMETER
            ; pop RTEMP
            ;; spill_for_host_call(out)
        );
        match access {
            Access::Load(dst) => x64asm!(out
                ; mov rsi, rax
                ; mov rdi, [DWORD frame_disp!(DWORD memory) + rbp]
                ; mov rax, QWORD size.load_first_attempt_uncached() as usize as i64
                ;; debug_assert_sysv64_call_stack_alignment(out)
                ; call rax
                ; cmp dl, HostCallStatus::Ok as i8
                ; jne =>slow
                ;; reload_after_host_call(out)
                // SUBTLE: `dst` may be one of the reloaded registers above, so moving the result
                // of the load into `dst` must come after.
                ; mov Rq(dst), rax
                ; ret
            ),
            Access::Store(src) => x64asm!(out
                // SUBTLE: `rsi` may be `src`, but is also an argument we pass to the sysv64
                // function. The spilling left the BPF registers and `RTEMP` as they were.
                ;;  match src {
                        Some(src) => x64asm!(out; mov rdx, Rq(src)),
                        None => x64asm!(out; movsxd rdx, DWORD [RTEMP - 4]),
                    }
                ; mov rsi, rax
                ; mov rdi, [DWORD frame_disp!(DWORD memory) + rbp]
                ; mov rax, QWORD size.store_first_attempt_uncached() as usize as i64
                ;; debug_assert_sysv64_call_stack_alignment(out)
                ; call rax
                ; test al, al
                ; jz =>slow
                ;; reload_after_host_call(out)
                ; ret
            ),
        }

        x64asm!(out
            ; =>hit
            ; mov rax, rdx
            ; pop RMETER
            ;; access_cached(out, size, access, denied)

            // A cached region contains the address, but the access to it is not allowed. `rax`
            // is the offset of the last byte of the access from the start of the region.
            ; =>denied
            ;; unprobe_way(out)
            ; sub rax, i32::from(size.len().wrapping_sub(1))
            ; pop RTEMP
            ;; spill_for_host_call(out)

            // The first attempt failed. All the registers a host function call would clobber
            // have been spilled.
            ; =>slow
            ; mov rdi, [DWORD frame_disp!(DWORD vm) + rbp]
            ; mov rsi, [ BYTE SPILLED_VM_ADDR + rsp ]
            ; mov rax, [DWORD frame_disp!(DWORD memory_functions) + rbp]
        );
        // The slots of `RMETER` and `RTEMP` are the `MeterSlots`.
        match access {
            Access::Load(dst) => x64asm!(out
                ; lea rdx, [ BYTE SPILLED_METER + rsp ]
                ; mov rax, [ BYTE i8::try_from(size.load_offset()).unwrap() + rax ]
                ;; debug_assert_sysv64_call_stack_alignment(out)
                ; call rax
                // The access violation handler may have changed the memory mapping.
                ; call ->refresh_memory
                ; cmp dl, HostCallStatus::Ok as i8
                ;; reload_after_host_call(out)
                // SUBTLE: same as for the first attempt.
                ; mov Rq(dst), rax
                ; jne =>failed
                ; ret
            ),
            Access::Store(src) => x64asm!(out
                ;;  match src {
                        Some(src) if is_clobbered_by_sysv64(src) => {
                            reload_pushed_for_sysv64_call(out, RDX, src)
                        }
                        Some(src) => x64asm!(out; mov rdx, Rq(src)),
                        None => x64asm!(out
                            ; mov rdx, [ BYTE SPILLED_RTEMP + rsp ]
                            ; movsxd rdx, DWORD [rdx - 4]
                        ),
                    }
                ; lea rcx, [ BYTE SPILLED_METER + rsp ]
                ; mov rax, [ BYTE i8::try_from(size.store_offset()).unwrap() + rax ]
                ;; debug_assert_sysv64_call_stack_alignment(out)
                ; call rax
                // The access violation handler may have changed the memory mapping.
                ; call ->refresh_memory
                ; cmp al, HostCallStatus::Ok as i8
                ;; reload_after_host_call(out)
                ; jne =>failed
                ; ret
            ),
        }
        Shared { more_ways, denied }
    }
}

/// Turn the address in `rax` into its offset from the start of the region of the cache entry at
/// `rcx`. The entry contains the address if that is below (`jb`) the length of the region. An
/// unused entry has no length, so it contains nothing.
fn probe_way(out: &mut Asm) {
    x64asm!(out
        ; sub rax, [ DWORD ENTRY_VM_ADDR + rcx ]
        ; cmp rax, [ DWORD ENTRY_LEN + rcx ]
    );
}

/// Turn the offset in `rax` from the start of the region of the cache entry at `rcx` back into
/// the address.
fn unprobe_way(out: &mut Asm) {
    x64asm!(out; add rax, [ DWORD ENTRY_VM_ADDR + rcx ]);
}

/// Do the `access` of `size` bytes with the cache entry at `rcx`, which contains the address at
/// the offset in `rax` (see [`probe_way`]), then restore `RTEMP` from the stack and return from
/// the helper.
///
/// Jumps to `denied` if the entry does not allow the access, with `rax` advanced to the offset
/// of the last byte of the access.
fn access_cached(out: &mut Asm, size: AccessSize, access: Access, denied: DynamicLabel) {
    // `rax` is at the last byte of the access from here on.
    let last = i32::from(size.len().wrapping_sub(1));
    if last > 0 {
        x64asm!(out
            // The access must end inside of the region. The offset is less than the length of the
            // region, which is no more than `isize::MAX`, so this does not wrap.
            ; add rax, last
            ; cmp rax, [ DWORD ENTRY_LEN + rcx ]
            ; jae =>denied
        );
    }
    if let Access::Store(_) = access {
        x64asm!(out
            ; cmp BYTE [ DWORD ENTRY_WRITABLE + rcx ], BYTE 0
            ; je =>denied
        );
    }
    x64asm!(out; add rax, [ DWORD ENTRY_HOST + rcx ]);
    // Back to the first byte of the access.
    let first = i8::try_from(last).unwrap().wrapping_neg();
    // The scratch registers must not be what is loaded into or stored.
    let is_scratch = |reg: Reg| [RAX, RTEMP].contains(&u8::from(reg));
    match access {
        Access::Load(dst) => {
            assert!(!is_scratch(dst));
            match size {
                AccessSize::B => x64asm!(out; movzx Rd(dst), BYTE [ BYTE first + rax ]),
                AccessSize::H => x64asm!(out; movzx Rd(dst), WORD [ BYTE first + rax ]),
                AccessSize::W => x64asm!(out; mov Rd(dst), DWORD [ BYTE first + rax ]),
                AccessSize::DW => x64asm!(out; mov Rq(dst), QWORD [ BYTE first + rax ]),
            }
        }
        Access::Store(src) => {
            let value = match src {
                Some(src) => {
                    assert!(!is_scratch(src));
                    u8::from(src)
                }
                None => {
                    // The cache entry is not needed anymore. `RTEMP` is in the slot it was
                    // pushed to. The store truncates the immediate to the size of the access, as
                    // `Pod::truncated_from` does.
                    x64asm!(out
                        ; mov rcx, [rsp]
                        ; movsxd rcx, DWORD [rcx - 4]
                    );
                    RCX
                }
            };
            match size {
                AccessSize::B => x64asm!(out; mov BYTE [ BYTE first + rax ], Rb(value)),
                AccessSize::H => x64asm!(out; mov WORD [ BYTE first + rax ], Rw(value)),
                AccessSize::W => x64asm!(out; mov DWORD [ BYTE first + rax ], Rd(value)),
                AccessSize::DW => x64asm!(out; mov QWORD [ BYTE first + rax ], Rq(value)),
            }
        }
    }
    x64asm!(out
        ; pop RTEMP
        ; ret
    );
}

/// Save what a `sysv64` host function call would clobber (cf. [`push_for_sysv64_call`]) and the
/// address of the access in `rax`, see `SPILLED_VM_ADDR`, `SPILLED_RTEMP` and `SPILLED_METER`
/// for where things go.
///
/// Will leave the stack aligned for the call. Does not touch the registers.
fn spill_for_host_call(out: &mut Asm) {
    x64asm!(out
        // Twice, to keep the stack aligned.
        ; push rax
        ; push rax
        ;; push_for_sysv64_call(out)
    );
}

/// Undo [`spill_for_host_call`]. Does not touch the flags or `rax`.
fn reload_after_host_call(out: &mut Asm) {
    x64asm!(out
        ;; pop_after_sysv64_call(out)
        ; lea rsp, [rsp + 16]
    );
}
