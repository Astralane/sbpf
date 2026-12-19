//! The lookup table that the generated code resolves syscalls with.

/// The built-in functions of a loader by key, laid out for the generated code to look one up with
/// a single probe (see `SupportingCode::lookup_syscall` for the machine code, and
/// [`Self::lookup`] for the same in Rust).
///
/// This is a perfect hash table: the multiplier of a multiply-shift hash is chosen such that no
/// two registered keys share a slot. A key is therefore registered if and only if the one slot it
/// hashes to holds it, and looking up an arbitrary (unregistered, possibly hostile) key costs the
/// same as looking up a registered one.
///
/// The table is a flat array of 64-bit words, so that the generated code needs just its address:
///
/// | word       | contents                                                                 |
/// |------------|--------------------------------------------------------------------------|
/// | 0          | the multiplier                                                           |
/// | 1          | the mask, already scaled to a byte offset into the slots                 |
/// | `2 + 2*i`  | slot `i`: the key zero-extended to 64 bits, or [`Self::VACANT`]          |
/// | `3 + 2*i`  | slot `i`: the address of the built-in function, or 0 for a vacant slot   |
///
/// No 32-bit key equals `VACANT`, so vacant slots need no check of their own.
#[derive(PartialEq, Eq)]
pub(crate) struct SyscallTable {
    words: Box<[u64]>,
}

impl SyscallTable {
    /// Offset of the multiplier.
    pub(super) const MULTIPLIER_OFFSET: usize = 0;
    /// Offset of the mask.
    pub(super) const MASK_OFFSET: usize = 8;
    /// Offset of the first slot.
    pub(super) const SLOTS_OFFSET: usize = 16;
    /// Offset of the address of the function within a slot. The key is at offset 0.
    pub(super) const SLOT_FUNCTION_OFFSET: usize = 8;

    const SLOT_SIZE_LOG2: u32 = 4;
    const VACANT: u64 = u64::MAX;
    /// Keeps every offset into the table within what a relocation of the JIT templates can hold
    /// (and the hash, bits `32 + SLOT_SIZE_LOG2..` of a 64-bit product, has more bits than that).
    const MAX_SLOTS_LOG2: u32 = 24;
    /// How many multipliers to try before doubling the number of slots.
    const ATTEMPTS_PER_SIZE: usize = 16;

    /// Build the table for `functions`, the (distinct) keys and the addresses of their functions.
    ///
    /// # Panics
    ///
    /// If there are more functions than any loader could plausibly register (several thousands),
    /// as the table could then need more slots than the hash can address.
    pub(crate) fn new(functions: &[(u32, usize)]) -> Self {
        // Multiply-shift hashing with a random odd multiplier maps two distinct keys to the same
        // one of `m` slots with a probability of at most `2 / m`. With `m >= 2 * n^2` slots the
        // expected number of colliding pairs among `n` keys is thus below a half, which makes at
        // least half of all the multipliers collision free. So the search below is certain to
        // finish at `max_slots_log2` (`multipliers` goes through every odd number), and in
        // practice it does so far earlier, at a size around `n^2 / 4`.
        let count = functions.len() as u64;
        let max_slots_log2 = count
            .saturating_mul(count)
            .saturating_mul(2)
            .max(1)
            .next_power_of_two()
            .trailing_zeros();
        assert!(
            max_slots_log2 <= Self::MAX_SLOTS_LOG2,
            "too many built-in functions"
        );
        let min_slots_log2 = count
            .saturating_mul(2)
            .max(1)
            .next_power_of_two()
            .trailing_zeros();
        let mut multipliers = multipliers();
        for slots_log2 in min_slots_log2..=max_slots_log2 {
            let attempts = if slots_log2 == max_slots_log2 {
                usize::MAX
            } else {
                Self::ATTEMPTS_PER_SIZE
            };
            for multiplier in multipliers.by_ref().take(attempts) {
                if let Some(table) = Self::with_multiplier(functions, slots_log2, multiplier) {
                    return table;
                }
            }
        }
        unreachable!("the last size is tried until it succeeds");
    }

    /// The table with `1 << slots_log2` slots hashed with `multiplier`, unless keys collide.
    fn with_multiplier(
        functions: &[(u32, usize)],
        slots_log2: u32,
        multiplier: u64,
    ) -> Option<Self> {
        let slot_count = 1usize.checked_shl(slots_log2)?;
        let mask = (slot_count.checked_sub(1)? as u64).checked_shl(Self::SLOT_SIZE_LOG2)?;
        let mut words = vec![0; slot_count.checked_mul(2)?.checked_add(2)?];
        let (header, slots) = words.split_at_mut(2);
        header.copy_from_slice(&[multiplier, mask]);
        let slots = slots.as_chunks_mut::<2>().0;
        slots.fill([Self::VACANT, 0]);
        for &(key, function) in functions {
            let index = (Self::hash(key, multiplier, mask) >> Self::SLOT_SIZE_LOG2) as usize;
            let slot = slots.get_mut(index)?;
            if slot[0] != Self::VACANT {
                return None;
            }
            *slot = [u64::from(key), function as u64];
        }
        Some(Self {
            words: words.into_boxed_slice(),
        })
    }

    /// The byte offset from the first slot to the slot of `key`.
    fn hash(key: u32, multiplier: u64, mask: u64) -> u64 {
        (u64::from(key).wrapping_mul(multiplier) >> 32) & mask
    }

    /// The offset in the table of the address of the function registered for `key`, or 0 if
    /// there is none.
    ///
    /// The JIT compiler resolves the syscalls it can with this, see
    /// `TemplateRelocationKind::SyscallFunction`.
    pub(super) fn function_offset(&self, key: u32) -> u32 {
        const {
            assert!(
                SyscallTable::SLOTS_OFFSET + (2 << SyscallTable::MAX_SLOTS_LOG2) * 8
                    <= i32::MAX as usize
            )
        };
        let (header, slots) = self.words.split_at(2);
        let offset = Self::hash(key, header[0], header[1]);
        let registered = slots
            .as_chunks::<2>()
            .0
            .get((offset >> Self::SLOT_SIZE_LOG2) as usize)
            .is_some_and(|slot| slot[0] == u64::from(key));
        if registered {
            (offset as u32)
                .wrapping_add(Self::SLOTS_OFFSET as u32)
                .wrapping_add(Self::SLOT_FUNCTION_OFFSET as u32)
        } else {
            0
        }
    }

    /// The address of the table, for the generated code.
    pub(super) fn as_ptr(&self) -> *const u64 {
        self.words.as_ptr()
    }

    /// The address of the function registered for `key`.
    ///
    /// This is what the generated code does.
    #[cfg(test)]
    pub(crate) fn lookup(&self, key: u32) -> Option<usize> {
        let (header, slots) = self.words.split_at(2);
        let offset = Self::hash(key, header[0], header[1]);
        let slot = slots.as_chunks::<2>().0[(offset >> Self::SLOT_SIZE_LOG2) as usize];
        (slot[0] == u64::from(key)).then_some(slot[1] as usize)
    }
}

/// An endless sequence of odd multipliers that goes through all of them (the state of SplitMix64
/// takes every 64-bit value, and its output function is a bijection).
fn multipliers() -> impl Iterator<Item = u64> {
    let mut state = 0u64;
    std::iter::repeat_with(move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ z >> 31) | 1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ebpf;

    fn check(keys: &[u32]) -> SyscallTable {
        let functions: Vec<(u32, usize)> = keys
            .iter()
            .enumerate()
            .map(|(index, &key)| (key, index.wrapping_add(0x1000)))
            .collect();
        let table = SyscallTable::new(&functions);
        for &(key, function) in &functions {
            assert_eq!(table.lookup(key), Some(function), "key {key:#x}");
            let offset = table.function_offset(key) as usize;
            assert_eq!(offset % 8, 0);
            assert_eq!(table.words[offset / 8], function as u64);
        }
        // Every slot is either vacant or holds one of the functions.
        let occupied = table.words[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|slot| slot[0] != SyscallTable::VACANT)
            .count();
        assert_eq!(occupied, keys.len());
        table
    }

    #[test]
    fn finds_exactly_the_registered_keys() {
        let hashed = |count: u32| -> Vec<u32> {
            (0..count)
                .map(|i| ebpf::hash_symbol_name(&i.to_le_bytes()))
                .collect()
        };
        for count in [0, 1, 2, 3, 7, 50, 64, 200, 1000] {
            let keys = hashed(count);
            let table = check(&keys);
            for probe in hashed(count.saturating_mul(2).saturating_add(64))
                .into_iter()
                .chain([0, 1, u32::MAX])
            {
                if !keys.contains(&probe) {
                    assert_eq!(table.lookup(probe), None, "key {probe:#x}");
                    assert_eq!(table.function_offset(probe), 0, "key {probe:#x}");
                }
            }
        }
    }

    #[test]
    fn handles_structured_keys() {
        // Keys that only differ in few, low or high bits.
        check(&(0..256).collect::<Vec<u32>>());
        check(&(0..256).map(|i| i << 24).collect::<Vec<u32>>());
        check(&(0..32).map(|i| 1 << i).collect::<Vec<u32>>());
        check(&(0..32).map(|i| u32::MAX << i).collect::<Vec<u32>>());
        check(&[0, u32::MAX, 1 << 31, (1 << 31) - 1]);
    }

    #[test]
    fn empty_table_has_no_keys() {
        let table = check(&[]);
        for key in [0, 1, 0x1234_5678, u32::MAX] {
            assert_eq!(table.lookup(key), None);
        }
    }

    #[test]
    fn stays_small_for_a_realistic_loader() {
        let keys: Vec<u32> = (0..64u32)
            .map(|i| ebpf::hash_symbol_name(format!("sol_syscall_{i}").as_bytes()))
            .collect();
        let table = check(&keys);
        assert!(std::mem::size_of_val(&*table.words) <= 64 * 1024);
    }
}
