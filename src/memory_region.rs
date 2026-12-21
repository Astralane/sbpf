//! This module defines memory regions

use crate::{
    aligned_memory::Pod,
    ebpf,
    error::{EbpfError, ProgramResult, StableResult},
    program::SBPFVersion,
    vm::{Config, ContextObject, EncryptedHostAddressToEbpfVm},
};
use std::fmt::Formatter;
use std::{cell::UnsafeCell, fmt, mem, ops::Range, ptr};

/// Types that can be used as backing memory for memory mappings.
///
/// ## Safety
///
/// The implementers must ensure that the returned address and byte length are contained by the
/// implementing type's objects.
pub unsafe trait HostMemoryObject {
    /// The provenance-exposed address in the host address space for this object.
    ///
    /// Normally this is just an address of the pointer.
    fn host(self) -> HostBuffer;
}

/// Types that can be directly mapped into VM memory space should implement this trait.
///
/// The blanket implementations of [`HostMemoryObject`] for `*const T` where `T: VmExposable` allow
/// exposing the implementing types to the guests directly.
pub trait VmExposable {}

/// Types that can be directly and mutably mapped into VM memory space.
///
/// The blanket implementations of [`HostMemoryObject`] for `*mut T` where `T: VmExposableMut` allow
/// mutably exposing the implementing types to the guests directly.
///
/// ## Safety
///
/// The type must not have any invariants that could be broken by the guest's modifications to the
/// data within objects of this type.
pub unsafe trait VmExposableMut {}

unsafe impl VmExposableMut for u8 {}
impl<T: VmExposableMut> VmExposable for T {}

unsafe impl<T: VmExposable> HostMemoryObject for *const T {
    fn host(self) -> HostBuffer {
        HostBuffer::Immutable(ptr::slice_from_raw_parts(
            self.cast(),
            std::mem::size_of::<T>(),
        ))
    }
}

unsafe impl<T: VmExposableMut> HostMemoryObject for *mut T {
    fn host(self) -> HostBuffer {
        HostBuffer::Mutable(ptr::slice_from_raw_parts_mut(
            self.cast(),
            std::mem::size_of::<T>(),
        ))
    }
}

unsafe impl<T: VmExposable> HostMemoryObject for *const [T] {
    fn host(self) -> HostBuffer {
        HostBuffer::Immutable(ptr::slice_from_raw_parts(
            self.cast(),
            self.len().checked_mul(core::mem::size_of::<T>()).unwrap(),
        ))
    }
}

unsafe impl<T: VmExposableMut> HostMemoryObject for *mut [T] {
    fn host(self) -> HostBuffer {
        HostBuffer::Mutable(ptr::slice_from_raw_parts_mut(
            self.cast(),
            self.len().checked_mul(core::mem::size_of::<T>()).unwrap(),
        ))
    }
}

unsafe impl<T: VmExposable, const N: usize> HostMemoryObject for *const [T; N] {
    fn host(self) -> HostBuffer {
        HostBuffer::Immutable(ptr::slice_from_raw_parts(
            self.cast(),
            N.checked_mul(core::mem::size_of::<T>()).unwrap(),
        ))
    }
}

unsafe impl<T: VmExposableMut, const N: usize> HostMemoryObject for *mut [T; N] {
    fn host(self) -> HostBuffer {
        HostBuffer::Mutable(ptr::slice_from_raw_parts_mut(
            self.cast(),
            N.checked_mul(core::mem::size_of::<T>()).unwrap(),
        ))
    }
}

/// Either mutable or immutable slice, returned by [`MemoryRegion::host_buffer`].
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
#[repr(u64)]
pub enum HostBuffer {
    /// The `MemoryRegion` is read-only.
    Immutable(*const [u8]),
    /// The `MemoryRegion` is writable (`AccessType::Store` is permitted.)
    Mutable(*mut [u8]),
}

impl HostBuffer {
    /// The length of this host buffer.
    pub fn len(&self) -> usize {
        match self {
            HostBuffer::Immutable(p) => p.len(),
            HostBuffer::Mutable(p) => p.len(),
        }
    }

    /// `true` if this host buffer has a length of 0.
    pub fn is_empty(&self) -> bool {
        match self {
            HostBuffer::Immutable(p) => p.is_empty(),
            HostBuffer::Mutable(p) => p.is_empty(),
        }
    }

    /// `true` if this is a `HostBuffer::Mutable`.
    pub fn is_mutable(&self) -> bool {
        matches!(self, HostBuffer::Mutable(_))
    }

    /// Make this host buffer mutable.
    ///
    /// # Safety
    ///
    /// This host buffer *must* have been initially constructed with a mutable pointer.
    pub unsafe fn mutable(self) -> Self {
        match self {
            HostBuffer::Immutable(p) => HostBuffer::Mutable(p.cast_mut()),
            HostBuffer::Mutable(_) => self,
        }
    }

    /// Make this host buffer immutable.
    pub fn immutable(self) -> Self {
        match self {
            HostBuffer::Immutable(_) => self,
            HostBuffer::Mutable(p) => Self::Immutable(p.cast_const()),
        }
    }

    /// Subslice this host buffer with the provided range.
    #[inline]
    pub fn get(self, range: std::ops::Range<usize>) -> Option<Self> {
        if range.end > self.len() {
            return None;
        }
        let new_len = range.end.checked_sub(range.start)?;
        unsafe {
            // SAFETY:
            //
            // Contract from `ptr::add`: If the computed offset is non-zero, then self
            // must be derived from a pointer to some allocation, and the entire memory
            // range between self and the result must be in bounds of that allocation.
            // In particular, this range must not "wrap around" the edge of the address
            // space.
            //
            // Evidence: We take care to ensure to only get here if the `begin_offset`
            // (and a stronger condition: `begin_offset + len`) would be within `len()`
            // of the base pointer.
            //
            // Contract from `ptr::add`: The offset in bytes, count * size_of::<T>(),
            // computed on mathematical integers (without "wrapping around"), must fit
            // in an isize.
            //
            // Evidence: Allocation size in Rust, including those of the region backing
            // memory here specifically, may not exceed `isize::MAX` bytes.
            Some(match self {
                HostBuffer::Immutable(p) => HostBuffer::Immutable(ptr::slice_from_raw_parts(
                    p.byte_add(range.start).cast(),
                    new_len,
                )),
                HostBuffer::Mutable(p) => HostBuffer::Mutable(ptr::slice_from_raw_parts_mut(
                    p.byte_add(range.start).cast(),
                    new_len,
                )),
            })
        }
    }

    /// Pointer to a slice of the host memory.
    #[inline(always)]
    pub fn ptr(self) -> *const [u8] {
        match self {
            HostBuffer::Immutable(p) => p,
            HostBuffer::Mutable(p) => p,
        }
    }

    /// Mutble pointer to a slice of the host memory.
    #[inline(always)]
    pub fn ptr_mut(self) -> *mut [u8] {
        match self {
            HostBuffer::Immutable(p) => {
                debug_assert!(false, "ptr_mut, but buffer is immutable");
                p.cast_mut()
            }
            HostBuffer::Mutable(p) => p,
        }
    }
}

unsafe impl HostMemoryObject for HostBuffer {
    fn host(self) -> HostBuffer {
        self
    }
}

/// Memory region for bounds checking and address translation
#[derive(Eq, PartialEq, Clone)]
pub struct MemoryRegion {
    gap_shift: Option<u8>,
    host: HostBuffer,
    /// start virtual address
    vm_addr: u64,
    /// User defined payload for [`ContextObject::handle_access_violation`]
    pub access_violation_handler_payload: Option<u16>,
}

/// Offsets of fields inside [MemoryRegion]
pub enum MemoryRegionField {
    /// MemoryRegion::host.mutable()
    WritableFlag = mem::offset_of!(MemoryRegion, host) as isize,
    /// MemoryRegion::host.ptr()
    HostAddress = 8,
    /// MemoryRegion::host.len()
    Length = 16,
    /// MemoryRegion::vm_addr
    VmAddress = mem::offset_of!(MemoryRegion, vm_addr) as isize,
}

impl MemoryRegion {
    /// Create a VM memory region with host `address` pointing to a `len` bytes of data.
    ///
    /// This region will be made available in the guest at `vm_addr`.
    fn new_internal(host: HostBuffer, vm_addr: u64) -> Self {
        MemoryRegion {
            gap_shift: None,
            host,
            vm_addr,
            access_violation_handler_payload: None,
        }
    }

    /// Creates a new, empty `MemoryRegion`.
    ///
    /// This does not require to provide any backing host memory.
    pub fn new_empty(vm_addr: u64) -> Self {
        const EMPTY: &[u8] = &[];
        Self::new_internal((&raw const *EMPTY).host(), vm_addr)
    }

    /// Creates a new `MemoryRegion` backed by the provided host memory.
    ///
    /// The backing memory must remain allocated for the duration of the returned `MemoryRegion`.
    pub fn new<HO: HostMemoryObject>(host: HO, vm_addr: u64) -> Self {
        Self::new_internal(host.host(), vm_addr)
    }

    /// Redirect this memory region to a different location in host memory.
    ///
    /// Depending on whether `HO` is mutable, the writability of the region is adjusted as well.
    ///
    /// # Safety
    ///
    /// If this `MemoryRegion` is a part of a [`MemoryMapping`] then, after redirection, this region
    /// must adhere to all the same contracts as the `MemoryRegion`s used for
    /// [`MemoryMapping::replace_region`].
    pub unsafe fn redirect<HO: HostMemoryObject>(&mut self, host: HO) {
        self.host = host.host();
    }

    /// Ensure that this memory region is immutable.
    pub fn make_immutable(&mut self) {
        unsafe {
            // SAFETY:
            // Contract from `MemoryRegion::redirect`: memory region must be live for
            // the duration of the mapping.
            //
            // Evidence: Since we aren't changing where the host buffer is pointing at,
            // the condition must already have been satisfied at the time this function was called
            // and thus remains satisfied.
            //
            // Contract from `MemoryRegion::redirect`: For `MemoryRegions` marked writable...
            //
            // Evidence: Memory region is no longer writable.
            self.redirect(self.host_buffer().immutable());
        }
    }

    /// Returns the vm address space covered by this MemoryRegion
    pub fn vm_addr_range(&self) -> Range<u64> {
        let span = (self.len() as u64).saturating_mul(if self.gap_shift.is_some() { 2 } else { 1 });
        self.vm_addr..self.vm_addr.saturating_add(span)
    }

    pub(crate) fn is_agave_stack(&self, size: usize) -> bool {
        self.vm_addr == ebpf::MM_STACK_START && self.gap_shift == Some(12)
            && self.len() == size && self.host.is_mutable()
    }

    /// Construct an Agave stack with alternating data and guard pages.
    pub fn new_gapped<HO: HostMemoryObject>(host: HO, vm_addr: u64, gap: u64) -> Self {
        let mut region = Self::new(host, vm_addr);
        if gap != 0 {
            assert!(gap.is_power_of_two());
            region.gap_shift = Some(gap.trailing_zeros() as u8);
        }
        region
    }

    /// Return the raw slice to the host memory that this memory region points at.
    ///
    /// This can be used to construct a new memory region.
    pub fn host_buffer(&self) -> HostBuffer {
        self.host
    }

    /// Length of this memory region in bytes.
    pub fn len(&self) -> usize {
        self.host.len()
    }

    /// Is the length of this memory region 0 bytes?
    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }

    /// Convert a virtual machine address into a host slice.
    ///
    /// The returned slice will have exactly `len` bytes. If the provided `vm_addr` does not
    /// correlate to a valid subslice of this region, a `None` will be returned.
    #[inline]
    pub(crate) fn vm_to_host_buffer(&self, vm_addr: u64, len: u64) -> Option<HostBuffer> {
        // This can happen if a region starts at an offset from the base region
        // address, as `AlignedMemoryMapping::find_region` selects a region by
        // the upper bits of `vm_addr` alone.
        if vm_addr < self.vm_addr {
            return None;
        }

        let begin_offset = vm_addr.saturating_sub(self.vm_addr);
        if let Some(shift) = self.gap_shift {
            let gap = 1u64 << shift;
            if begin_offset & gap != 0 {
                return None;
            }
            let mask = gap.wrapping_sub(1);
            let offset = ((begin_offset & !mask) >> 1) | (begin_offset & mask);
            return self
                .host
                .get(offset as usize..offset.checked_add(len)? as usize);
        }
        // On 64-bit hosts, the byte bound also proves that adding one cannot overflow.
        if cfg!(target_pointer_width = "64") && len == 1 {
            return if begin_offset < self.host.len() as u64 {
                self.host
                    .get(begin_offset as usize..begin_offset.saturating_add(1) as usize)
            } else {
                None
            };
        }
        if let Some(end_offset) = begin_offset.checked_add(len) {
            return self.host.get(begin_offset as usize..end_offset as usize);
        }
        None
    }

    /// Convert a virtual machine address into a host slice if the access type is permitted.
    ///
    /// See [`Self::vm_to_host_buffer`].
    #[inline(always)]
    fn map_fast(&self, access_type: AccessType, vm_addr: u64, len: u64) -> Option<HostBuffer> {
        if self.host.is_mutable() || access_type != AccessType::Store {
            self.vm_to_host_buffer(vm_addr, len)
        } else {
            None
        }
    }
}

impl fmt::Debug for MemoryRegion {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let vm_addr = self.vm_addr_range();
        let (host_addr, len, writable) = match self.host {
            HostBuffer::Immutable(p) => (p.addr() as u64, p.len() as u64, false),
            HostBuffer::Mutable(p) => (p.addr() as u64, p.len() as u64, true),
        };
        write!(
            f,
            "host_addr: {:#x?}-{:#x?}, vm_addr: {:#x?}-{:#x?}, len: {}, writable: {}, payload {:?}",
            host_addr,
            host_addr.saturating_add(len),
            vm_addr.start,
            vm_addr.end,
            len,
            writable,
            self.access_violation_handler_payload,
        )
    }
}

impl std::cmp::PartialOrd for MemoryRegion {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::cmp::Ord for MemoryRegion {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.vm_addr.cmp(&other.vm_addr)
    }
}

/// Type of memory access
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AccessType {
    /// Read
    Load,
    /// Write
    Store,
}

impl std::fmt::Display for AccessType {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Self::Load => "reading",
            Self::Store => "writing",
        })
    }
}

/// Memory mapping that uses the upper half of an address to identify the
/// underlying memory region.
#[derive(Debug)]
pub struct AlignedMemoryMapping {
    regions: Vec<MemoryRegion>,
    virtual_address_bits: u32,
}

impl AlignedMemoryMapping {
    /// Creates a new initialized MemoryMapping structure from the given regions
    ///
    /// # Safety
    ///
    /// Refer to [`MemoryMapping::get_regions_mut`].
    pub unsafe fn new(regions: Vec<MemoryRegion>, region_size: usize) -> Result<Self, EbpfError> {
        let mut mapping = Self::new_uninitialized(regions, region_size);
        mapping.initialize()?;
        Ok(mapping)
    }

    /// Create an uninitialized MemoryMapping
    ///
    /// # Safety
    ///
    /// Refer to [`MemoryMapping::get_regions_mut`].
    pub unsafe fn new_uninitialized(regions: Vec<MemoryRegion>, region_size: usize) -> Self {
        debug_assert!(region_size.is_multiple_of(2));
        let virtual_address_bits = region_size.trailing_zeros();
        Self {
            regions,
            virtual_address_bits,
        }
    }

    /// Initialize the memory mapping by sorting its regions and filling gaps
    pub fn initialize(&mut self) -> Result<(), EbpfError> {
        static EMPTY_SLICE: &[u8] = &[];
        self.regions.sort();
        let mut expected_region_index = 0;
        while expected_region_index < self.regions.len() {
            let actual_region_index = self
                .regions
                .get(expected_region_index)
                .unwrap()
                .vm_addr
                .checked_shr(self.virtual_address_bits)
                .unwrap_or(0) as usize;
            if actual_region_index > expected_region_index {
                self.regions.insert(
                    expected_region_index,
                    MemoryRegion::new(
                        &raw const *EMPTY_SLICE,
                        (expected_region_index as u64)
                            .checked_shl(self.virtual_address_bits)
                            .unwrap_or(u64::MAX),
                    ),
                );
            } else if actual_region_index < expected_region_index {
                return Err(EbpfError::InvalidMemoryRegion(actual_region_index));
            }
            expected_region_index = expected_region_index.saturating_add(1);
        }

        Ok(())
    }

    /// Returns the `MemoryRegion` which may contain the given address.
    #[inline(always)]
    pub fn find_region(&self, vm_addr: u64) -> Option<(usize, &MemoryRegion)> {
        let index = vm_addr.wrapping_shr(self.virtual_address_bits) as usize;
        if index < self.regions.len() {
            // Safety: bounds check above
            let region = unsafe { self.regions.get_unchecked(index) };
            return Some((index, region));
        }
        None
    }

    /// Replaces the `MemoryRegion` at the given index
    ///
    /// # Safety
    ///
    /// Refer to [`MemoryMapping::get_regions_mut`].
    #[inline(always)]
    pub unsafe fn replace_region(
        &mut self,
        index: usize,
        region: MemoryRegion,
    ) -> Result<(), EbpfError> {
        let begin_index = region
            .vm_addr
            .checked_shr(self.virtual_address_bits)
            .unwrap_or(0) as usize;
        let end_index = region
            .vm_addr
            .saturating_add((region.len() as u64).saturating_sub(1))
            .checked_shr(self.virtual_address_bits)
            .unwrap_or(0) as usize;
        if begin_index != index || end_index != index {
            return Err(EbpfError::InvalidMemoryRegion(index));
        }
        self.regions[index] = region;
        Ok(())
    }
}

/// Exact `vm_addr => region index` lookup for sorted region start addresses.
///
/// Answers "how many regions start at or below `vm_addr`", which identifies the last region
/// starting at or below `vm_addr` (the only region which may contain it). The answer depends
/// only on the start addresses of the regions, which can not change without re-initializing the
/// mapping, so it stays valid when regions are resized or redirected.
///
/// The address space is split into 4 GiB slabs (`vm_addr >> 32`, which is how the rodata, stack,
/// heap and input sections are laid out). Every slab has a small table of equally sized
/// power-of-two buckets, covering the start addresses in that slab. A table entry holds the
/// number of regions starting at or below the first address of its bucket, thus two consecutive
/// entries bracket the answer for all addresses in a bucket and typically are zero or one apart.
///
/// Layouts which would need too many slabs (very sparse ones) use a binary search instead.
#[derive(Debug, Default)]
struct RegionIndex {
    /// Region start addresses in ascending order (same order as the regions)
    starts: Vec<u64>,
    /// `slab_count` slab headers of `SLAB_HEADER_LEN` entries each, followed by the bucket
    /// tables of all the slabs. A bucket table has one entry per bucket and a final entry with
    /// the number of regions starting at or below the last address of the slab.
    table: Vec<u32>,
    /// Number of slabs which have a header and a bucket table
    slab_count: u64,
    /// The layout has no slab tables, all lookups use a binary search
    sparse: bool,
}

impl RegionIndex {
    /// log2 of the slab size
    const SLAB_SHIFT: u32 = 32;
    /// Header layout: bucket shift, index of the last bucket, offset of the bucket table
    const SLAB_HEADER_LEN: usize = 3;
    /// Slab tables are used if the layout needs at most this many slabs more than twice the
    /// number of regions.
    const MAX_EXTRA_SLABS: u64 = 8;
    /// Maximum number of regions for which slab tables are used
    const MAX_INDEXED_REGIONS: usize = 1 << 24;
    /// Maximum distance of two consecutive bucket table entries resolved without a binary search
    const MAX_LINEAR_SCAN: usize = 4;

    /// Removes all start addresses, every lookup returns 0 afterwards.
    fn clear(&mut self) {
        self.starts.clear();
        self.table.clear();
        self.slab_count = 0;
        self.sparse = false;
    }

    /// Builds the index, `starts` must be in ascending order.
    #[allow(clippy::arithmetic_side_effects)]
    fn build(&mut self, starts: impl Iterator<Item = u64>) {
        self.clear();
        self.starts.extend(starts);
        debug_assert!(self.starts.windows(2).all(|pair| pair[0] <= pair[1]));
        let number_of_regions = self.starts.len();
        let Some(last_start) = self.starts.last() else {
            return;
        };
        let slab_count = (last_start >> Self::SLAB_SHIFT) + 1;
        if number_of_regions > Self::MAX_INDEXED_REGIONS
            || slab_count > (number_of_regions as u64) * 2 + Self::MAX_EXTRA_SLABS
        {
            self.sparse = true;
            return;
        }
        // Every slab has a header and at least two bucket table entries, and all slabs together
        // have less than four buckets per region on top of that.
        self.table
            .reserve(slab_count as usize * (Self::SLAB_HEADER_LEN + 2) + number_of_regions * 4);
        self.table
            .resize(slab_count as usize * Self::SLAB_HEADER_LEN, 0);
        let mut begin = 0;
        for slab in 0..slab_count {
            let mut end = begin;
            while end < number_of_regions && self.starts[end] >> Self::SLAB_SHIFT == slab {
                end += 1;
            }
            let slab_base = slab << Self::SLAB_SHIFT;
            let (bucket_shift, bucket_count) = if end - begin <= 1 {
                // One bucket spanning the entire slab
                (Self::SLAB_SHIFT, 1)
            } else {
                // Two buckets per region on average. The buckets are as small as possible while
                // still covering all start addresses in the slab. Addresses beyond the last
                // start address are clamped into the last bucket.
                let bucket_count = ((end - begin) * 2).next_power_of_two();
                let start_bits = u64::BITS - (self.starts[end - 1] - slab_base).leading_zeros();
                (
                    start_bits.saturating_sub(bucket_count.trailing_zeros()),
                    bucket_count,
                )
            };
            let header = slab as usize * Self::SLAB_HEADER_LEN;
            self.table[header] = bucket_shift;
            self.table[header + 1] = bucket_count as u32 - 1;
            self.table[header + 2] = self.table.len() as u32;
            // An entry is the index of the first region which starts above the first address
            // of its bucket, that is the first region whose start address rounded up to a
            // bucket boundary is in a later bucket.
            let bucket_table = self.table.len();
            self.table
                .resize(bucket_table + bucket_count + 1, end as u32);
            let mut bucket = 0;
            for index in begin..end {
                let slab_offset = self.starts[index] - slab_base;
                let next_bucket =
                    ((slab_offset + ((1u64 << bucket_shift) - 1)) >> bucket_shift) as usize;
                if next_bucket > bucket {
                    self.table[bucket_table + bucket..bucket_table + next_bucket]
                        .fill(index as u32);
                    bucket = next_bucket;
                }
            }
            begin = end;
        }
        debug_assert_eq!(begin, number_of_regions);
        self.slab_count = slab_count;
    }

    /// Returns the number of start addresses which are less than or equal to `vm_addr`.
    #[inline(always)]
    fn count_at_or_below(&self, vm_addr: u64) -> usize {
        match self.count_at_or_below_in_slab(vm_addr) {
            Some(count) => count,
            None => self.count_at_or_below_without_slab(vm_addr),
        }
    }

    /// Same as [`Self::count_at_or_below`] for addresses in a slab with a bucket table, `None`
    /// for all other addresses.
    #[allow(clippy::arithmetic_side_effects)]
    #[inline(always)]
    fn count_at_or_below_in_slab(&self, vm_addr: u64) -> Option<usize> {
        let slab = vm_addr >> Self::SLAB_SHIFT;
        if slab >= self.slab_count {
            return None;
        }
        // Safety:
        // build() created a header for every slab below slab_count, and a bucket table of
        // (last_bucket + 2) entries at bucket_table for each of them. bucket is clamped to
        // last_bucket. All bucket table entries are at most starts.len() and are ascending, so
        // (count < upper_bound) implies that count is a valid index into starts.
        unsafe {
            let header = slab as usize * Self::SLAB_HEADER_LEN;
            let bucket_shift = *self.table.get_unchecked(header);
            let last_bucket = *self.table.get_unchecked(header + 1) as u64;
            let bucket_table = *self.table.get_unchecked(header + 2) as usize;
            let slab_offset = vm_addr & ((1u64 << Self::SLAB_SHIFT) - 1);
            let bucket = (slab_offset >> bucket_shift).min(last_bucket) as usize;
            let lower_bound = *self.table.get_unchecked(bucket_table + bucket) as usize;
            let upper_bound = *self.table.get_unchecked(bucket_table + bucket + 1) as usize;
            if upper_bound - lower_bound > Self::MAX_LINEAR_SCAN {
                return Some(
                    lower_bound
                        + self
                            .starts
                            .get_unchecked(lower_bound..upper_bound)
                            .partition_point(|start| *start <= vm_addr),
                );
            }
            // The answer is in lower_bound..=upper_bound and these are usually equal or one
            // apart.
            let mut count = lower_bound;
            while count < upper_bound && *self.starts.get_unchecked(count) <= vm_addr {
                count += 1;
            }
            Some(count)
        }
    }

    /// Same as [`Self::count_at_or_below`] for addresses in a slab without a bucket table.
    #[inline(never)]
    fn count_at_or_below_without_slab(&self, vm_addr: u64) -> usize {
        if self.sparse {
            self.starts.partition_point(|start| *start <= vm_addr)
        } else {
            // All regions start in a lower slab
            self.starts.len()
        }
    }
}

/// Returns a value which no other call in this process returns (and which is never zero)
fn next_generation() -> u64 {
    use std::{
        cell::Cell,
        sync::atomic::{AtomicU64, Ordering},
    };
    // Every thread takes whole blocks from the global counter, so that this stays cheap and
    // does not bounce a cache line between threads which set up mappings concurrently.
    const BLOCK_SIZE: u64 = 1 << 16;
    static NEXT_BLOCK: AtomicU64 = AtomicU64::new(BLOCK_SIZE);
    thread_local! {
        static NEXT: Cell<u64> = const { Cell::new(0) };
    }
    NEXT.with(|next| {
        let mut generation = next.get();
        if generation % BLOCK_SIZE == 0 {
            generation = NEXT_BLOCK.fetch_add(BLOCK_SIZE, Ordering::Relaxed);
        }
        next.set(generation.wrapping_add(1));
        generation
    })
}

/// Legacy Agave account copy-on-write callback.
pub type AccessViolationHandler = Box<dyn Fn(&mut MemoryRegion, u64, AccessType, u64, u64)>;

/// Maps virtual memory to host memory, finding regions with a slab-bucketed region index
/// and a set-associative translation cache.
pub struct MemoryMapping {
    account_write_handler: Option<AccessViolationHandler>,
    initialized: bool,
    /// Executable sbpf_version
    sbpf_version: SBPFVersion,
    max_call_depth: i64,
    stack_frame_size: i64,
    /// See [`Self::generation`]
    generation: u64,

    /// Cache of recent vm_addr => host memory translations.
    cache: UnsafeCell<MappingCache>,
    /// Finds the region index for a vm_addr.
    region_index: RegionIndex,

    regions: Box<[MemoryRegion]>,
}

impl fmt::Debug for MemoryMapping {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryMapping")
            .field("max_call_depth", &self.max_call_depth)
            .field("stack_frame_size", &self.stack_frame_size)
            .field("sbpf_version", &self.sbpf_version)
            .field("regions", &self.regions)
            .field("cache", &self.cache)
            .finish()
    }
}

impl MemoryMapping {
    /// # Safety
    /// See [Self::from_regions]. The regions must remain valid until replaced.
    pub unsafe fn new(
        regions: Vec<MemoryRegion>,
        config: &Config,
        version: SBPFVersion,
    ) -> Result<Self, EbpfError> {
        unsafe { Self::from_regions(regions, config, version) }
    }

    /// # Safety
    /// See [Self::from_regions]. The handler must preserve the region invariants.
    pub unsafe fn new_with_access_violation_handler(
        regions: Vec<MemoryRegion>,
        config: &Config,
        version: SBPFVersion,
        handler: AccessViolationHandler,
    ) -> Result<Self, EbpfError> {
        let mut mapping = unsafe { Self::new_uninitialized(regions, config, version, handler) };
        mapping.initialize()?;
        Ok(mapping)
    }

    /// # Safety
    /// See [Self::new_with_access_violation_handler]. Call initialize before use.
    pub unsafe fn new_uninitialized(
        regions: Vec<MemoryRegion>,
        config: &Config,
        version: SBPFVersion,
        handler: AccessViolationHandler,
    ) -> Self {
        let mut mapping = Self::empty_regions(0, config, version);
        mapping.regions = regions.into_boxed_slice();
        mapping.initialized = false;
        mapping.account_write_handler = Some(handler);
        mapping
    }

    pub(crate) fn invoke_account_write_handler(
        &self,
        region: &mut MemoryRegion,
        max_len: u64,
        access: AccessType,
        addr: u64,
        len: u64,
    ) {
        if let Some(handler) = &self.account_write_handler {
            handler(region, max_len, access, addr, len);
        }
    }

    /// Retry denied accesses through Agave's account write handler.
    #[inline(always)]
    pub fn map_with_access_violation_handler(
        &mut self,
        access_type: AccessType,
        vm_addr: u64,
        len: u64,
    ) -> StableResult<HostBuffer, EbpfError> {
        debug_assert!(self.initialized);
        match self.find_region(vm_addr) {
            Some((_index, region))
                if region.host_buffer().is_mutable() || access_type != AccessType::Store =>
            {
                if let Some(host_buffer) = region.vm_to_host_buffer(vm_addr, len) {
                    return StableResult::Ok(host_buffer);
                }
            }
            _ => (),
        }
        // The slow path is out of line, so that the code in there doesn't make the callers of the
        // fast path save and restore registers they otherwise do not need to. Note, that a single
        // call site for the cold path matters. Split it up and LLVM merges their results with the
        // fast path's through the stack.
        self.invoke_access_violation_handler_then_map(access_type, vm_addr, len)
    }

    // `#[cold]`, `#[inline(never)]` have been experimentally determined to improve mapping function
    // throughput.
    // In the future using a `rust-cold` calling convention would help this further.
    #[cold]
    #[inline(never)]
    fn invoke_access_violation_handler_then_map(
        &mut self,
        access_type: AccessType,
        vm_addr: u64,
        len: u64,
    ) -> StableResult<HostBuffer, EbpfError> {
        let regions = self.get_regions();
        let Some((region_index, region)) = self.find_region(vm_addr) else {
            debug_assert!(self.find_region(vm_addr).is_none());
            return StableResult::Err(self.generate_access_violation_for(
                None,
                access_type,
                vm_addr,
                len,
            ));
        };
        let mut region = region.clone();
        let max_len = regions
            .get(region_index.saturating_add(1))
            .map_or(u64::MAX, |next_region| next_region.vm_addr)
            .saturating_sub(region.vm_addr);
        self.invoke_account_write_handler(&mut region, max_len, access_type, vm_addr, len);
        if region.host_buffer().is_mutable() || access_type != AccessType::Store {
            if let Some(host_buffer) = region.vm_to_host_buffer(vm_addr, len) {
                if let Err(err) = unsafe { self.replace_region(region_index, region) } {
                    return StableResult::Err(err);
                }
                return StableResult::Ok(host_buffer);
            }
        }
        // The handler did not change the region in the mapping, so the original one still applies.
        let region = self.get_regions().get(region_index);
        StableResult::Err(self.generate_access_violation_for(region, access_type, vm_addr, len))
    }
    /// Offset to the word containing the pointer to `[MemoryRegion]`.
    #[cfg_attr(
        not(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64")),
        expect(dead_code)
    )]
    pub(crate) const REGIONS_OFFSET: usize = mem::offset_of!(MemoryMapping, regions);

    /// Offset of the field behind [`Self::generation`] for the JIT
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) const GENERATION_OFFSET: usize = mem::offset_of!(MemoryMapping, generation);

    /// Offset of the sets of the translation cache, for generated code which probes it without
    /// calling into [`Self::load_first_attempt`] or [`Self::store_first_attempt`].
    ///
    /// The sets are `[[CacheEntryLayout; CACHE_WAYS]; CACHE_SETS]`, see [`CacheEntryLayout`]
    /// for the entries. The set of an address is `(vm_addr >> CACHE_SET_SHIFT) % CACHE_SETS`
    /// and its ways have to be probed front to back. An address which is not found has to be
    /// handed to [`Self::load_first_attempt_uncached`] or
    /// [`Self::store_first_attempt_uncached`]. The cache must be probed anew for every access,
    /// as anything which runs in between may flush or repopulate it or replace the entire
    /// mapping.
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) const CACHE_SETS_OFFSET: usize =
        mem::offset_of!(MemoryMapping, cache) + mem::offset_of!(MappingCache, sets);
    /// See [`Self::CACHE_SETS_OFFSET`]
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) const CACHE_SETS: usize = MappingCache::SETS;
    /// See [`Self::CACHE_SETS_OFFSET`]
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) const CACHE_WAYS: usize = MappingCache::WAYS;
    /// See [`Self::CACHE_SETS_OFFSET`]
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) const CACHE_SET_SHIFT: u32 = MappingCache::CHUNK_SHIFT;

    /// Creates an initialized mapping of `len` empty regions.
    ///
    /// Each region is placed at the start of their corresponding aligned slot.
    pub fn empty_regions(len: usize, config: &Config, sbpf_version: SBPFVersion) -> Self {
        debug_assert!(config.aligned_region_size.is_power_of_two());
        let virtual_address_bits = config.aligned_region_size.trailing_zeros();
        let regions = (0..len)
            .map(|index| MemoryRegion::new_empty((index as u64).wrapping_shl(virtual_address_bits)))
            .collect::<Box<[_]>>();
        let mut mapping = Self {
            account_write_handler: None,
            initialized: true,
            sbpf_version,
            max_call_depth: config.max_call_depth as i64,
            stack_frame_size: config.stack_frame_size as i64,
            generation: next_generation(),
            cache: UnsafeCell::new(MappingCache::new()),
            region_index: RegionIndex::default(),
            regions,
        };
        // The regions are sorted and do not overlap by construction.
        mapping
            .region_index
            .build(mapping.regions.iter().map(|region| region.vm_addr));
        mapping
    }

    /// Creates a mapping of `regions`.
    ///
    /// This is a convenience wrapper over [`Self::new`], with the regions set to `regions`.
    /// The produced `MemoryMapping` is `initialized` and can be used right away.
    ///
    /// # Safety
    ///
    /// Refer to [`Self::get_regions_mut`].
    pub unsafe fn from_regions(
        regions: Vec<MemoryRegion>,
        config: &Config,
        sbpf_version: SBPFVersion,
    ) -> Result<Self, EbpfError> {
        let mut mapping = Self::empty_regions(regions.len(), config, sbpf_version);
        // SAFETY: contract delegated to caller.
        unsafe { mapping.get_regions_mut().clone_from_slice(&regions) }
        mapping.initialize()?;
        Ok(mapping)
    }

    /// Map virtual memory to host memory.
    #[inline(always)]
    pub fn map(
        &self,
        access_type: AccessType,
        vm_addr: u64,
        len: u64,
    ) -> StableResult<HostBuffer, EbpfError> {
        match self.map_fast(access_type, vm_addr, len) {
            Some(host_buffer) => StableResult::Ok(host_buffer),
            None => StableResult::Err(self.map_error(access_type, vm_addr, len)),
        }
    }

    /// The error for why previous [`MemoryMapping::map_fast`] call returned `None` with the
    /// provided arguments.
    #[cold]
    fn map_error(&self, access_type: AccessType, vm_addr: u64, len: u64) -> EbpfError {
        let region = self.find_region(vm_addr).map(|(_index, region)| region);
        self.generate_access_violation_for(region, access_type, vm_addr, len)
    }

    /// Returns the cached translation of the region which contains `vm_addr`.
    #[inline(always)]
    fn find_cached(&self, vm_addr: u64) -> Option<&MappingCacheEntry> {
        // Safety:
        // &mut references to the mapping cache are only created internally from methods that do not
        // invoke each other and do not return references into the cache. MemoryMapping is !Sync,
        // so there is no &mut reference to the cache while the one below is alive.
        unsafe { &*self.cache.get() }.find(vm_addr)
    }

    /// Returns the cache entry of the region which contains `vm_addr`.
    ///
    /// This only handles the common case of an address inside of a region and in a slab with a
    /// bucket table, so that it compiles to a leaf function. Returns `None` in all other cases
    /// which have to be handled by [`Self::find_region`] instead.
    #[allow(clippy::arithmetic_side_effects)]
    #[inline(always)]
    fn cache_entry_in_slab(&self, vm_addr: u64) -> Option<MappingCacheEntry> {
        let count = self.region_index.count_at_or_below_in_slab(vm_addr)?;
        if count == 0 {
            return None;
        }
        // Safety:
        // Same as in find_region()
        let region = unsafe { self.regions.get_unchecked(count - 1) };
        if region.gap_shift.is_some() {
            return None;
        }
        let entry = MappingCacheEntry::new(region);
        entry.contains(vm_addr).then_some(entry)
    }

    /// Caches the region which contains `vm_addr` (see [`MappingCacheEntry::is_cacheable`])
    /// and returns its cache entry.
    ///
    /// Returns `None` in the cases [`Self::cache_entry_in_slab`] does not handle, which are left
    /// to [`Self::find_region_and_cache`].
    ///
    /// `vm_addr` should not be in the cache already, or its region ends up in there twice.
    #[inline(always)]
    fn cache_region_in_slab(&self, vm_addr: u64) -> Option<MappingCacheEntry> {
        let entry = self.cache_entry_in_slab(vm_addr)?;
        if entry.is_cacheable() {
            // Safety:
            // Same as in find_cached(), the reference is dropped before returning.
            unsafe { &mut *self.cache.get() }.insert(vm_addr, entry);
        }
        Some(entry)
    }

    /// Returns the `MemoryRegion` which may contain the given address, and caches it if it does.
    ///
    /// `vm_addr` should not be in the cache already, or its region ends up in there twice.
    #[allow(clippy::arithmetic_side_effects)]
    #[inline(always)]
    fn find_region_and_cache(&self, vm_addr: u64) -> Option<&MemoryRegion> {
        let (_index, region) = self.find_region(vm_addr)?;
        if region.gap_shift.is_some() {
            return Some(region);
        }
        let entry = MappingCacheEntry::new(region);
        if entry.contains(vm_addr) && entry.is_cacheable() {
            // Safety:
            // Same as in find_cached(), the reference is dropped before returning.
            unsafe { &mut *self.cache.get() }.insert(vm_addr, entry);
        }
        Some(region)
    }

    /// Same as [`MemoryMapping::map`], with simpler ABI.
    #[inline(always)]
    fn map_fast(&self, access_type: AccessType, vm_addr: u64, len: u64) -> Option<HostBuffer> {
        debug_assert!(self.initialized);
        match self.find_cached(vm_addr) {
            Some(entry) => entry.map_fast(access_type, vm_addr, len),
            None => self.map_fast_cache_miss(access_type, vm_addr, len),
        }
    }

    /// Continuation of [`MemoryMapping::map_fast`] for addresses which are not in the cache.
    // This is out of line and a tail call, so that the callers of map_fast() do not need a stack
    // frame in case of a cache hit. In turn, this only handles what can be done without calling
    // another function and leaves the rest to map_fast_uncommon().
    #[inline(never)]
    fn map_fast_cache_miss(
        &self,
        access_type: AccessType,
        vm_addr: u64,
        len: u64,
    ) -> Option<HostBuffer> {
        match self.cache_region_in_slab(vm_addr) {
            Some(entry) => entry.map_fast(access_type, vm_addr, len),
            None => self.map_fast_uncommon(access_type, vm_addr, len),
        }
    }

    /// Continuation of [`MemoryMapping::map_fast_cache_miss`] for addresses which are not inside
    /// of a region or need a binary search to find their region.
    #[inline(never)]
    fn map_fast_uncommon(
        &self,
        access_type: AccessType,
        vm_addr: u64,
        len: u64,
    ) -> Option<HostBuffer> {
        self.find_region_and_cache(vm_addr)?
            .map_fast(access_type, vm_addr, len)
    }

    /// Loads `size_of::<T>()` bytes at the given guest address without invoking the
    /// access violation handler.
    ///
    /// Returns `None` if the access is not allowed. [`Self::load_second_attempt`] may still succeed
    /// and will return an appropriate error for the guest.
    #[inline]
    pub fn load_first_attempt<T: Pod + Into<u64>>(&mut self, vm_addr: u64) -> Option<u64> {
        let len = mem::size_of::<T>() as u64;
        debug_assert!(len <= mem::size_of::<u64>() as u64);
        debug_assert!(self.initialized);
        let buf = match self.find_cached(vm_addr) {
            Some(entry) => entry.map_fast(AccessType::Load, vm_addr, len)?,
            None => return self.load_first_attempt_cache_miss::<T>(vm_addr),
        };
        Some(unsafe { ptr::read_unaligned::<T>(buf.ptr().cast()) }.into())
    }

    /// Same as [`Self::load_first_attempt`], for a caller which has probed the cache itself
    /// (see [`Self::CACHE_SETS_OFFSET`]) and did not find `vm_addr` in there.
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    #[inline]
    pub(crate) fn load_first_attempt_uncached<T: Pod + Into<u64>>(
        &mut self,
        vm_addr: u64,
    ) -> Option<u64> {
        let len = mem::size_of::<T>() as u64;
        debug_assert!(len <= mem::size_of::<u64>() as u64);
        debug_assert!(self.initialized);
        debug_assert!(self.find_cached(vm_addr).is_none());
        self.load_first_attempt_cache_miss::<T>(vm_addr)
    }

    /// Continuation of [`MemoryMapping::load_first_attempt`], see
    /// [`MemoryMapping::map_fast_cache_miss`].
    #[inline(never)]
    fn load_first_attempt_cache_miss<T: Pod + Into<u64>>(&self, vm_addr: u64) -> Option<u64> {
        let len = mem::size_of::<T>() as u64;
        let buf = match self.cache_region_in_slab(vm_addr) {
            Some(entry) => entry.map_fast(AccessType::Load, vm_addr, len),
            None => self.map_fast_uncommon(AccessType::Load, vm_addr, len),
        }?;
        Some(unsafe { ptr::read_unaligned::<T>(buf.ptr().cast()) }.into())
    }

    /// Pure-leaf slab fast path for Aviary's cold `MappingCache` miss trampoline (`width` in
    /// `{1, 2, 4, 8}`). Performs zero function calls so LLVM shrink-wraps the caller to a
    /// leaf function with minimal/zero stack traffic.
    ///
    /// When `mru_slot` is `Some` and the resolved entry is cacheable, updates `*mru_slot`
    /// directly in-place with `[vm_addr, len, len_w, host]`.
    #[inline(always)]
    pub(crate) fn load_first_attempt_aviary_slab(
        &mut self,
        vm_addr: u64,
        width: u64,
        mru_slot: Option<&mut [u64; 4]>,
    ) -> Option<u64> {
        debug_assert!(matches!(width, 1 | 2 | 4 | 8));
        debug_assert!(self.initialized);
        let entry = self.cache_entry_in_slab(vm_addr)?;
        let buf = entry.map_fast(AccessType::Load, vm_addr, width)?;
        if entry.is_cacheable() {
            // Safety: same contract as `cache_region_in_slab()`.
            unsafe { &mut *self.cache.get() }.insert(vm_addr, entry);
            if let Some(slot) = mru_slot {
                if (entry.vm_addr >> 32) == 4
                    && ((entry.vm_addr.saturating_add(entry.len).saturating_sub(1)) >> 32) == 4
                {
                    let lw = if entry.writable { entry.len } else { 0 };
                    *slot = [entry.vm_addr, entry.len, lw, entry.host as u64];
                }
            }
        }
        let ptr = buf.ptr();
        let val = unsafe {
            match width {
                8 => ptr::read_unaligned::<u64>(ptr.cast()),
                4 => ptr::read_unaligned::<u32>(ptr.cast()) as u64,
                1 => *ptr.cast::<u8>() as u64,
                _ => ptr::read_unaligned::<u16>(ptr.cast()) as u64,
            }
        };
        Some(val)
    }

    /// Cold continuation of [`Self::load_first_attempt_aviary_slab`] for regions outside the
    /// fast slab index (e.g., >5-region bucket or unmapped address).
    #[cold]
    #[inline(never)]
    pub(crate) fn load_first_attempt_aviary_uncommon(
        &mut self,
        vm_addr: u64,
        width: u64,
    ) -> Option<u64> {
        if self.cache_entry_in_slab(vm_addr).is_some() {
            // Slab found the region but `map_fast` rejected it (OOB/cross-region);
            // go straight to `load_second_attempt` without inserting a duplicate cache entry.
            return None;
        }
        let buf = self.map_fast_uncommon(AccessType::Load, vm_addr, width)?;
        let ptr = buf.ptr();
        let val = unsafe {
            match width {
                8 => ptr::read_unaligned::<u64>(ptr.cast()),
                4 => ptr::read_unaligned::<u32>(ptr.cast()) as u64,
                1 => *ptr.cast::<u8>() as u64,
                _ => ptr::read_unaligned::<u16>(ptr.cast()) as u64,
            }
        };
        Some(val)
    }

    /// Stores `value` at the given guest address without invoking the access violation handler.
    ///
    /// Returns `true` if store succeeded. [`Self::store_second_attempt`] may still succeed even if
    /// `false` is returned.
    #[inline]
    pub fn store_first_attempt<T: Pod>(&mut self, value: T, vm_addr: u64) -> bool {
        let len = mem::size_of::<T>() as u64;
        debug_assert!(len <= mem::size_of::<u64>() as u64);
        debug_assert!(self.initialized);
        let buf = match self.find_cached(vm_addr) {
            Some(entry) => entry.map_fast(AccessType::Store, vm_addr, len),
            None => return self.store_first_attempt_cache_miss(value, vm_addr),
        };
        let Some(buf) = buf else {
            return false;
        };
        unsafe { ptr::write_unaligned::<T>(buf.ptr_mut().cast(), value) };
        true
    }

    /// Same as [`Self::store_first_attempt`], for a caller which has probed the cache itself
    /// (see [`Self::CACHE_SETS_OFFSET`]) and did not find `vm_addr` in there.
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    #[inline]
    pub(crate) fn store_first_attempt_uncached<T: Pod>(&mut self, value: T, vm_addr: u64) -> bool {
        let len = mem::size_of::<T>() as u64;
        debug_assert!(len <= mem::size_of::<u64>() as u64);
        debug_assert!(self.initialized);
        debug_assert!(self.find_cached(vm_addr).is_none());
        self.store_first_attempt_cache_miss(value, vm_addr)
    }

    /// Continuation of [`MemoryMapping::store_first_attempt`], see
    /// [`MemoryMapping::map_fast_cache_miss`].
    #[inline(never)]
    fn store_first_attempt_cache_miss<T: Pod>(&self, value: T, vm_addr: u64) -> bool {
        let len = mem::size_of::<T>() as u64;
        let Some(buf) = (match self.cache_region_in_slab(vm_addr) {
            Some(entry) => entry.map_fast(AccessType::Store, vm_addr, len),
            None => self.map_fast_uncommon(AccessType::Store, vm_addr, len),
        }) else {
            return false;
        };
        unsafe { ptr::write_unaligned::<T>(buf.ptr_mut().cast(), value) };
        true
    }

    /// Pure-leaf slab fast path for Aviary's cold `MappingCache` store miss trampoline (`width` in
    /// `{1, 2, 4, 8}`).
    #[inline(always)]
    pub(crate) fn store_first_attempt_aviary_slab(
        &mut self,
        value: u64,
        vm_addr: u64,
        width: u64,
        mru_slot: Option<&mut [u64; 4]>,
    ) -> bool {
        debug_assert!(matches!(width, 1 | 2 | 4 | 8));
        debug_assert!(self.initialized);
        let Some(entry) = self.cache_entry_in_slab(vm_addr) else {
            return false;
        };
        let Some(buf) = entry.map_fast(AccessType::Store, vm_addr, width) else {
            return false;
        };
        if entry.is_cacheable() {
            // Safety: same contract as `cache_region_in_slab()`.
            unsafe { &mut *self.cache.get() }.insert(vm_addr, entry);
            if let Some(slot) = mru_slot {
                if (entry.vm_addr >> 32) == 4
                    && ((entry.vm_addr.saturating_add(entry.len).saturating_sub(1)) >> 32) == 4
                {
                    *slot = [entry.vm_addr, entry.len, entry.len, entry.host as u64];
                }
            }
        }
        let ptr = buf.ptr_mut();
        unsafe {
            match width {
                8 => ptr::write_unaligned::<u64>(ptr.cast(), value),
                4 => ptr::write_unaligned::<u32>(ptr.cast(), value as u32),
                1 => *ptr.cast::<u8>() = value as u8,
                _ => ptr::write_unaligned::<u16>(ptr.cast(), value as u16),
            }
        }
        true
    }

    /// Cold continuation of [`Self::store_first_attempt_aviary_slab`].
    #[cold]
    #[inline(never)]
    pub(crate) fn store_first_attempt_aviary_uncommon(
        &mut self,
        value: u64,
        vm_addr: u64,
        width: u64,
    ) -> bool {
        if self.cache_entry_in_slab(vm_addr).is_some() {
            return false;
        }
        let Some(buf) = self.map_fast_uncommon(AccessType::Store, vm_addr, width) else {
            return false;
        };
        let ptr = buf.ptr_mut();
        unsafe {
            match width {
                8 => ptr::write_unaligned::<u64>(ptr.cast(), value),
                4 => ptr::write_unaligned::<u32>(ptr.cast(), value as u32),
                1 => *ptr.cast::<u8>() = value as u8,
                _ => ptr::write_unaligned::<u16>(ptr.cast(), value as u16),
            }
        }
        true
    }

    /// Invokes [`ContextObject::handle_access_violation`], then loads `size_of::<T>()`
    /// bytes at the given guest address.
    #[cold]
    #[inline(never)]
    pub fn load_second_attempt<T: Pod + Into<u64>, C: ContextObject>(
        vm_addr: u64,
        mut vm: EncryptedHostAddressToEbpfVm<C>,
    ) {
        unsafe {
            // SAFETY: Sound under the stacked lifetimes model – we've only one `VmAddress`.
            vm.with_vm(|vm| {
                let len = mem::size_of::<T>() as u64;
                debug_assert!(len <= mem::size_of::<u64>() as u64);
                debug_assert!(vm.memory().initialized);
                vm.program_result = match invoke_access_violation_handler_then_map(
                    vm.context(),
                    AccessType::Load,
                    vm_addr,
                    len,
                ) {
                    StableResult::Err(e) => ProgramResult::Err(e),
                    StableResult::Ok(buf) => {
                        ProgramResult::Ok(ptr::read_unaligned::<T>(buf.ptr().cast()).into())
                    }
                };
            })
        }
    }

    /// Invokes [`ContextObject::handle_access_violation`], then stores `value` at the given
    /// guest address.
    #[cold]
    #[inline(never)]
    pub fn store_second_attempt<T: Pod, C: ContextObject>(
        value: T,
        vm_addr: u64,
        mut vm: EncryptedHostAddressToEbpfVm<C>,
    ) {
        unsafe {
            // SAFETY: Sound under the stacked lifetimes model – we've only one `VmAddress`.
            vm.with_vm(|vm| {
                let len = mem::size_of::<T>() as u64;
                debug_assert!(len <= mem::size_of::<u64>() as u64);
                debug_assert!(vm.memory().initialized);
                vm.program_result = match invoke_access_violation_handler_then_map(
                    vm.context(),
                    AccessType::Store,
                    vm_addr,
                    len,
                ) {
                    StableResult::Err(e) => ProgramResult::Err(e),
                    StableResult::Ok(buf) => {
                        ptr::write_unaligned::<T>(buf.ptr_mut().cast(), value);
                        StableResult::Ok(0)
                    }
                };
            })
        }
    }

    /// Returns the `MemoryRegion` which may contain the given address.
    #[allow(clippy::arithmetic_side_effects)]
    #[inline(always)]
    pub fn find_region(&self, vm_addr: u64) -> Option<(usize, &MemoryRegion)> {
        debug_assert!(self.initialized);
        let count = self.region_index.count_at_or_below(vm_addr);
        if count == 0 {
            return None;
        }
        let index = count - 1;
        // Safety:
        // count is at most the number of start addresses in the index, which is either 0 or the
        // number of regions: The index is only built in new()/initialize() and regions is a boxed
        // slice, which can not change its length.
        Some((index, unsafe { self.regions.get_unchecked(index) }))
    }

    /// Describes the writable region which starts exactly at `vm_start` for the JIT's inline
    /// memory accesses, as `(host address of its first byte, length in bytes)`.
    ///
    /// The returned range is a subset of what [`Self::map_fast`] accepts for both
    /// [`AccessType::Load`] and [`AccessType::Store`]: every access `[vm_addr, vm_addr + n)`
    /// inside `[vm_start, vm_start + length)` would be resolved by [`Self::find_region`] to this
    /// very region, pass the writability check and stay inside its host buffer. A length of
    /// zero is returned if there is no such region (missing, read-only, empty, or the mapping
    /// is not initialized), which sends every access to the checked path.
    ///
    /// `index_hint` remembers where the region was found the last time.
    #[inline]
    pub(crate) fn direct_access_region(&self, vm_start: u64, index_hint: &mut usize) -> (u64, u64) {
        const NONE: (u64, u64) = (0, 0);
        if !self.initialized {
            return NONE;
        }
        let regions = &self.regions;
        let next_start = |index: usize| {
            regions
                .get(index.wrapping_add(1))
                .map_or(u64::MAX, |next| next.vm_addr)
        };
        let mut index = *index_hint;
        if !regions
            .get(index)
            .is_some_and(|region| region.vm_addr == vm_start && next_start(index) > vm_start)
        {
            let Some(found) = regions
                .partition_point(|region| region.vm_addr <= vm_start)
                .checked_sub(1)
            else {
                return NONE;
            };
            index = found;
            *index_hint = index;
        }
        // Safety: both branches above leave an in bounds index
        let region = &regions[index];
        debug_assert_eq!(
            self.find_region(vm_start).map(|(index, _region)| index),
            Some(index)
        );
        let max_len = next_start(index).saturating_sub(vm_start);
        match region.host {
            HostBuffer::Mutable(host)
                if region.vm_addr == vm_start && region.gap_shift.is_none() =>
            {
                (
                    host.cast::<u8>().expose_provenance() as u64,
                    (host.len() as u64).min(max_len),
                )
            }
            _ => NONE,
        }
    }

    /// Returns the `MemoryRegion`s in this mapping.
    #[inline(always)]
    pub fn get_regions(&self) -> &[MemoryRegion] {
        &self.regions
    }

    /// Returns the [`MemoryRegion`]s as mutable.
    ///
    /// Modifying the regions might break the initialization constraints, so this function
    /// uninitializes the mapping. [`Self::initialize`] must be called again before further use.
    ///
    /// # Safety
    ///
    /// The memory pointed to by the [`MemoryRegion`]s must point to a valid object live for the
    /// duration of this `MemoryMapping`.
    ///
    /// For `MemoryRegion`s marked writable, the memory pointed to by the memory region must accept
    /// arbitrary bytes being overwritten without it resulting in unsoundness (due to e.g. broken
    /// internal type invariants.)
    ///
    /// While this mapping is the active mapping of a [`ContextObject`], the
    /// [`ContextObject::handle_access_violation`] implementation must return with its
    /// [`MemoryRegion`] unmodified, or set to another [`MemoryRegion`] satisfying the requirements
    /// above.
    pub unsafe fn get_regions_mut(&mut self) -> &mut [MemoryRegion] {
        self.initialized = false;
        self.generation = next_generation();
        // The cache holds copies of the regions, which are about to change.
        self.cache.get_mut().flush();
        &mut self.regions
    }

    /// Identifies the state of the regions of this mapping.
    ///
    /// The value changes with everything which can change which host memory a guest address
    /// maps to or whether it may be accessed: [`Self::initialize`], [`Self::replace_region`]
    /// and [`Self::get_regions_mut`]. No two states of any two mappings in the process share a
    /// value, thus a mapping which is replaced wholesale by another one is told apart as well.
    #[inline(always)]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Replaces the `MemoryRegion` at the given index
    ///
    /// # Safety
    ///
    /// Refer to [`MemoryMapping::get_regions_mut`].
    #[inline(always)]
    pub unsafe fn replace_region(
        &mut self,
        index: usize,
        region: MemoryRegion,
    ) -> Result<(), EbpfError> {
        debug_assert!(self.initialized);
        let regions = self.get_regions();
        let next_region_start = regions
            .get(index.saturating_add(1))
            .map_or(u64::MAX, |next_region| next_region.vm_addr);
        if index >= regions.len()
            || regions[index].vm_addr != region.vm_addr
            || region.vm_addr_range().end > next_region_start
        {
            return Err(EbpfError::InvalidMemoryRegion(index));
        }
        self.regions[index] = region;
        self.generation = next_generation();
        self.cache.get_mut().flush();
        Ok(())
    }

    /// Initializes the `MemoryMapping` data structures for translation.
    ///
    /// The regions must not overlap.
    pub fn initialize(&mut self) -> Result<(), EbpfError> {
        self.initialized = false;
        self.generation = next_generation();
        self.cache.get_mut().flush();
        // The index must never refer to more regions than there are, and is only populated once
        // the regions are known to be sorted.
        self.region_index.clear();
        let regions = &mut self.regions;
        regions.sort();
        for index in 1..regions.len() {
            if regions[index.saturating_sub(1)].vm_addr_range().end > regions[index].vm_addr {
                return Err(EbpfError::InvalidMemoryRegion(index));
            }
        }
        self.region_index
            .build(self.regions.iter().map(|region| region.vm_addr));
        self.initialized = true;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn generate_access_violation_for(
        &self,
        region: Option<&MemoryRegion>,
        access_type: AccessType,
        vm_addr: u64,
        len: u64,
    ) -> EbpfError {
        let stack_frame = (vm_addr as i64)
            .saturating_sub(ebpf::MM_STACK_START as i64)
            .checked_div(self.stack_frame_size)
            .unwrap_or(0);
        if !self.sbpf_version.manual_stack_frame_bump()
            && (-1..self.max_call_depth.saturating_add(1)).contains(&stack_frame)
        {
            EbpfError::StackAccessViolation(access_type, vm_addr, len, stack_frame)
        } else {
            let region_name = match vm_addr & (!ebpf::MM_BYTECODE_START.saturating_sub(1)) {
                _ if region.map(|r| r.vm_addr_range().contains(&vm_addr)) != Some(true) => {
                    "unallocated"
                }
                ebpf::MM_BYTECODE_START => "program",
                ebpf::MM_STACK_START => "stack",
                ebpf::MM_HEAP_START => "heap",
                ebpf::MM_INPUT_START => "input",
                _ => "allocated",
            };
            EbpfError::AccessViolation(access_type, vm_addr, len, region_name)
        }
    }
}

// `#[cold]`, `#[inline(never)]` have been experimentally determined to improve mapping function
// throughput.
// In the future using a `rust-cold` calling convention would help this further.
#[cold]
#[inline(never)]
fn invoke_access_violation_handler_then_map<C: ContextObject>(
    context_object: &mut C,
    access_type: AccessType,
    vm_addr: u64,
    len: u64,
) -> StableResult<HostBuffer, EbpfError> {
    let memory_mapping = context_object.active_mapping();
    let regions = memory_mapping.get_regions();
    let Some((region_index, region)) = memory_mapping.find_region(vm_addr) else {
        debug_assert!(memory_mapping.find_region(vm_addr).is_none());
        return StableResult::Err(memory_mapping.generate_access_violation_for(
            None,
            access_type,
            vm_addr,
            len,
        ));
    };
    let mut region = region.clone();
    let max_len = regions
        .get(region_index.saturating_add(1))
        .map_or(u64::MAX, |next_region| next_region.vm_addr)
        .saturating_sub(region.vm_addr);
    context_object.handle_access_violation(&mut region, max_len, access_type, vm_addr, len);
    let memory_mapping = context_object.active_mapping();
    if region.host_buffer().is_mutable() || access_type != AccessType::Store {
        if let Some(host_buffer) = region.vm_to_host_buffer(vm_addr, len) {
            if let Err(err) = unsafe { memory_mapping.replace_region(region_index, region) } {
                return StableResult::Err(err);
            }
            return StableResult::Ok(host_buffer);
        }
    }
    // The handler did not change the region in the mapping, so the original one still applies.
    let region = memory_mapping.get_regions().get(region_index);
    StableResult::Err(memory_mapping.generate_access_violation_for(
        region,
        access_type,
        vm_addr,
        len,
    ))
}

/// Map virtual memory to host memory and potentially call
/// [`ContextObject::handle_access_violation`].
///
/// This requires the [MemoryMapping] to be mutable and
/// can cause previously translated addresses to become invalid.
pub fn map_with_access_violation_handler<C: ContextObject>(
    context_object: &mut C,
    access_type: AccessType,
    vm_addr: u64,
    len: u64,
) -> StableResult<HostBuffer, EbpfError> {
    let memory_mapping = context_object.active_mapping();
    if let Some(host_buffer) = memory_mapping.map_fast(access_type, vm_addr, len) {
        return StableResult::Ok(host_buffer);
    }
    // The slow path is out of line, so that the code in there doesn't make the callers of the
    // fast path save and restore registers they otherwise do not need to. Note, that a single
    // call site for the cold path matters. Split it up and LLVM merges their results with the
    // fast path's through the stack.
    invoke_access_violation_handler_then_map(context_object, access_type, vm_addr, len)
}

/// Copy of the parts of a non-empty [MemoryRegion] which are needed to translate an access.
// The layout is relied upon by generated code, see `CacheEntryLayout`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct MappingCacheEntry {
    /// Start virtual address of the region
    vm_addr: u64,
    /// Length of the region in bytes, 0 if the entry is unused
    len: u64,
    /// Start host address of the region
    host: *mut u8,
    /// The region is writable
    writable: bool,
}

/// The layout of the entries of the translation cache, for generated code which probes it (see
/// [`MemoryMapping::CACHE_SETS_OFFSET`]).
///
/// An entry translates the access to `len` bytes at `vm_addr` if and only if, in wrapping
/// unsigned arithmetic:
/// - `vm_addr - *VM_ADDR < *LEN` (the entry contains the address, there is at most one such
///   entry in a set unless a region got cached twice, in which case the first one counts),
/// - `len <= *LEN - (vm_addr - *VM_ADDR)` (the access ends inside of the region, `*LEN` is at
///   most `isize::MAX`) and
/// - `*WRITABLE != 0` if the access is a store.
///
/// The host address then is `*HOST + (vm_addr - *VM_ADDR)`. An access to an address which an
/// entry contains but does not translate fails its first attempt.
#[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
pub(crate) struct CacheEntryLayout;

#[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
impl CacheEntryLayout {
    /// Size of an entry in bytes
    pub(crate) const SIZE: usize = mem::size_of::<MappingCacheEntry>();
    /// Offset of the start virtual address of the region, a `u64`
    pub(crate) const VM_ADDR: usize = mem::offset_of!(MappingCacheEntry, vm_addr);
    /// Offset of the length of the region in bytes, a `u64` which is zero for an unused entry
    pub(crate) const LEN: usize = mem::offset_of!(MappingCacheEntry, len);
    /// Offset of the start host address of the region
    pub(crate) const HOST: usize = mem::offset_of!(MappingCacheEntry, host);
    /// Offset of the byte which is non-zero if the region is writable
    pub(crate) const WRITABLE: usize = mem::offset_of!(MappingCacheEntry, writable);
}

impl MappingCacheEntry {
    /// An entry which does not match any address
    const EMPTY: Self = Self {
        vm_addr: 0,
        len: 0,
        host: ptr::null_mut(),
        writable: false,
    };

    #[inline(always)]
    fn new(region: &MemoryRegion) -> Self {
        let (host, len, writable) = match region.host {
            HostBuffer::Immutable(host) => (host.cast::<u8>().cast_mut(), host.len(), false),
            HostBuffer::Mutable(host) => (host.cast::<u8>(), host.len(), true),
        };
        Self {
            vm_addr: region.vm_addr,
            len: len as u64,
            host,
            writable,
        }
    }

    /// `false` if the region is longer than any host memory can be (which must never be
    /// accessed anyway), so that adding the length of an access to an offset into a cached
    /// region does not wrap.
    #[inline(always)]
    fn is_cacheable(&self) -> bool {
        self.len <= isize::MAX as u64
    }

    /// `true` if `vm_addr` is inside of the cached region.
    #[inline(always)]
    fn contains(&self, vm_addr: u64) -> bool {
        vm_addr.wrapping_sub(self.vm_addr) < self.len
    }

    /// Same as [`MemoryRegion::map_fast`] of the cached region.
    ///
    /// `vm_addr` must be inside of the cached region, see [`Self::contains`].
    #[allow(clippy::arithmetic_side_effects)]
    #[inline(always)]
    fn map_fast(&self, access_type: AccessType, vm_addr: u64, len: u64) -> Option<HostBuffer> {
        debug_assert!(self.contains(vm_addr));
        let begin_offset = vm_addr.wrapping_sub(self.vm_addr);
        // begin_offset < self.len, so this neither overflows nor does begin_offset + len if the
        // access is in bounds.
        if len > self.len - begin_offset || (access_type == AccessType::Store && !self.writable) {
            return None;
        }
        // Safety:
        // Same contract as in HostBuffer::get(): begin_offset..begin_offset + len was checked to
        // be within the host buffer of the region.
        let host = unsafe { self.host.add(begin_offset as usize) };
        Some(if self.writable {
            HostBuffer::Mutable(ptr::slice_from_raw_parts_mut(host, len as usize))
        } else {
            HostBuffer::Immutable(ptr::slice_from_raw_parts(host, len as usize))
        })
    }
}

/// Small set associative cache used to speed up unaligned memory mapping.
///
/// The set of an address is selected by the low bits of its 8 KiB chunk number. That spreads the
/// many regions of the input section (a few for every account) over the sets, so that more of
/// them stay cached than a set has ways: a set only has to hold the regions which are accessed
/// in the chunks that select it. The rodata, stack and heap sections share the sets with the
/// input section and with each other.
// The layout is relied upon by generated code, see `MemoryMapping::CACHE_SETS_OFFSET`.
#[derive(Debug)]
#[repr(C)]
struct MappingCache {
    // The cached entries.
    sets: [[MappingCacheEntry; MappingCache::WAYS]; MappingCache::SETS],
    // The way of every set which is replaced by the next insertion.
    //
    // Sets are filled front to back, so that find() can always scan forward and sets which only
    // ever hold one region (such as the stack and the heap) hit on the first comparison.
    victims: [u8; MappingCache::SETS],
}

impl MappingCache {
    // both must be a power of two
    // Embedded in every invocation. Keep four entries, as in Agave 4.5.
    const SETS: usize = 1;
    const WAYS: usize = 4;
    // A chunk is 8 KiB. That is less than the distance between the data of two accounts (which
    // have 10 KiB of spare room for the data to grow into in between), but large enough for
    // a region to be accessed in few chunks, as it gets cached in the set of each one of them.
    const CHUNK_SHIFT: u32 = 13;

    fn new() -> MappingCache {
        MappingCache {
            sets: [[MappingCacheEntry::EMPTY; MappingCache::WAYS]; MappingCache::SETS],
            victims: [0; MappingCache::SETS],
        }
    }

    #[inline(always)]
    fn set_index(vm_addr: u64) -> usize {
        (vm_addr >> Self::CHUNK_SHIFT) as usize & (Self::SETS - 1)
    }

    /// Returns the entry of the region which contains `vm_addr`.
    #[inline(always)]
    fn find(&self, vm_addr: u64) -> Option<&MappingCacheEntry> {
        // Safety:
        // set_index() is guaranteed to be between 0..Self::SETS
        let set = unsafe { self.sets.get_unchecked(Self::set_index(vm_addr)) };
        set.iter().find(|entry| entry.contains(vm_addr))
    }

    /// Inserts the entry of the region which contains `vm_addr`, evicting the least recently
    /// inserted entry of its set.
    ///
    /// `vm_addr` must not be in the cache already.
    #[inline(always)]
    fn insert(&mut self, vm_addr: u64, entry: MappingCacheEntry) {
        const _: () = assert!(MappingCache::WAYS.is_power_of_two() && MappingCache::WAYS <= 128);
        debug_assert!(entry.contains(vm_addr) && entry.is_cacheable());
        // A region which spans multiple chunks is cached in the set of every chunk it is
        // accessed in, find() only looks into the set of the accessed address.
        let set_index = Self::set_index(vm_addr);
        // Safety:
        // set_index is guaranteed to be between 0..Self::SETS and
        // victim is guaranteed to be between 0..Self::WAYS
        unsafe {
            let victim = self.victims.get_unchecked_mut(set_index);
            *self
                .sets
                .get_unchecked_mut(set_index)
                .get_unchecked_mut(*victim as usize) = entry;
            *victim = victim.wrapping_add(1) & (Self::WAYS as u8).wrapping_sub(1);
        }
    }

    #[inline]
    fn flush(&mut self) {
        self.sets = [[MappingCacheEntry::EMPTY; MappingCache::WAYS]; MappingCache::SETS];
        self.victims = [0; MappingCache::SETS];
    }
}

#[cfg(test)]
mod test {
    use crate::{
        assert_error, ebpf::MM_REGION_SIZE, program::BuiltinProgram, test_utils::TestContextObject,
        vm::EbpfVm,
    };
    use std::{cell::RefCell, rc::Rc};

    use super::*;

    #[test]
    fn test_mapping_cache() {
        let mut cache = MappingCache::new();
        assert!(cache.find(0).is_none());

        let mut bufs: Vec<[u8; 10]> = vec![[0; 10]; 5];
        let ranges = [10u64..20, 20..30, 30..40, 40..50];
        for (i, range) in ranges.iter().enumerate() {
            let region = MemoryRegion::new(&raw mut bufs[i][..], range.start);
            cache.insert(range.start, MappingCacheEntry::new(&region));
        }
        for (i, range) in ranges.iter().enumerate() {
            assert_eq!(
                cache.find(range.start).map(|e| e.vm_addr),
                Some(range.start)
            );
            assert_eq!(
                cache.find(range.end - 1).map(|e| e.vm_addr),
                Some(range.start)
            );
            if i == 3 {
                assert!(cache.find(range.end).is_none());
            }
        }
        let region4 = MemoryRegion::new(&raw mut bufs[4][..], 50);
        cache.insert(50, MappingCacheEntry::new(&region4));
        // Way 0 (10..20) was evicted by 50..60
        assert!(cache.find(10).is_none());
        assert_eq!(cache.find(50).map(|e| e.vm_addr), Some(50));
    }

    #[test]
    fn test_mapping_cache_flush() {
        let mut cache = MappingCache::new();
        assert!(cache.find(0).is_none());
        let mut buf = [0u8; 10];
        let region = MemoryRegion::new(&raw mut buf[..], 0);
        cache.insert(0, MappingCacheEntry::new(&region));
        assert!(cache.find(0).is_some());
        cache.flush();
        assert!(cache.find(0).is_none());
    }

    #[test]
    fn test_map_empty() {
        for aligned_memory_mapping in [false, true] {
            let config = Config {
                aligned_memory_mapping,
                ..Config::default()
            };
            let m =
                unsafe { MemoryMapping::from_regions(vec![], &config, SBPFVersion::V3) }.unwrap();
            assert_error!(
                m.map(AccessType::Load, ebpf::MM_REGION_SIZE, 8),
                "AccessViolation"
            );
        }
    }

    #[test]
    fn agave_stack_guard_pages_are_not_cached_as_contiguous() {
        let mut stack = [0u8; 16];
        stack[8] = 42;
        let start = ebpf::MM_STACK_START;
        let region = MemoryRegion::new_gapped(&raw mut stack[..], start, 8);
        // SAFETY: the stack lives for the entire mapping.
        let mut mapping =
            unsafe { MemoryMapping::new(vec![region], &Config::default(), SBPFVersion::V0) }
                .unwrap();
        for _ in 0..2 {
            assert_eq!(mapping.load_first_attempt::<u8>(start), Some(0));
            assert_eq!(mapping.load_first_attempt::<u8>(start + 8), None);
            assert_eq!(mapping.load_first_attempt::<u8>(start + 16), Some(42));
            assert!(!mapping.store_first_attempt::<u8>(1, start + 8));
        }
    }

    #[test]
    fn test_region_byte_bounds() {
        let mem = [0u8; 8];
        let region = MemoryRegion::new(&raw const mem[..], 0);
        assert_eq!(
            region.vm_to_host_buffer(0, 1),
            Some(HostBuffer::Immutable(&raw const mem[..1]))
        );
        assert_eq!(
            region.vm_to_host_buffer(7, 1),
            Some(HostBuffer::Immutable(&raw const mem[7..]))
        );
        assert_eq!(region.vm_to_host_buffer(8, 1), None);
        assert!(region.vm_to_host_buffer(8, 0).unwrap().is_empty());
        assert_eq!(region.vm_to_host_buffer(7, 2), None);
        assert_eq!(region.vm_to_host_buffer(u64::MAX, 1), None);
        assert_eq!(region.vm_to_host_buffer(u64::MAX - 1, 1), None);
        assert_eq!(region.vm_to_host_buffer(1, u64::MAX), None);

        let empty = MemoryRegion::new_empty(0);
        assert_eq!(empty.vm_to_host_buffer(0, 1), None);
        assert!(empty.vm_to_host_buffer(0, 0).unwrap().is_empty());

        let region = MemoryRegion::new(&raw const mem[..], u64::MAX - 7);
        assert_eq!(
            region.vm_to_host_buffer(u64::MAX, 1),
            Some(HostBuffer::Immutable(&raw const mem[7..]))
        );
        assert_eq!(region.vm_to_host_buffer(u64::MAX - 8, 1), None);
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)]
    fn test_host_buffer_get() {
        let mem = [0u8; 4];
        let buf = HostBuffer::Immutable(&raw const mem[..]);
        assert_eq!(
            buf.get(1..3),
            Some(HostBuffer::Immutable(&raw const mem[1..3]))
        );
        // A reversed range must not produce a subslice, even if `start` is out of bounds.
        assert_eq!(buf.get(3..1), None);
        assert_eq!(buf.get(6..0), None);
    }

    #[test]
    fn test_unaligned_map_overlap() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };
        let mem1 = [1, 2, 3, 4];
        let mem2 = [5, 6];
        assert_error!(
            unsafe {
                MemoryMapping::from_regions(
                    vec![
                        MemoryRegion::new(&raw const mem1, ebpf::MM_REGION_SIZE),
                        MemoryRegion::new(
                            &raw const mem2,
                            ebpf::MM_REGION_SIZE + mem1.len() as u64 - 1,
                        ),
                    ],
                    &config,
                    SBPFVersion::V3,
                )
            },
            "InvalidMemoryRegion(1)"
        );
        assert!(unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw const mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE + mem1.len() as u64),
                ],
                &config,
                SBPFVersion::V3,
            )
        }
        .is_ok());
    }

    #[test]
    fn test_unaligned_map() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };
        let mut mem1 = [11];
        let mem2 = [22, 22];
        let mem3 = [33];
        let mem4 = [44, 44];
        let m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw mut mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE + mem1.len() as u64),
                    MemoryRegion::new(
                        &raw const mem3,
                        ebpf::MM_REGION_SIZE + (mem1.len() + mem2.len()) as u64,
                    ),
                    MemoryRegion::new(
                        &raw const mem4,
                        ebpf::MM_REGION_SIZE + (mem1.len() + mem2.len() + mem3.len()) as u64,
                    ),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };

        assert_eq!(
            m.map(AccessType::Load, ebpf::MM_REGION_SIZE, 1)
                .unwrap()
                .ptr()
                .addr(),
            mem1.as_ptr().addr()
        );

        assert_eq!(
            m.map(AccessType::Store, ebpf::MM_REGION_SIZE, 1)
                .unwrap()
                .ptr()
                .addr(),
            mem1.as_ptr().addr()
        );

        assert_error!(
            m.map(AccessType::Load, ebpf::MM_REGION_SIZE, 2),
            "AccessViolation"
        );

        assert_eq!(
            m.map(
                AccessType::Load,
                ebpf::MM_REGION_SIZE + mem1.len() as u64,
                1,
            )
            .unwrap()
            .ptr()
            .addr(),
            mem2.as_ptr().addr()
        );

        assert_eq!(
            m.map(
                AccessType::Load,
                ebpf::MM_REGION_SIZE + (mem1.len() + mem2.len()) as u64,
                1,
            )
            .unwrap()
            .ptr()
            .addr(),
            mem3.as_ptr().addr()
        );

        assert_eq!(
            m.map(
                AccessType::Load,
                ebpf::MM_REGION_SIZE + (mem1.len() + mem2.len() + mem3.len()) as u64,
                1,
            )
            .unwrap()
            .ptr()
            .addr(),
            mem4.as_ptr().addr()
        );

        assert_error!(
            m.map(
                AccessType::Load,
                ebpf::MM_REGION_SIZE + (mem1.len() + mem2.len() + mem3.len() + mem4.len()) as u64,
                1,
            ),
            "AccessViolation"
        );
    }

    #[test]
    fn test_unaligned_region() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };

        let mut mem1 = [0xFF; 4];
        let mem2 = [0xDD; 4];
        let m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw mut mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE + 4),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };
        assert!(m.find_region(ebpf::MM_REGION_SIZE - 1).is_none());
        assert_eq!(
            HostBuffer::Mutable(&raw mut mem1[..]),
            m.find_region(ebpf::MM_REGION_SIZE).unwrap().1.host,
        );
        assert_eq!(
            HostBuffer::Mutable(&raw mut mem1[..]),
            m.find_region(ebpf::MM_REGION_SIZE + 3).unwrap().1.host,
        );
        assert_eq!(
            HostBuffer::Immutable(&raw const mem2[..]),
            m.find_region(ebpf::MM_REGION_SIZE + 4).unwrap().1.host,
        );
        assert_eq!(
            HostBuffer::Immutable(&raw const mem2[..]),
            m.find_region(ebpf::MM_REGION_SIZE + 7).unwrap().1.host,
        );
        assert!(m.find_region(ebpf::MM_REGION_SIZE + 8).is_some());
    }

    #[test]
    fn test_aligned_region() {
        let mut mem1 = [0xFF; 4];
        let mem2 = [0xDD; 4];
        let m = unsafe {
            AlignedMemoryMapping::new(
                vec![
                    MemoryRegion::new(&raw mut mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE * 2),
                ],
                ebpf::MM_REGION_SIZE as usize,
            )
            .unwrap()
        };
        assert_eq!(m.find_region(ebpf::MM_REGION_SIZE - 1).unwrap().1.len(), 0);
        assert_eq!(
            HostBuffer::Mutable(&raw mut mem1[..]),
            m.find_region(ebpf::MM_REGION_SIZE).unwrap().1.host,
        );
        assert_eq!(
            HostBuffer::Mutable(&raw mut mem1[..]),
            m.find_region(ebpf::MM_REGION_SIZE + 3).unwrap().1.host,
        );
        assert!(m.find_region(ebpf::MM_REGION_SIZE + 4).is_some());
        assert_eq!(
            HostBuffer::Immutable(&raw const mem2[..]),
            m.find_region(ebpf::MM_REGION_SIZE * 2).unwrap().1.host,
        );
        assert_eq!(
            HostBuffer::Immutable(&raw const mem2[..]),
            m.find_region(ebpf::MM_REGION_SIZE * 2 + 3).unwrap().1.host,
        );
        assert!(m.find_region(ebpf::MM_REGION_SIZE * 3 + 4).is_none());
    }

    #[test]
    fn test_unaligned_map_load() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };
        let mem1 = [0x11, 0x22];
        let mem2 = [0x33];
        let mut m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw const mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE + mem1.len() as u64),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };

        assert_eq!(
            m.load_first_attempt::<u16>(ebpf::MM_REGION_SIZE).unwrap(),
            0x2211
        );
        assert_eq!(m.load_first_attempt::<u32>(ebpf::MM_REGION_SIZE), None);
        assert_eq!(m.load_first_attempt::<u32>(ebpf::MM_REGION_SIZE + 4), None);
    }

    #[test]
    fn test_unaligned_map_store() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };
        let mut mem1 = [0xff, 0xff];
        let mut mem2 = [0xff];
        let mut m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw mut mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw mut mem2, ebpf::MM_REGION_SIZE + mem1.len() as u64),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };

        assert!(m.store_first_attempt(0x1122u16, ebpf::MM_REGION_SIZE));
        assert_eq!(
            m.load_first_attempt::<u16>(ebpf::MM_REGION_SIZE).unwrap(),
            0x1122
        );

        assert!(!m.store_first_attempt(0x33445566u32, ebpf::MM_REGION_SIZE));
    }

    #[test]
    fn test_unaligned_map_store_out_of_bounds() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };

        let mut mem1 = [0xFF];
        let mut m = unsafe {
            MemoryMapping::from_regions(
                vec![MemoryRegion::new(&raw mut mem1, ebpf::MM_REGION_SIZE)],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };
        assert!(m.store_first_attempt(0x11u8, ebpf::MM_REGION_SIZE));
        assert!(!m.store_first_attempt(0x11u8, ebpf::MM_REGION_SIZE - 1));
        assert!(!m.store_first_attempt(0x11u8, ebpf::MM_REGION_SIZE + 1));
        // this gets us line coverage for the case where we're completely
        // outside the address space (the case above is just on the edge)
        assert!(!m.store_first_attempt(0x11u8, ebpf::MM_REGION_SIZE + 2));

        let mut mem1 = [0xFF; 4];
        let mut mem2 = [0xDD; 4];
        let mut m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw mut mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw mut mem2, ebpf::MM_REGION_SIZE + 4),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };
        assert!(!m.store_first_attempt(0x1122334455667788u64, ebpf::MM_REGION_SIZE));
    }

    #[test]
    fn test_unaligned_map_load_out_of_bounds() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };

        let mem1 = [0xff];
        let mut m = unsafe {
            MemoryMapping::from_regions(
                vec![MemoryRegion::new(&raw const mem1, ebpf::MM_REGION_SIZE)],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };
        assert_eq!(
            m.load_first_attempt::<u8>(ebpf::MM_REGION_SIZE).unwrap(),
            0xff
        );
        assert_eq!(m.load_first_attempt::<u8>(ebpf::MM_REGION_SIZE - 1), None);
        assert_eq!(m.load_first_attempt::<u8>(ebpf::MM_REGION_SIZE + 1), None);
        assert_eq!(m.load_first_attempt::<u8>(ebpf::MM_REGION_SIZE + 2), None);

        let mem1 = [0xFF; 4];
        let mem2 = [0xDD; 4];
        let mut m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw const mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE + 4),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };
        assert_eq!(m.load_first_attempt::<u64>(ebpf::MM_REGION_SIZE), None);
    }

    #[test]
    #[should_panic(expected = "AccessViolation")]
    fn test_store_readonly() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };
        let mut mem1 = [0xff, 0xff];
        let mem2 = [0xff, 0xff];
        let m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw mut mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE + mem1.len() as u64),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };
        m.map(AccessType::Store, ebpf::MM_REGION_SIZE, 4).unwrap();
    }

    #[test]
    fn test_unaligned_map_replace_region() {
        let config = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };
        let mem1 = [11];
        let mem2 = [22, 22];
        let mem3 = [33];
        let mut m = unsafe {
            MemoryMapping::from_regions(
                vec![
                    MemoryRegion::new(&raw const mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE + mem1.len() as u64),
                ],
                &config,
                SBPFVersion::V3,
            )
            .unwrap()
        };

        assert_eq!(
            m.map(AccessType::Load, ebpf::MM_REGION_SIZE, 1)
                .unwrap()
                .ptr()
                .addr(),
            mem1.as_ptr().addr()
        );

        assert_eq!(
            m.map(
                AccessType::Load,
                ebpf::MM_REGION_SIZE + mem1.len() as u64,
                1,
            )
            .unwrap()
            .ptr()
            .addr(),
            mem2.as_ptr().addr()
        );

        assert_error!(
            unsafe {
                m.replace_region(
                    2,
                    MemoryRegion::new(&raw const mem3, ebpf::MM_REGION_SIZE + mem1.len() as u64),
                )
            },
            "InvalidMemoryRegion(2)"
        );

        let region_index = m
            .get_regions()
            .iter()
            .position(|mem| mem.vm_addr == ebpf::MM_REGION_SIZE + mem1.len() as u64)
            .unwrap();

        // old.vm_addr != new.vm_addr
        assert_error!(
            unsafe {
                m.replace_region(
                    region_index,
                    MemoryRegion::new(
                        &raw const mem3,
                        ebpf::MM_REGION_SIZE + mem1.len() as u64 + 1,
                    ),
                )
            },
            "InvalidMemoryRegion({})",
            region_index
        );

        unsafe {
            m.replace_region(
                region_index,
                MemoryRegion::new(&raw const mem3, ebpf::MM_REGION_SIZE + mem1.len() as u64),
            )
            .unwrap()
        };

        assert_eq!(
            m.map(
                AccessType::Load,
                ebpf::MM_REGION_SIZE + mem1.len() as u64,
                1,
            )
            .unwrap()
            .ptr()
            .addr(),
            mem3.as_ptr().addr()
        );
    }

    #[test]
    fn test_aligned_map_replace_region() {
        let mem1 = [11];
        let mem2 = [22, 22];
        let mem3 = [33, 33];
        let mut m = unsafe {
            AlignedMemoryMapping::new(
                vec![
                    MemoryRegion::new(&raw const mem1, ebpf::MM_REGION_SIZE),
                    MemoryRegion::new(&raw const mem2, ebpf::MM_REGION_SIZE * 2),
                ],
                ebpf::MM_REGION_SIZE as usize,
            )
            .unwrap()
        };

        assert_eq!(
            m.find_region(ebpf::MM_REGION_SIZE * 2)
                .unwrap()
                .1
                .vm_to_host_buffer(ebpf::MM_REGION_SIZE * 2, 1)
                .unwrap()
                .ptr()
                .addr(),
            mem2.as_ptr().addr()
        );

        // index > regions.len()
        assert_error!(
            unsafe {
                m.replace_region(
                    3,
                    MemoryRegion::new(&raw const mem3, ebpf::MM_REGION_SIZE * 2),
                )
            },
            "InvalidMemoryRegion(3)"
        );

        // index != addr >> VIRTUAL_ADDRESS_BITS
        assert_error!(
            unsafe {
                m.replace_region(
                    2,
                    MemoryRegion::new(&raw const mem3, ebpf::MM_REGION_SIZE * 3),
                )
            },
            "InvalidMemoryRegion(2)"
        );

        // index + len != addr >> VIRTUAL_ADDRESS_BITS
        assert_error!(
            unsafe {
                m.replace_region(
                    2,
                    MemoryRegion::new(&raw const mem3, ebpf::MM_REGION_SIZE * 3 - 1),
                )
            },
            "InvalidMemoryRegion(2)"
        );

        unsafe {
            m.replace_region(
                2,
                MemoryRegion::new(&raw const mem3, ebpf::MM_REGION_SIZE * 2),
            )
            .unwrap()
        };

        assert_eq!(
            m.find_region(ebpf::MM_REGION_SIZE * 2)
                .unwrap()
                .1
                .vm_to_host_buffer(ebpf::MM_REGION_SIZE * 2, 1)
                .unwrap()
                .ptr()
                .addr(),
            mem3.as_ptr().addr()
        );
    }

    #[test]
    fn test_aligned_initialize_variable_region_size() {
        // 128MB and 256MB regions
        for region_size in [1u64 << 27, 1u64 << 28] {
            let mut mem1 = [1u8; 4];
            let mem2 = [2u8; 4];
            let mut mapping = unsafe {
                AlignedMemoryMapping::new_uninitialized(
                    vec![
                        MemoryRegion::new(&raw mut mem1[..], 0),
                        MemoryRegion::new(&raw const mem2[..], region_size * 2),
                    ],
                    region_size as usize,
                )
            };
            assert!(mapping.initialize().is_ok());
            // the gap at slot 1 is filled with an empty region
            assert_eq!(mapping.regions.len(), 3);
            assert_eq!(mapping.regions[1].vm_addr, region_size);
            assert_eq!(mapping.regions[1].len(), 0);
            assert_eq!(
                HostBuffer::Mutable(&raw mut mem1[..]),
                mapping.regions[0].host,
            );
            assert_eq!(
                HostBuffer::Immutable(&raw const mem2[..]),
                mapping.regions[2].host,
            );

            // two regions in the same slot are rejected
            let mut mapping = unsafe {
                AlignedMemoryMapping::new_uninitialized(
                    vec![
                        MemoryRegion::new(&raw mut mem1[..], 0),
                        MemoryRegion::new(&raw const mem2[..], region_size / 2),
                    ],
                    region_size as usize,
                )
            };
            assert_error!(mapping.initialize(), "InvalidMemoryRegion(0)");
        }
    }

    #[test]
    fn test_aligned_find_region_variable_region_size() {
        // 128MB and 256MB regions
        for region_size in [1u64 << 27, 1u64 << 28] {
            let mem1 = [1u8; 4];
            let mem2 = [2u8; 4];
            let mapping = unsafe {
                AlignedMemoryMapping::new(
                    vec![
                        MemoryRegion::new(&raw const mem1[..], 0),
                        MemoryRegion::new(&raw const mem2[..], region_size * 2),
                    ],
                    region_size as usize,
                )
            }
            .unwrap();
            // slot 0
            assert_eq!(
                HostBuffer::Immutable(&raw const mem1[..]),
                mapping.find_region(0).unwrap().1.host,
            );
            assert_eq!(
                HostBuffer::Immutable(&raw const mem1[..]),
                mapping.find_region(region_size - 1).unwrap().1.host,
            );
            // slot 1 is the empty region inserted by initialize()
            assert_eq!(mapping.find_region(region_size).unwrap().0, 1);
            assert_eq!(mapping.find_region(region_size * 2 - 1).unwrap().1.len(), 0);
            // slot 2
            assert_eq!(
                HostBuffer::Immutable(&raw const mem2[..]),
                mapping.find_region(region_size * 2).unwrap().1.host,
            );
            assert_eq!(
                HostBuffer::Immutable(&raw const mem2[..]),
                mapping.find_region(region_size * 3 - 1).unwrap().1.host,
            );
            // beyond the last region
            assert!(mapping.find_region(region_size * 3).is_none());
        }
    }

    #[test]
    fn test_aligned_replace_region_variable_region_size() {
        // 128MB and 256MB regions
        for region_size in [1u64 << 27, 1u64 << 28] {
            let mem1 = [1u8; 4];
            let mem2 = [2u8; 4];
            let mem3 = [3u8; 4];
            let mut mapping = unsafe {
                AlignedMemoryMapping::new(
                    vec![
                        MemoryRegion::new(&raw const mem1[..], 0),
                        MemoryRegion::new(&raw const mem2[..], region_size * 2),
                    ],
                    region_size as usize,
                )
            }
            .unwrap();

            // index != addr >> virtual_address_bits
            assert_error!(
                unsafe { mapping.replace_region(1, MemoryRegion::new(&raw const mem3[..], 0)) },
                "InvalidMemoryRegion(1)"
            );

            // the region spans two slots
            assert_error!(
                unsafe {
                    mapping.replace_region(
                        2,
                        MemoryRegion::new(&raw const mem3[..], region_size * 3 - 2),
                    )
                },
                "InvalidMemoryRegion(2)"
            );

            // a valid replacement within slot 2
            unsafe {
                mapping
                    .replace_region(2, MemoryRegion::new(&raw const mem3[..], region_size * 2))
                    .unwrap()
            };
            assert_eq!(
                HostBuffer::Immutable(&raw const mem3[..]),
                mapping.find_region(region_size * 2).unwrap().1.host,
            );
        }
    }

    #[test]
    fn test_access_violation_handler_map() {
        for aligned_memory_mapping in [true, false] {
            let config = Config {
                aligned_memory_mapping,
                ..Config::default()
            };
            let original = [11, 22];
            let copied = Rc::new(RefCell::new(Vec::new()));
            let mut regions = vec![MemoryRegion::new(&raw const original, ebpf::MM_REGION_SIZE)];
            regions[0].access_violation_handler_payload = Some(0);

            let c = Rc::clone(&copied);
            let mut context_object = TestContextObject::new(0);
            context_object.memory_mapping =
                unsafe { MemoryMapping::from_regions(regions, &config, SBPFVersion::V3).unwrap() };
            context_object.access_violation_handler =
                Some(Box::new(move |_, region, _, _, _, _| {
                    let mut vec = c.borrow_mut();
                    vec.extend_from_slice(&original);
                    // SAFETY: `c` is kept alive by the handler for as long as the mapping is.
                    unsafe { region.redirect(&raw mut vec[..]) };
                }));

            assert_eq!(
                map_with_access_violation_handler(
                    &mut context_object,
                    AccessType::Load,
                    ebpf::MM_REGION_SIZE,
                    1,
                )
                .unwrap()
                .ptr()
                .addr(),
                original.as_ptr().addr()
            );
            assert_eq!(
                map_with_access_violation_handler(
                    &mut context_object,
                    AccessType::Store,
                    ebpf::MM_REGION_SIZE,
                    1,
                )
                .unwrap()
                .ptr()
                .addr(),
                copied.borrow().as_ptr().addr()
            );
        }
    }

    #[test]
    fn test_access_violation_handler_load_store() {
        for aligned_memory_mapping in [true, false] {
            let config = Config {
                aligned_memory_mapping,
                ..Config::default()
            };
            let loader = std::sync::Arc::new(BuiltinProgram::new_mock());
            let original = [11, 22];
            let copied = Rc::new(RefCell::new(Vec::new()));
            let mut regions = vec![MemoryRegion::new(&raw const original, ebpf::MM_REGION_SIZE)];
            regions[0].access_violation_handler_payload = Some(0);

            let c = Rc::clone(&copied);
            let mut context_object = TestContextObject::new(0);
            context_object.memory_mapping =
                unsafe { MemoryMapping::from_regions(regions, &config, SBPFVersion::V3).unwrap() };
            context_object.access_violation_handler =
                Some(Box::new(move |_, region, _, _, _, _| {
                    let mut vec = c.borrow_mut();
                    vec.extend_from_slice(&original);
                    // SAFETY: `c` is kept alive by the handler for as long as the mapping is.
                    unsafe { region.redirect(&raw mut vec[..]) };
                }));
            let mut vm = EbpfVm::new(
                loader,
                *config.enabled_sbpf_versions.end(),
                &mut context_object,
                0,
            );

            assert_eq!(
                vm.memory()
                    .map(AccessType::Load, ebpf::MM_REGION_SIZE, 1)
                    .unwrap()
                    .ptr()
                    .addr(),
                original.as_ptr().addr()
            );
            assert_eq!(
                vm.memory()
                    .load_first_attempt::<u8>(ebpf::MM_REGION_SIZE)
                    .unwrap(),
                11
            );
            assert_eq!(
                vm.memory()
                    .load_first_attempt::<u8>(ebpf::MM_REGION_SIZE + 1)
                    .unwrap(),
                22
            );
            assert!(copied.borrow().is_empty());

            MemoryMapping::store_second_attempt(
                33u8,
                ebpf::MM_REGION_SIZE,
                vm.encrypted_host_address(),
            );
            assert_eq!(original[0], 11);
            assert_eq!(
                vm.memory()
                    .load_first_attempt::<u8>(ebpf::MM_REGION_SIZE)
                    .unwrap(),
                33
            );
            assert_eq!(
                vm.memory()
                    .load_first_attempt::<u8>(ebpf::MM_REGION_SIZE + 1)
                    .unwrap(),
                22
            );
        }
    }

    #[test]
    fn test_access_violation_handler_region_id() {
        for aligned_memory_mapping in [true, false] {
            let config = Config {
                aligned_memory_mapping,
                ..Config::default()
            };
            let loader = std::sync::Arc::new(BuiltinProgram::new_mock());
            let original1 = [11, 22];
            let original2 = [33, 44];
            let copied = Rc::new(RefCell::new(Vec::new()));

            let mut regions = vec![
                MemoryRegion::new(&raw const original1, ebpf::MM_REGION_SIZE),
                MemoryRegion::new(&raw const original2, ebpf::MM_REGION_SIZE * 2),
            ];
            regions[0].access_violation_handler_payload = Some(42);

            let c = Rc::clone(&copied);
            let mut context_object = TestContextObject::new(0);
            context_object.memory_mapping =
                unsafe { MemoryMapping::from_regions(regions, &config, SBPFVersion::V3).unwrap() };
            context_object.access_violation_handler =
                Some(Box::new(move |_, region, _, _, _, _| {
                    // check that the argument passed to MemoryRegion::new is then passed to the
                    // callback
                    assert_eq!(region.access_violation_handler_payload, Some(42));
                    let mut vec = c.borrow_mut();
                    vec.extend_from_slice(&original1);
                    // SAFETY: `c` is kept alive by the handler for as long as the mapping is.
                    unsafe { region.redirect(&raw mut vec[..]) };
                }));
            let mut vm = EbpfVm::new(
                loader,
                *config.enabled_sbpf_versions.end(),
                &mut context_object,
                0,
            );

            MemoryMapping::store_second_attempt(
                55u8,
                ebpf::MM_REGION_SIZE,
                vm.encrypted_host_address(),
            );
            assert_eq!(original1[0], 11);
            assert_eq!(
                vm.memory()
                    .load_first_attempt::<u8>(ebpf::MM_REGION_SIZE)
                    .unwrap(),
                55
            );
        }
    }

    #[test]
    #[should_panic(expected = "AccessViolation")]
    fn test_map_access_violation_handler_error() {
        let config = Config::default();
        let original = [11, 22];

        let m = unsafe {
            MemoryMapping::from_regions(
                vec![MemoryRegion::new(&raw const original, ebpf::MM_REGION_SIZE)],
                &config,
                SBPFVersion::V4,
            )
            .unwrap()
        };

        m.map(AccessType::Store, ebpf::MM_REGION_SIZE, 1).unwrap();
    }

    #[test]
    #[should_panic(expected = "AccessViolation")]
    fn test_store_access_violation_handler_error() {
        let config = Config::default();
        let original = [11, 22];

        let m = unsafe {
            MemoryMapping::from_regions(
                vec![MemoryRegion::new(&raw const original, ebpf::MM_REGION_SIZE)],
                &config,
                SBPFVersion::V4,
            )
            .unwrap()
        };

        m.map(AccessType::Store, ebpf::MM_REGION_SIZE, 1).unwrap();
    }

    #[test]
    fn test_access_violation_region_identification() {
        let config = Config::default();
        let original = [11, 22];
        let region = 0x10_0000_0000;
        let m = unsafe {
            MemoryMapping::from_regions(
                vec![MemoryRegion::new(&raw const original, region)],
                &config,
                SBPFVersion::V4,
            )
            .unwrap()
        };
        let store_err_inbound = m.map(AccessType::Store, region, 1).unwrap_err();
        assert_eq!(
            store_err_inbound.to_string(),
            "Access violation writing 1 bytes at address 0x1000000000 (in allocated region)"
        );
        let store_err_oob = m.map(AccessType::Load, region + 3, 8).unwrap_err();
        assert_eq!(
            store_err_oob.to_string(),
            "Access violation reading 8 bytes at address 0x1000000003 (in unallocated region)"
        );
    }

    #[test]
    fn test_different_region_sizes() {
        let mem1 = b"solana";
        let mem2 = b"is";
        let mem3 = b"cool";
        let mem4 = b"innit?";
        for region_size in [128 * 1024 * 1024, 256 * 1024 * 1024] {
            let mut mapping = unsafe {
                AlignedMemoryMapping::new_uninitialized(
                    vec![
                        MemoryRegion::new(&raw const mem1[..], region_size),
                        MemoryRegion::new(&raw const mem2[..], 2 * region_size),
                        MemoryRegion::new(&raw const mem3[..], 3 * region_size),
                    ],
                    region_size as usize,
                )
            };

            mapping.initialize().unwrap();
            let (index, region) = mapping.find_region(2 * region_size).unwrap();
            assert_eq!(index, 2);
            assert_eq!(region.host_buffer().ptr().cast::<u8>(), mem2.as_ptr());
            let mut new_region = region.clone();
            unsafe {
                new_region.redirect(&raw const mem4[..]);
                mapping.replace_region(2, new_region).unwrap();
            }

            let (index, region) = mapping.find_region(2 * region_size).unwrap();
            assert_eq!(index, 2);
            assert_eq!(region.host_buffer().ptr().cast::<u8>(), mem4.as_ptr());
        }
    }

    #[test]
    fn test_regression_initialize_flushes_mapping_cache() {
        for aligned in [true, false] {
            let config = Config {
                aligned_memory_mapping: aligned,
                ..Config::default()
            };
            let (a, b, c) = ([0xaau8; 8], [0xbbu8; 8], [0xccu8; 8]);
            let mut mapping = unsafe {
                MemoryMapping::from_regions(
                    vec![
                        MemoryRegion::new(&raw const a[..], MM_REGION_SIZE),
                        MemoryRegion::new(&raw const b[..], 2 * MM_REGION_SIZE),
                        MemoryRegion::new(&raw const c[..], 3 * MM_REGION_SIZE),
                    ],
                    &config,
                    SBPFVersion::V3,
                )
            }
            .unwrap();
            let can_read = |m: &MemoryMapping, addr| {
                matches!(m.map(AccessType::Load, addr, 8), StableResult::Ok(_))
            };

            assert!(can_read(&mapping, 2 * MM_REGION_SIZE));
            unsafe {
                mapping.get_regions_mut()[0] =
                    MemoryRegion::new(&raw const a[..], 4 * MM_REGION_SIZE);
            }
            mapping.initialize().unwrap();
            assert!(can_read(&mapping, 2 * MM_REGION_SIZE));
        }
    }
}
