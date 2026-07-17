use crate::memory_management::MemoryHandle;
use alloc::sync::Arc;
// UPSTREAM FOLLOW-UP: bare `core::sync::atomic::AtomicU64` is absent on the
// exotic no_std targets that have pointer-width but not 64-bit atomics (e.g.
// thumbv7em-none-eabi, riscv32imac). Every real GPU-runtime target (x86_64,
// aarch64, wasm32, armv7hf) has it, so this is fine for the fork; before
// upstreaming, switch to `portable_atomic::AtomicU64` (as cubecl-ir already
// does) and add portable-atomic as a direct dep to restore those targets.
use core::sync::atomic::{AtomicU64, Ordering};

/// Managed Memory handle
#[derive(Debug)]
pub struct ManagedMemoryHandle {
    descriptor: Arc<ManagedMemoryDescriptor>,
    // Holds only the reference counts of the handle.
    handle_count: Arc<()>,
}

/// Binding of a memory handle
#[derive(Debug)]
pub struct ManagedMemoryBinding {
    descriptor: Arc<ManagedMemoryDescriptor>,
}

impl Clone for ManagedMemoryHandle {
    fn clone(&self) -> Self {
        Self {
            descriptor: self.descriptor.clone(),
            handle_count: self.handle_count.clone(),
        }
    }
}

/// Managed memory descriptor.
///
/// The location is a packed `AtomicU64`: multiple handles share the same
/// descriptor via `Arc`, the memory management system updates the location
/// after creation (e.g. during `reserve` / `bind`), and the location is READ
/// from other threads (the CUDA deferred-stream-dispatch thread resolves
/// bindings via `find`). The previous `Cell<MemoryLocation>` +
/// `unsafe impl Sync` relied on "all access happens on the device thread",
/// which the dispatch-thread reads violate — an unsynchronized reader could
/// see a torn or stale (uninitialized: pool 0 / page 0) location, surfacing
/// as "Memory page 0 doesn't exist" under load. The atomic makes every read
/// an untorn snapshot with Release/Acquire visibility, and the type is
/// honestly `Send + Sync` with no unsafe impls.
pub(crate) struct ManagedMemoryDescriptor {
    pub(crate) id: ManagedMemoryId,
    location: AtomicU64,
}

impl core::fmt::Debug for ManagedMemoryDescriptor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ManagedMemoryDescriptor")
            .field("id", &self.id)
            .field("location", &self.location())
            .finish()
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
/// Managed memory unique identifier.
pub struct ManagedMemoryId {
    pub(crate) value: usize,
}

impl PartialEq for ManagedMemoryDescriptor {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for ManagedMemoryDescriptor {}

#[derive(Clone, Copy, Debug)]
/// Defines where the [`ManagedMemoryId`] is located.
pub(crate) struct MemoryLocation {
    /// The memory pool index in the global memory management.
    pub pool: u8,
    /// The memory page index in a memory pool.
    pub page: u16,
    /// The memory slice index in a memory page.
    pub slice: u32,
    /// Whether the memory location is known/initialized.
    pub init: u8,
}

impl ManagedMemoryDescriptor {
    /// Update the memory location for the given [`ManagedMemoryId`].
    pub(crate) fn update_location(&self, location: MemoryLocation) {
        self.location.store(location.to_bits(), Ordering::Release);
    }

    /// Update only the slice position for the given [`ManagedMemoryId`].
    ///
    /// Mutations still happen on a single thread (the memory-management
    /// side), so a load + store read-modify-write cannot lose a concurrent
    /// update; the atomic exists so cross-thread READERS see untorn,
    /// ordered snapshots.
    pub(crate) fn update_slice(&self, slice: u32) {
        let mut loc = MemoryLocation::from_bits(self.location.load(Ordering::Acquire));
        loc.slice = slice;
        self.location.store(loc.to_bits(), Ordering::Release);
    }

    /// Update only the memory page position for the given [`ManagedMemoryId`].
    pub fn update_page(&self, page: u16) {
        let mut loc = MemoryLocation::from_bits(self.location.load(Ordering::Acquire));
        loc.page = page;
        self.location.store(loc.to_bits(), Ordering::Release);
    }

    /// Retrieves the current location.
    pub(crate) fn location(&self) -> MemoryLocation {
        MemoryLocation::from_bits(self.location.load(Ordering::Acquire))
    }

    pub(crate) fn slice(&self) -> usize {
        self.location().slice as usize
    }

    pub(crate) fn page(&self) -> usize {
        self.location().page as usize
    }
}

impl MemoryLocation {
    /// Creates a new memory location.
    pub(crate) fn new(pool: u8, page: u16, slice: u32) -> Self {
        Self {
            pool,
            page,
            slice,
            init: 1,
        }
    }

    /// Creates a new uninitialized memory location.
    pub(crate) fn uninit() -> Self {
        Self {
            pool: 0,
            page: 0,
            slice: 0,
            init: 0,
        }
    }

    /// Packs the location into a single word for atomic storage.
    fn to_bits(self) -> u64 {
        (self.pool as u64)
            | ((self.page as u64) << 8)
            | ((self.slice as u64) << 24)
            | ((self.init as u64) << 56)
    }

    /// Unpacks a location packed by [`to_bits`](Self::to_bits).
    fn from_bits(bits: u64) -> Self {
        Self {
            pool: (bits & 0xFF) as u8,
            page: ((bits >> 8) & 0xFFFF) as u16,
            slice: ((bits >> 24) & 0xFFFF_FFFF) as u32,
            init: ((bits >> 56) & 0xFF) as u8,
        }
    }
}

impl ManagedMemoryHandle {
    /// Creates a new managed memory handle.
    pub fn new() -> Self {
        let value = Self::gen_id();

        Self {
            descriptor: Arc::new(ManagedMemoryDescriptor {
                id: ManagedMemoryId { value },
                location: AtomicU64::new(MemoryLocation::uninit().to_bits()),
            }),
            handle_count: Arc::new(()),
        }
    }

    /// Retrieves the descriptor for the current handle.
    pub(crate) fn descriptor(&self) -> &ManagedMemoryDescriptor {
        &self.descriptor
    }

    /// Return whether the current handle can be modified in-place.
    pub fn can_mut(&self) -> bool {
        Arc::strong_count(&self.handle_count) <= 2
    }

    /// Return whether the current handle is free.
    pub fn is_free(&self) -> bool {
        Arc::strong_count(&self.descriptor) <= 1
    }

    /// Returns the binding for the current handle.
    pub fn binding(self) -> ManagedMemoryBinding {
        ManagedMemoryBinding {
            descriptor: self.descriptor.clone(),
        }
    }

    fn gen_id() -> usize {
        static COUNTER: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
        let value = COUNTER.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        if value == usize::MAX {
            core::panic!("Memory ID overflowed");
        }
        value
    }
}

impl ManagedMemoryBinding {
    /// Retrieves the descriptor for the current binding.
    pub(crate) fn descriptor(&self) -> &ManagedMemoryDescriptor {
        &self.descriptor
    }
}

impl Default for ManagedMemoryHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for ManagedMemoryBinding {
    fn clone(&self) -> Self {
        Self {
            descriptor: self.descriptor.clone(),
        }
    }
}

impl MemoryHandle<ManagedMemoryBinding> for ManagedMemoryHandle {
    fn can_mut(&self) -> bool {
        self.can_mut()
    }

    fn binding(self) -> ManagedMemoryBinding {
        self.binding()
    }
}

/// Calculates a best-effort heuristic for the alignment of row-aligned tensors.
/// Prefers contiguous alignments for unit dimensions, 16-byte minimum alignment for non-unit,
/// scaling with input size up to `buffer_align`.
pub fn optimal_align(shape: usize, elem_size: usize, buffer_align: usize) -> usize {
    if shape == 1 {
        elem_size
    } else {
        (shape * elem_size)
            .next_power_of_two()
            .clamp(16, buffer_align)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_id_mutability() {
        let handle1 = ManagedMemoryHandle::new();
        handle1.descriptor().update_slice(4);
        assert_eq!(handle1.descriptor().slice(), 4);

        let handle2 = ManagedMemoryHandle::new();
        handle2
            .clone()
            .descriptor()
            .update_location(handle1.descriptor().location());
        assert_eq!(handle2.descriptor().slice(), 4);
    }

    #[test]
    fn test_location_visible_through_shared_arc() {
        let handle = ManagedMemoryHandle::new();
        let handle2 = handle.clone();

        let location = MemoryLocation::new(1, 2, 3);
        handle.descriptor().update_location(location);

        assert_eq!(handle2.descriptor().location().pool, 1);
        assert_eq!(handle2.descriptor().location().page, 2);
        assert_eq!(handle2.descriptor().location().slice, 3);
        assert_eq!(handle2.descriptor().location().init, 1);

        handle.descriptor().update_slice(42);
        assert_eq!(handle2.descriptor().slice(), 42);
    }
}
