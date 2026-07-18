use crate::{
    memory_management::{BytesFormat, MemoryLocation, MemoryUsage},
    server::IoError,
    storage::{ComputeStorage, StorageUtilization},
};

use alloc::vec::Vec;
use cubecl_common::backtrace::BackTrace;

use super::{ManagedMemoryBinding, ManagedMemoryHandle, MemoryPool, Slice, calculate_padding};

/// A memory pool that allocates buffers in a range of sizes and reuses them to minimize allocations.
///
/// - Only one slice is supported per page, due to the limitations in WGPU where each buffer should only bound with
///   either read only or `read_write` slices but not a mix of both.
/// - The pool uses a ring buffer to efficiently manage and reuse pages.
///
/// Pages are stored in stable slots: deallocating a page leaves a `None`
/// tombstone instead of compacting the vector, so a page index recorded in a
/// binding's descriptor stays valid for the lifetime of the pool. The previous
/// drain-and-renumber cleanup left bindings whose descriptor had diverged from
/// the page's current handle pointing at stale indices ("Memory page N doesn't
/// exist" panics under pool pressure). Tombstoned slots are reused by later
/// allocations; a freed page has no live handles (that is the dealloc
/// criterion), so slot reuse cannot alias an outstanding binding.
pub struct ExclusiveMemoryPool {
    pages: Vec<Option<MemoryPage>>,
    alignment: u64,
    dealloc_period: u64,
    last_dealloc_check: u64,
    max_alloc_size: u64,
    cur_avg_size: f64,
    location_base: MemoryLocation,
}

impl core::fmt::Display for ExclusiveMemoryPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_fmt(format_args!(
            " - Exclusive Pool max_alloc_size={}\n",
            BytesFormat::new(self.max_alloc_size)
        ))?;

        for page in self.pages.iter().flatten() {
            let is_free = page.slice.is_free();
            let size = BytesFormat::new(page.slice.effective_size());

            f.write_fmt(format_args!("   - Page {size} is_free={is_free}\n"))?;
        }

        if self.pages.iter().flatten().next().is_some() {
            f.write_fmt(format_args!("\n{}\n", self.get_memory_usage()))?;
        }

        Ok(())
    }
}

const SIZE_AVG_DECAY: f64 = 0.01;

// How many times to find the allocation 'free' before deallocating it.
const ALLOC_AFTER_FREE: u32 = 5;

struct MemoryPage {
    slice: Slice,
    alloc_size: u64,
    free_count: u32,
}

impl ExclusiveMemoryPool {
    pub(crate) fn new(
        max_alloc_size: u64,
        alignment: u64,
        dealloc_period: u64,
        pool_pos: u8,
    ) -> Self {
        // Pages should be allocated to be aligned.
        assert_eq!(max_alloc_size % alignment, 0);

        Self {
            pages: Vec::new(),
            alignment,
            dealloc_period,
            last_dealloc_check: 0,
            max_alloc_size,
            cur_avg_size: max_alloc_size as f64 / 2.0,
            location_base: MemoryLocation::new(pool_pos, 0, 0),
        }
    }

    /// Finds a free page that can contain the given size
    /// Returns a slice on that page if successful.
    fn get_free_page(&mut self, size: u64) -> Option<&mut MemoryPage> {
        // Return the smallest free page that fits.
        self.pages
            .iter_mut()
            .flatten()
            .filter(|page| page.alloc_size >= size && page.slice.is_free())
            .min_by_key(|page| page.free_count)
    }

    fn alloc_page<Storage: ComputeStorage>(
        &mut self,
        storage: &mut Storage,
        size: u64,
    ) -> Result<(usize, &mut MemoryPage), IoError> {
        let alloc_size = (self.cur_avg_size as u64)
            .max(size)
            .next_multiple_of(self.alignment);

        let storage = storage.alloc(alloc_size)?;

        let padding = calculate_padding(size, self.alignment);
        let mut slice = Slice::new(storage, padding);

        // Return a smaller part of the slice. By construction, we only ever
        // get a page with a big enough size, so this is ok to do.
        slice.storage.utilization = StorageUtilization { offset: 0, size };
        slice.padding = padding;

        let page = MemoryPage {
            slice,
            alloc_size,
            // Start the allocation at 'almost ready to free'. Every use will decrement this.
            // This means allocations start as "suspected as unused" and over time will be kept for longer.
            free_count: ALLOC_AFTER_FREE - 1,
        };

        // Reuse a tombstoned slot when one exists so indices stay dense-ish
        // without ever moving a live page.
        let idx = match self.pages.iter().position(Option::is_none) {
            Some(idx) => {
                self.pages[idx] = Some(page);
                idx
            }
            None => {
                self.pages.push(Some(page));
                self.pages.len() - 1
            }
        };

        Ok((idx, self.pages[idx].as_mut().expect("slot just filled")))
    }
}

impl MemoryPool for ExclusiveMemoryPool {
    fn accept(&self, size: u64) -> bool {
        self.max_alloc_size >= size
    }

    /// Reserves memory of specified size using the reserve algorithm, and return
    /// a handle to the reserved memory.
    ///
    /// Also clean ups, merging free slices together if permitted by the merging strategy
    fn try_reserve(&mut self, size: u64) -> Option<ManagedMemoryHandle> {
        self.cur_avg_size =
            self.cur_avg_size * (1.0 - SIZE_AVG_DECAY) + size as f64 * SIZE_AVG_DECAY;

        let padding = calculate_padding(size, self.alignment);

        self.get_free_page(size).map(|page| {
            // Return a smaller part of the slice. By construction, we only ever
            // get a page with a big enough size, so this is ok to do.
            page.slice.storage.utilization = StorageUtilization { offset: 0, size };
            page.slice.padding = padding;
            page.free_count = page.free_count.saturating_sub(1);
            page.slice.handle.clone()
        })
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip(self, storage))
    )]
    fn alloc<Storage: ComputeStorage>(
        &mut self,
        storage: &mut Storage,
        size: u64,
    ) -> Result<ManagedMemoryHandle, IoError> {
        if size > self.max_alloc_size {
            return Err(IoError::BufferTooBig {
                size,
                backtrace: BackTrace::capture(),
            });
        }

        let (idx, page) = self.alloc_page(storage, size)?;
        let handle = page.slice.handle.clone();
        let mut location = self.location_base;
        location.page = idx as u16;
        handle.descriptor().update_location(location);

        Ok(handle)
    }

    fn get_memory_usage(&self) -> MemoryUsage {
        let used_slices: Vec<_> = self
            .pages
            .iter()
            .flatten()
            .filter(|page| !page.slice.is_free())
            .collect();

        MemoryUsage {
            number_allocs: used_slices.len() as u64,
            bytes_in_use: used_slices
                .iter()
                .map(|page| page.slice.storage.size())
                .sum(),
            bytes_padding: used_slices.iter().map(|page| page.slice.padding).sum(),
            bytes_reserved: self.pages.iter().flatten().map(|page| page.alloc_size).sum(),
        }
    }

    fn cleanup<Storage: ComputeStorage>(
        &mut self,
        storage: &mut Storage,
        alloc_nr: u64,
        explicit: bool,
    ) {
        // Check such that an alloc is free after at most dealloc_period.
        let check_period = self.dealloc_period / (ALLOC_AFTER_FREE as u64);

        if explicit || alloc_nr - self.last_dealloc_check >= check_period {
            self.last_dealloc_check = alloc_nr;

            for slot in self.pages.iter_mut() {
                let Some(page) = slot else { continue };
                if page.slice.is_free() {
                    page.free_count += 1;

                    // If free found is sufficiently high (ie. we've seen this alloc as free multiple times,
                    // without it being used in the meantime), deallocate it. The
                    // slot keeps its index as a tombstone — surviving pages
                    // never move, so binding descriptors stay valid.
                    if page.free_count >= ALLOC_AFTER_FREE || explicit {
                        storage.dealloc(page.slice.storage.id);
                        *slot = None;
                    }
                }
            }
        }
    }

    fn bind(
        &mut self,
        old: ManagedMemoryHandle,
        new: ManagedMemoryHandle,
        cursor: u64,
    ) -> Result<(), IoError> {
        let id_old = old.descriptor();
        let page_index = id_old.page();
        let page = self
            .pages
            .get_mut(page_index)
            .and_then(Option::as_mut)
            .ok_or_else(|| IoError::NotFound {
                backtrace: BackTrace::capture(),
                reason: alloc::format!("Memory page {} doesn't exist", page_index).into(),
            })?;
        new.descriptor().update_location(id_old.location());

        page.slice.handle = new;
        page.slice.cursor = cursor;

        Ok(())
    }

    fn find(&self, binding: &ManagedMemoryBinding) -> Result<&Slice, IoError> {
        let binding_descriptor = binding.descriptor();
        let page_index = binding_descriptor.page();

        let page = self
            .pages
            .get(page_index)
            .and_then(Option::as_ref)
            .ok_or_else(|| IoError::NotFound {
                backtrace: BackTrace::capture(),
                reason: alloc::format!("Memory page {} doesn't exist", page_index).into(),
            })?;

        Ok(&page.slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::IoError;
    use crate::storage::BytesStorage;

    const ALIGN: u64 = 32;
    const MAX: u64 = 1024;

    /// Regression for the CUDA reclaim race (issue laurigates/cubecl#2, upstream
    /// tracel-ai/cubecl#1401 / #1384).
    ///
    /// Reproduces the *pool-layer mechanism* behind the reported panic, without
    /// CUDA: an OOM reclaim (`cleanup(explicit=true)`, as
    /// `MemoryManagement::reserve` invokes it) tombstones a fully-free page, and
    /// a surviving binding to that page index then resolves to
    /// [`IoError::NotFound`] — never a wrong slice, never a panic. The CUDA
    /// server must translate that `NotFound` into a recoverable stream error
    /// (see `cubecl-cuda` `launch_checked`), which is the on-GPU half of the
    /// fix and is validated on hardware.
    ///
    /// Note on the setup: a page can only be `is_free()` while a binding still
    /// points at its slot if the slot was rebound to a *new* descriptor — a
    /// same-descriptor binding holds the `Arc` that `is_free()` counts, so it
    /// would keep the page non-free (see `handle.rs`). The `bind()` step below
    /// is therefore load-bearing, not incidental.
    #[test_log::test]
    fn reclaim_tombstones_page_referenced_by_stale_binding() {
        let mut storage = BytesStorage::default();
        let mut pool = ExclusiveMemoryPool::new(MAX, ALIGN, u64::MAX, 0);

        // Allocate page 0; its occupant is descriptor D1 (held by `h1`).
        let h1 = pool.alloc(&mut storage, 512).unwrap();

        // Rebind the slot to a NEW occupant D2 at stream cursor 5, keeping the
        // OLD binding (D1) alive — as an in-flight kernel holds a binding to a
        // page whose slot has since been reused.
        let h2 = ManagedMemoryHandle::new();
        pool.bind(h1.clone(), h2.clone(), 5).unwrap();
        let stale = h1.binding(); // ManagedMemoryBinding on D1, page index 0.
        drop(h2); // D2 now held only by slice.handle -> the page is free.
        assert!(
            pool.pages[0].as_ref().unwrap().slice.is_free(),
            "page must be free for the reclaim to consider it"
        );

        // The OOM reclaim path: `MemoryManagement::reserve` calls this on the
        // first alloc failure.
        pool.cleanup(&mut storage, 1, true);
        assert!(pool.pages[0].is_none(), "free page was tombstoned");

        // The still-queued kernel resolves its binding -> the panic source.
        // The pool returns a graceful NotFound (the CUDA server must not
        // `.expect()` on it).
        assert!(
            matches!(pool.find(&stale), Err(IoError::NotFound { .. })),
            "stale binding must resolve to NotFound, not a wrong slice or panic"
        );
    }

    /// A fully-free page with NO surviving binding is the ordinary reclaim
    /// target: `cleanup(explicit=true)` returns it to the driver and tombstones
    /// the slot. Guards against a fix that over-corrects and stops reclaiming.
    #[test_log::test]
    fn reclaim_frees_unreferenced_page() {
        let mut storage = BytesStorage::default();
        let mut pool = ExclusiveMemoryPool::new(MAX, ALIGN, u64::MAX, 0);

        let h1 = pool.alloc(&mut storage, 512).unwrap();
        assert!(pool.pages[0].is_some());
        drop(h1); // no binding survives -> page is free and unreferenced.

        pool.cleanup(&mut storage, 1, true);
        assert!(pool.pages[0].is_none(), "unreferenced free page reclaimed");
    }
}
