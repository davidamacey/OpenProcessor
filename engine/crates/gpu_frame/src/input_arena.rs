//! The input arena (the region of plan 17 section 2.3 item 3): one device allocation whose slots
//! carry every model input. Round-1 and round-2 kernels write a photo's inputs into slots; the
//! in-process sessions copy each slot into their own input on the card ([`crate::DeviceRange`]).
//!
//! * It is one synchronous `cuMemAlloc` (cudarc's `result::malloc_sync`), freed when the last
//!   holder (the arena or a slot) is dropped.
//! * A slot goes back to the free list ([`free_list`]) when dropped. Its holder drops it only
//!   after its call ended and the stream that wrote it was waited for, or hands it back behind a
//!   gate ([`InputSlot::release_after`]): the slot is then not reused before the device is done
//!   reading it.

pub mod free_list;

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use cudakit::cudarc::driver::result;

use self::free_list::{ALIGN, Gate, Refused, Slab, SlabUsage, SliceError};
use crate::cuda::{Context, CudaError, DeviceRange};

struct ArenaMemory {
    ctx: Arc<Context>,
    ptr: u64,
    len: usize,
    slab: Slab,
}

impl ArenaMemory {
    /// One `cuMemAlloc` of `bytes` and its slab.
    fn alloc(ctx: &Arc<Context>, bytes: usize) -> Result<Self, CudaError> {
        let slab = Slab::new(bytes).ok_or_else(|| {
            CudaError::invalid(format!(
                "region of {bytes} bytes: not a positive multiple of {ALIGN}"
            ))
        })?;
        ctx.bind()?;
        // SAFETY: a plain synchronous allocation; the pointer is owned by the returned value from
        // the next statement on, which frees it.
        let ptr = ctx.check("cuMemAlloc", unsafe { result::malloc_sync(bytes) })?;
        Ok(Self {
            ctx: ctx.clone(),
            ptr,
            len: bytes,
            slab,
        })
    }
}

impl Drop for ArenaMemory {
    fn drop(&mut self) {
        if self.ctx.bind().is_ok() {
            // SAFETY: `ptr` is the base of this region's own cuMemAlloc allocation, freed once;
            // no slice remains (each holds this value).
            let _ = unsafe { result::free_sync(self.ptr) };
        }
    }
}

/// The allocation and its slab.
#[derive(Clone)]
pub struct InputArena {
    mem: Arc<ArenaMemory>,
}

impl fmt::Debug for InputArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InputArena")
            .field("len", &self.mem.len)
            .finish()
    }
}

impl InputArena {
    /// Allocate `bytes` (a positive multiple of 256).
    ///
    /// # Errors
    ///
    /// [`CudaError::Invalid`] when `bytes` is not a positive multiple of the alignment;
    /// [`CudaError::Driver`] when the allocation fails.
    pub fn new(ctx: &Arc<Context>, bytes: usize) -> Result<Self, CudaError> {
        Ok(Self {
            mem: Arc::new(ArenaMemory::alloc(ctx, bytes)?),
        })
    }

    /// The region's size in bytes.
    pub fn len(&self) -> usize {
        self.mem.len
    }

    /// Whether the region has no bytes (never: the size is positive).
    pub fn is_empty(&self) -> bool {
        self.mem.len == 0
    }

    /// The context the region belongs to.
    pub fn context(&self) -> &Arc<Context> {
        &self.mem.ctx
    }

    /// A slice of `bytes`, waiting at most `wait` for room; for async callers.
    ///
    /// # Errors
    ///
    /// [`SliceError::TooLarge`] when `bytes` is larger than the whole region;
    /// [`SliceError::Overload`] when no room freed within `wait`.
    pub async fn slice(&self, bytes: usize, wait: Duration) -> Result<InputSlot, SliceError> {
        let offset = self.mem.slab.take(bytes, wait).await?;
        Ok(self.slice_at(offset, bytes))
    }

    fn slice_at(&self, offset: usize, len: usize) -> InputSlot {
        InputSlot {
            mem: self.mem.clone(),
            offset,
            len,
            gate: None,
        }
    }

    /// A slice of `bytes` when the region has a block for it now, never waiting.
    ///
    /// # Errors
    ///
    /// [`Refused`] when `bytes` is larger than the whole region or no block holds it now, with
    /// the slab's state at the refusal.
    pub fn slice_now(&self, bytes: usize) -> Result<InputSlot, Refused> {
        let offset = self.mem.slab.take_now(bytes)?;
        Ok(self.slice_at(offset, bytes))
    }

    /// The same for a pool thread.
    ///
    /// # Errors
    ///
    /// [`SliceError::TooLarge`] when `bytes` is larger than the whole region;
    /// [`SliceError::Overload`] when no room freed within `wait`.
    pub fn slice_blocking(&self, bytes: usize, wait: Duration) -> Result<InputSlot, SliceError> {
        let offset = self.mem.slab.take_blocking(bytes, wait)?;
        Ok(self.slice_at(offset, bytes))
    }

    /// What the slab holds now.
    pub fn usage(&self) -> SlabUsage {
        self.mem.slab.usage()
    }

    /// Whether `slice` is a slice of this region.
    pub fn owns(&self, slice: &InputSlot) -> bool {
        Arc::ptr_eq(&self.mem, &slice.mem)
    }
}

/// `len` bytes of the region at `offset`, given back to the slab when dropped.
pub struct InputSlot {
    mem: Arc<ArenaMemory>,
    offset: usize,
    len: usize,
    gate: Option<Arc<dyn Gate>>,
}

impl fmt::Debug for InputSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InputSlot")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl InputSlot {
    /// Hand the slice back to the slab when dropped only once `gate` is complete: the device may
    /// still be reading it (a model's queued copy out of the slot), and nothing may be written
    /// into the slot before. The slot returns at once when the gate is already complete.
    pub fn release_after(&mut self, gate: Arc<dyn Gate>) {
        self.gate = Some(gate);
    }

    /// The offset inside the region.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The length asked for.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the slice has zero bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl DeviceRange for InputSlot {
    fn device_addr(&self) -> u64 {
        self.mem.ptr + self.offset as u64
    }

    fn byte_len(&self) -> usize {
        self.len
    }
}

impl Drop for InputSlot {
    fn drop(&mut self) {
        match self.gate.take() {
            Some(gate) => self.mem.slab.give_after(self.offset, self.len, gate),
            None => self.mem.slab.give(self.offset, self.len),
        }
    }
}
