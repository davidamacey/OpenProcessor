//! The region: one device allocation exported to the model server, whose slices carry every model
//! input (plan 17 section 2.3 item 3; the Python engine's `transport.py`).
//!
//! * It is one synchronous `cuMemAlloc`, never pool memory: memory from a stream-ordered pool
//!   cannot be exported with `cuIpcGetMemHandle`, which needs the base of a `cuMemAlloc`
//!   allocation (<https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html>,
//!   `cuIpcGetMemHandle`). cudarc's `result::malloc_sync` is that call.
//! * Its 64-byte IPC handle is what the model server's `CudaSharedMemoryRegister` takes as
//!   `raw_handle` over gRPC.
//! * It is freed only when nothing may still import it: the memory is released when the last
//!   holder (the region or a slice) is dropped AND the model server holds no registration of it.
//!   A region still registered when dropped is left to process exit: freeing exported memory
//!   before the importer closed it is undefined behaviour (CUDA documentation of
//!   `cuIpcCloseMemHandle`), so "unregister, then free" is the only order this type allows.
//! * A slice goes back to the slab when dropped. Its holder drops it only after its call ended
//!   and the stream that wrote it was waited for, or hands it back behind a gate
//!   ([`Slice::release_after`]): the slot is then not reused before the device is done reading it.

use std::fmt;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use cudakit::cudarc::driver::{result, sys};

use crate::cuda::{Context, CudaError, DeviceRange};
use crate::slab::{ALIGN, Gate, Refused, Slab, SlabUsage, SliceError};

/// The size of a CUDA IPC memory handle (`CU_IPC_HANDLE_SIZE`).
pub const IPC_HANDLE_BYTES: usize = 64;

struct RegionMemory {
    ctx: Arc<Context>,
    ptr: u64,
    len: usize,
    handle: [u8; IPC_HANDLE_BYTES],
    slab: Slab,
    /// The model server may hold an import: set by a successful register, cleared by a
    /// successful unregister (`model_server.rs`).
    registered: Arc<AtomicBool>,
}

impl RegionMemory {
    /// One `cuMemAlloc` of `bytes` and its slab, not yet exported.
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
            handle: [0; IPC_HANDLE_BYTES],
            slab,
            registered: Arc::new(AtomicBool::new(false)),
        })
    }
}

impl Drop for RegionMemory {
    fn drop(&mut self) {
        if self.registered.load(Ordering::Acquire) {
            // The model server may still map it: left to process exit (see the module docs).
            return;
        }
        if self.ctx.bind().is_ok() {
            // SAFETY: `ptr` is the base of this region's own cuMemAlloc allocation, freed once;
            // no slice remains (each holds this value), and no importer holds it (checked above).
            let _ = unsafe { result::free_sync(self.ptr) };
        }
    }
}

/// The exported allocation and its slab.
#[derive(Clone)]
pub struct Region {
    mem: Arc<RegionMemory>,
}

impl fmt::Debug for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Region")
            .field("len", &self.mem.len)
            .field("registered", &self.is_registered())
            .finish()
    }
}

impl Region {
    /// Allocate `bytes` (a positive multiple of 256) and export it.
    ///
    /// # Errors
    ///
    /// [`CudaError::Invalid`] when `bytes` is not a positive multiple of the alignment;
    /// [`CudaError::Driver`] when the allocation or its export fails.
    pub fn new(ctx: &Arc<Context>, bytes: usize) -> Result<Self, CudaError> {
        let mut mem = RegionMemory::alloc(ctx, bytes)?;
        let mut handle = MaybeUninit::<sys::CUipcMemHandle>::zeroed();
        // SAFETY: `ptr` is the base of a live cuMemAlloc allocation of this context (the only
        // kind cuIpcGetMemHandle exports); the out-parameter is valid for one handle.
        let rc = unsafe { sys::cuIpcGetMemHandle(handle.as_mut_ptr(), mem.ptr) };
        ctx.check("cuIpcGetMemHandle", rc.result())?;
        // SAFETY: the call succeeded, so the handle was written; it was zeroed before in any case.
        let handle = unsafe { handle.assume_init() };
        for (dst, src) in mem.handle.iter_mut().zip(handle.reserved.iter()) {
            *dst = *src as u8;
        }
        Ok(Self { mem: Arc::new(mem) })
    }

    /// The same allocation and slab, not exported: for the body transport, where the inputs are
    /// copied into the request and the model server never imports the region (its handle is
    /// zeros and it is never registered).
    ///
    /// # Errors
    ///
    /// As [`Region::new`], without the export.
    pub fn local(ctx: &Arc<Context>, bytes: usize) -> Result<Self, CudaError> {
        Ok(Self {
            mem: Arc::new(RegionMemory::alloc(ctx, bytes)?),
        })
    }

    /// The serialized IPC handle the model server's register call takes as `raw_handle`.
    pub fn raw_handle(&self) -> &[u8; IPC_HANDLE_BYTES] {
        &self.mem.handle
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
    pub async fn slice(&self, bytes: usize, wait: Duration) -> Result<Slice, SliceError> {
        let offset = self.mem.slab.take(bytes, wait).await?;
        Ok(self.slice_at(offset, bytes))
    }

    fn slice_at(&self, offset: usize, len: usize) -> Slice {
        Slice {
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
    pub fn slice_now(&self, bytes: usize) -> Result<Slice, Refused> {
        let offset = self.mem.slab.take_now(bytes)?;
        Ok(self.slice_at(offset, bytes))
    }

    /// The same for a pool thread.
    ///
    /// # Errors
    ///
    /// [`SliceError::TooLarge`] when `bytes` is larger than the whole region;
    /// [`SliceError::Overload`] when no room freed within `wait`.
    pub fn slice_blocking(&self, bytes: usize, wait: Duration) -> Result<Slice, SliceError> {
        let offset = self.mem.slab.take_blocking(bytes, wait)?;
        Ok(self.slice_at(offset, bytes))
    }

    /// What the slab holds now.
    pub fn usage(&self) -> SlabUsage {
        self.mem.slab.usage()
    }

    /// Whether the model server may hold a registration of the region.
    pub fn is_registered(&self) -> bool {
        self.mem.registered.load(Ordering::Acquire)
    }

    /// The flag the registration sets and clears (`model_server.rs`).
    pub(crate) fn registration_flag(&self) -> Arc<AtomicBool> {
        self.mem.registered.clone()
    }

    /// Whether `slice` is a slice of this region.
    pub fn owns(&self, slice: &Slice) -> bool {
        Arc::ptr_eq(&self.mem, &slice.mem)
    }
}

/// `len` bytes of the region at `offset`, given back to the slab when dropped.
pub struct Slice {
    mem: Arc<RegionMemory>,
    offset: usize,
    len: usize,
    gate: Option<Arc<dyn Gate>>,
}

impl fmt::Debug for Slice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Slice")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Slice {
    /// Hand the slice back to the slab when dropped only once `gate` is complete: the device may
    /// still be reading it (a model's queued copy out of the slot), and nothing may be written
    /// into the slot before. The slot returns at once when the gate is already complete.
    pub fn release_after(&mut self, gate: Arc<dyn Gate>) {
        self.gate = Some(gate);
    }

    /// The offset inside the region (the model call's `shared_memory_offset`).
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The length asked for (the model call's `shared_memory_byte_size`).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the slice has zero bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl DeviceRange for Slice {
    fn device_addr(&self) -> u64 {
        self.mem.ptr + self.offset as u64
    }

    fn byte_len(&self) -> usize {
        self.len
    }
}

impl Drop for Slice {
    fn drop(&mut self) {
        match self.gate.take() {
            Some(gate) => self.mem.slab.give_after(self.offset, self.len, gate),
            None => self.mem.slab.give(self.offset, self.len),
        }
    }
}
