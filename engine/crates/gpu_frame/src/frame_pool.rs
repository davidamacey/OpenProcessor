//! Device buffers from one stream-ordered memory pool, each charged to the engine's cap
//! (plan 17 section 2.3, items 2 and the table's rows charged to the cap).
//!
//! A buffer is allocated on a stream and freed on that same stream when dropped
//! (`cuMemAllocFromPoolAsync`, `cuMemFreeAsync`): work queued on that stream before the drop
//! completes before the memory is reused. Work on any other stream that touched the buffer must
//! have been waited for before the drop; that is the owner's rule, as in the Python engine
//! (`engine.py`: "every path that drops the frame has waited for this stream"). The buffer keeps
//! its stream alive, so the stream cannot be destroyed first.
//!
//! The pool keeps freed memory cached up to its release threshold: the cap, plus the bytes of
//! other users of the pool that the cap does not count (nvJPEG's lane buffers,
//! [`FramePool::with_lane_budget`]). Under one threshold for both, the lanes' live buffers would
//! push the frames' freed memory back to the driver at each synchronisation
//! (stream-ordered allocator: <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MALLOC__ASYNC.html>).

use std::fmt;
use std::sync::Arc;

use crate::budget::{CapExceeded, Charge, DeviceCap};
use crate::cuda::{Context, CudaError, DeviceRange, Fault, MemPool, PoolAlloc, Stream};

/// A device allocation that failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllocError {
    /// The engine's own cap refused it.
    Cap(CapExceeded),
    /// The driver refused it (`CUDA_ERROR_OUT_OF_MEMORY`, or another code).
    Cuda(CudaError),
}

impl AllocError {
    /// Whether the photo answers `gpu_memory`.
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Self::Cap(_) => true,
            Self::Cuda(e) => e.fault() == Fault::OutOfMemory,
        }
    }
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cap(e) => e.fmt(f),
            Self::Cuda(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for AllocError {}

impl From<CudaError> for AllocError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

/// The pool every frame, scratch buffer and weight set comes from, and the cap they count
/// against. nvJPEG's lane buffers come from it too, outside the cap (`nvjpeg/alloc.rs`).
#[derive(Clone)]
pub struct FramePool {
    pub(crate) pool: Arc<MemPool>,
    cap: Arc<DeviceCap>,
}

impl fmt::Debug for FramePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FramePool")
            .field("cap", &self.cap)
            .finish_non_exhaustive()
    }
}

/// The bytes of freed memory the pool keeps: the cap and the lanes' bytes beside it.
fn release_threshold(cap_bytes: usize, lane_bytes: u64) -> u64 {
    (cap_bytes as u64).saturating_add(lane_bytes)
}

impl FramePool {
    /// A pool on the context's device whose live bytes are capped by `cap`, with no decode lanes
    /// to keep memory for.
    ///
    /// # Errors
    ///
    /// [`CudaError`] when the device memory pool cannot be created on the context.
    pub fn new(ctx: &Arc<Context>, cap: Arc<DeviceCap>) -> Result<Self, CudaError> {
        Self::with_lane_budget(ctx, cap, 0)
    }

    /// [`FramePool::new`] for a pool that nvJPEG's decode lanes also allocate from: `lane_bytes`
    /// is what they hold at most, outside `cap`, and is added to the release threshold. Nothing
    /// is reserved and the cap is not raised.
    ///
    /// # Errors
    ///
    /// [`CudaError`] when the device memory pool cannot be created on the context.
    pub fn with_lane_budget(
        ctx: &Arc<Context>,
        cap: Arc<DeviceCap>,
        lane_bytes: u64,
    ) -> Result<Self, CudaError> {
        let pool = MemPool::new(ctx, release_threshold(cap.limit(), lane_bytes))?;
        Ok(Self {
            pool: Arc::new(pool),
            cap,
        })
    }

    /// The cap this pool charges.
    pub fn cap(&self) -> &Arc<DeviceCap> {
        &self.cap
    }

    /// The context of the pool's device.
    pub fn context(&self) -> &Arc<Context> {
        self.pool.context()
    }

    /// Device bytes the pool holds from the driver now (live buffers and cached freed memory;
    /// `CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT`, CUDA 13.x driver API, stream-ordered memory
    /// allocator group).
    ///
    /// # Errors
    ///
    /// [`CudaError`] when the driver refuses the attribute read.
    pub fn reserved(&self) -> Result<u64, CudaError> {
        self.pool.reserved_bytes()
    }

    /// [`FramePool::reserved`] as a reading that keeps the driver's pool alive and not the cap, so
    /// what granted the cap can hold the reading without holding itself.
    pub fn reserved_reader(&self) -> impl Fn() -> Result<u64, CudaError> + Send + Sync + use<> {
        let pool = Arc::clone(&self.pool);
        move || pool.reserved_bytes()
    }

    /// The most device bytes the pool held at once (`CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH`).
    ///
    /// # Errors
    ///
    /// [`CudaError`] when the driver refuses the attribute read.
    pub fn reserved_peak(&self) -> Result<u64, CudaError> {
        self.pool.reserved_peak_bytes()
    }

    /// Give the pool's cached, unused memory back to the driver. The context is synchronised
    /// first so every queued stream-ordered free has run (the Programming Guide's pattern:
    /// `cuMemPoolTrimTo` releases only memory the pool already holds free), then the pool is
    /// trimmed to zero; live buffers stay. Returns the bytes the pool held before and after.
    ///
    /// # Errors
    ///
    /// [`CudaError`] when the synchronisation, the attribute reads or the trim fail.
    pub fn trim_idle(&self) -> Result<(u64, u64), CudaError> {
        self.context().synchronize()?;
        let before = self.reserved()?;
        self.pool.trim_to(0)?;
        Ok((before, self.reserved()?))
    }

    /// `bytes` of uninitialised device memory (at least one byte is allocated), usable in order
    /// on `stream`, charged to the cap until dropped.
    ///
    /// # Errors
    ///
    /// [`AllocError::Cap`] when the charge would pass the engine's cap; [`AllocError::Cuda`] when
    /// the driver refuses the allocation.
    pub fn alloc(&self, bytes: usize, stream: &Arc<Stream>) -> Result<DeviceBuf, AllocError> {
        let size = bytes.max(1);
        let charge = self.cap.charge(size).map_err(AllocError::Cap)?;
        let alloc = self.pool.alloc(size, stream)?;
        Ok(DeviceBuf {
            alloc,
            len: bytes,
            _charge: charge,
        })
    }

    /// A buffer holding `data`, readable from any stream once this returns: the copy is queued
    /// on `stream` and the stream is waited for before the buffer is handed out. Kernels on other
    /// streams would otherwise read it before the copy lands (the throwaway pipeline's
    /// illegal-address crash with weight sets shared across lanes; "API synchronization
    /// behavior", <https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html>).
    ///
    /// # Errors
    ///
    /// [`AllocError::Cap`] or [`AllocError::Cuda`] when the allocation fails; [`AllocError::Cuda`]
    /// when the copy or the stream wait fails.
    pub fn upload(&self, data: &[u8], stream: &Arc<Stream>) -> Result<DeviceBuf, AllocError> {
        let buf = self.upload_ordered(data, stream)?;
        stream.synchronize()?;
        Ok(buf)
    }

    /// A buffer holding `data` for work queued on `stream` only: the copy is queued and not
    /// waited for. Work queued on `stream` after this call runs after the copy (work in one
    /// stream runs in issue order, CUDA Programming Guide, "Streams"); work on any other stream
    /// would race it and needs [`FramePool::upload`]. `data` must be pageable host memory, which
    /// the driver stages before the call returns ([`Stream::copy_from_host`]), so it may be
    /// dropped at once.
    ///
    /// # Errors
    ///
    /// [`AllocError::Cap`] or [`AllocError::Cuda`] when the allocation fails; [`AllocError::Cuda`]
    /// when the copy fails.
    pub fn upload_ordered(
        &self,
        data: &[u8],
        stream: &Arc<Stream>,
    ) -> Result<DeviceBuf, AllocError> {
        let buf = self.alloc(data.len(), stream)?;
        stream.copy_from_host(&buf, 0, data)?;
        Ok(buf)
    }
}

/// Device memory from the [`FramePool`], charged to the cap, freed on its stream when dropped.
pub struct DeviceBuf {
    alloc: PoolAlloc,
    len: usize,
    // Declared after `alloc`: the bytes are freed before the cap is credited.
    _charge: Charge,
}

impl fmt::Debug for DeviceBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuf")
            .field("ptr", &self.alloc.ptr())
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl DeviceBuf {
    /// The stream the buffer was allocated on and is freed on.
    pub fn stream(&self) -> &Arc<Stream> {
        self.alloc.stream()
    }

    /// The length in bytes that was asked for (the allocation is at least one byte).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether zero bytes were asked for.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl DeviceRange for DeviceBuf {
    fn device_addr(&self) -> u64 {
        self.alloc.ptr()
    }

    fn byte_len(&self) -> usize {
        self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_release_threshold_counts_the_lanes_beside_the_cap() {
        assert_eq!(release_threshold(4 << 30, 0), 4 << 30);
        assert_eq!(
            release_threshold(4 << 30, 5_305_587_712),
            (4 << 30) + 5_305_587_712
        );
        assert_eq!(release_threshold(1 << 30, u64::MAX), u64::MAX);
    }
}
