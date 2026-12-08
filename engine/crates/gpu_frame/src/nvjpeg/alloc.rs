//! The counting allocators nvJPEG's handles are created with (`nvjpegCreateExV2`,
//! `nvjpegBufferDeviceCreateV2`, `nvjpegBufferPinnedCreateV2`: nvJPEG documentation 2.2.8 and
//! 2.2.11): device bytes come from the engine's pool and are counted in one [`ByteCount`], pinned
//! host bytes in another. Part of the nvJPEG binding derived from ortloom (see `ffi.rs` for the
//! source, commit and licence).

use std::ffi::{c_int, c_void};
use std::sync::Arc;

use cudakit::cudarc::driver::{result, sys};

use crate::budget::ByteCount;
use crate::cuda::{Context, MemPool};
use crate::nvjpeg::ffi::CudaStream;

pub(super) type DevMalloc =
    unsafe extern "C" fn(*mut c_void, *mut *mut c_void, usize, CudaStream) -> c_int;
pub(super) type DevFree =
    unsafe extern "C" fn(*mut c_void, *mut c_void, usize, CudaStream) -> c_int;

/// `nvjpegDevAllocatorV2_t`.
#[repr(C)]
#[expect(
    clippy::struct_field_names,
    reason = "mirrors the C struct nvjpegDevAllocatorV2_t, whose fields are named so"
)]
pub(super) struct DevAllocatorV2 {
    pub(super) dev_malloc: DevMalloc,
    pub(super) dev_free: DevFree,
    pub(super) dev_ctx: *mut c_void,
}

/// `nvjpegPinnedAllocatorV2_t` (the same callback shapes).
#[repr(C)]
#[expect(
    clippy::struct_field_names,
    reason = "mirrors the C struct nvjpegPinnedAllocatorV2_t, whose fields are named so"
)]
pub(super) struct PinnedAllocatorV2 {
    pub(super) pinned_malloc: DevMalloc,
    pub(super) pinned_free: DevFree,
    pub(super) pinned_ctx: *mut c_void,
}

/// What the allocator callbacks reach through their context pointer.
pub(super) struct Counters {
    ctx: Arc<Context>,
    pool: Arc<MemPool>,
    device: DeviceAccount,
    host: Arc<ByteCount>,
}

impl Counters {
    pub(super) fn new(
        ctx: Arc<Context>,
        pool: Arc<MemPool>,
        device: Arc<ByteCount>,
        host: Arc<ByteCount>,
    ) -> Self {
        Self {
            ctx,
            pool,
            device: DeviceAccount { count: device },
            host,
        }
    }
}

/// Where nvJPEG's device bytes are accounted: counted exactly, never charged to the frame cap
/// (the module documentation of `budget.rs` says why).
struct DeviceAccount {
    count: Arc<ByteCount>,
}

impl DeviceAccount {
    /// Account `size` bytes nvJPEG asks for; the allocation itself may still fail on the card.
    fn take(&self, size: usize) -> bool {
        self.count.add(size);
        true
    }

    /// Give back what [`DeviceAccount::take`] accounted.
    fn give(&self, size: usize) {
        self.count.sub(size);
    }
}

/// Device bytes for nvJPEG: counted in the device count, taken from the engine's pool on nvJPEG's stream,
/// usable on any stream once this returns (the allocating stream is waited for). Answers
/// non-zero on failure, which nvJPEG reports as `NVJPEG_STATUS_ALLOCATOR_FAILURE`.
pub(super) unsafe extern "C" fn dev_malloc(
    ctx: *mut c_void,
    out: *mut *mut c_void,
    size: usize,
    stream: CudaStream,
) -> c_int {
    // SAFETY: `ctx` points at the `Counters` held by the `Shared` that created the handle, which
    // outlives every object of the handle (they hold the `Shared`); access is shared, read only.
    let c = unsafe { &*ctx.cast::<Counters>() };
    if c.ctx.bind().is_err() || !c.device.take(size) {
        return 1;
    }
    let raw_stream = stream.cast::<sys::CUstream_st>();
    // SAFETY: the pool is live; nvJPEG passes its stream or the legacy default stream; the
    // allocation is handed to nvJPEG, which frees it once through `dev_free`.
    let Ok(ptr) = (unsafe { c.pool.alloc_raw(size.max(1), raw_stream) }) else {
        c.device.give(size);
        return 1;
    };
    // SAFETY: the stream is the one the allocation was ordered on; waiting makes the memory
    // usable from the lane's own stream too.
    let waited = unsafe { result::stream::synchronize(raw_stream) };
    if c.ctx.check("cuStreamSynchronize", waited).is_err() {
        // Freed in order on the same stream; nvJPEG never saw the pointer.
        // SAFETY: `ptr` came from this pool just above and is freed once.
        let _ = unsafe { c.pool.free_raw(ptr, raw_stream) };
        c.device.give(size);
        return 1;
    }
    // SAFETY: `out` is nvJPEG's valid out-parameter.
    unsafe { *out = ptr as *mut c_void };
    0
}

/// Gives back what `dev_malloc` allocated. The whole context is waited for first, so no stream
/// still reads the buffer whatever stream nvJPEG passes, as the default `cudaFree` would ensure.
pub(super) unsafe extern "C" fn dev_free(
    ctx: *mut c_void,
    ptr: *mut c_void,
    size: usize,
    stream: CudaStream,
) -> c_int {
    // SAFETY: as in `dev_malloc`.
    let c = unsafe { &*ctx.cast::<Counters>() };
    if c.ctx.synchronize().is_err() {
        return 1;
    }
    // SAFETY: `ptr` came from `dev_malloc` on this pool and is freed once; nothing uses it (the
    // context was synchronised above).
    let freed = unsafe {
        c.pool
            .free_raw(ptr as u64, stream.cast::<sys::CUstream_st>())
    };
    c.device.give(size);
    i32::from(freed.is_err())
}

/// Pinned host bytes for nvJPEG, counted in the [`ByteCount`].
pub(super) unsafe extern "C" fn pinned_malloc(
    ctx: *mut c_void,
    out: *mut *mut c_void,
    size: usize,
    _stream: CudaStream,
) -> c_int {
    // SAFETY: as in `dev_malloc`.
    let c = unsafe { &*ctx.cast::<Counters>() };
    if c.ctx.bind().is_err() {
        return 1;
    }
    // SAFETY: a plain page-locked allocation handed to nvJPEG, freed once by `pinned_free`.
    match c.ctx.check("cuMemHostAlloc", unsafe {
        result::malloc_host(size.max(1), 0)
    }) {
        Ok(p) => {
            c.host.add(size);
            // SAFETY: `out` is nvJPEG's valid out-parameter.
            unsafe { *out = p };
            0
        }
        Err(_) => 1,
    }
}

/// Gives back what `pinned_malloc` allocated, after the context finished any copy from it.
pub(super) unsafe extern "C" fn pinned_free(
    ctx: *mut c_void,
    ptr: *mut c_void,
    size: usize,
    _stream: CudaStream,
) -> c_int {
    // SAFETY: as in `dev_malloc`.
    let c = unsafe { &*ctx.cast::<Counters>() };
    if c.ctx.synchronize().is_err() {
        return 1;
    }
    // SAFETY: `ptr` came from `pinned_malloc` and is freed once, with no copy in flight.
    let freed = c
        .ctx
        .check("cuMemFreeHost", unsafe { result::free_host(ptr) });
    c.host.sub(size);
    i32::from(freed.is_err())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn grown_lane_buffers_never_refuse_a_later_frame_that_fits_the_cap() {
        // the hold's sequence: 24 lanes each grew to a 24 MP photo's buffers (about 350 MB),
        // then a 24 MP photo with no detections needs its 72 MB frame from a 4096 MiB cap
        let cap = crate::budget::DeviceCap::new(4096 * MIB);
        let count = Arc::new(ByteCount::default());
        let device = DeviceAccount {
            count: count.clone(),
        };
        for lane in 0..24 {
            assert!(
                device.take(350 * MIB),
                "lane {lane} could not grow its buffers"
            );
        }
        let frame = 6000 * 4000 * 3;
        let held = cap.charge(frame).expect("the frame fits the cap");
        drop(held);
        // a frame larger than the whole cap is still refused, as gpu_memory
        assert!(cap.charge(4097 * MIB).is_err());
        assert_eq!(cap.in_use(), 0, "nvJPEG's buffers are not in the frame cap");
        assert_eq!(
            (count.in_use(), count.peak()),
            (24 * 350 * MIB, 24 * 350 * MIB)
        );
        device.give(350 * MIB);
        assert_eq!(
            count.in_use(),
            23 * 350 * MIB,
            "a freed buffer is counted out"
        );
    }
}
