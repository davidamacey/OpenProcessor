//! Decode lanes: OS threads, each owning one nvJPEG lane and one CUDA stream, decoding with the
//! decoupled API (plan 17 sections 2.0 and 2.1; the Python engine's `nvjpeg_lanes.py`).
//!
//! A lane parses the file, asks each backend in turn whether it decodes it (`GPU_HYBRID`, then
//! `HYBRID`), takes the frame from the engine's [`FramePool`] on the lane's stream and runs the
//! host phase, the transfer and the device phase, with interpolated chroma upsampling and RGBI
//! output (HWC, `width x 3` bytes per row). nvJPEG ignores EXIF orientation: the caller orients.
//!
//! The encoded bytes are a reference-counted `Bytes` held by the lane until its stream was
//! synchronised: nvJPEG keeps pointers into them (`save_stream = 0`). [`Lane::decode`] does not
//! wait, so the caller can queue its own kernels on the lane's stream and wait once
//! ([`Lane::synchronize`]); [`Lanes::decode`] is decode then wait, in one job.
//!
//! After an nvJPEG failure the lane's stream is waited for (the frame goes back to a pool shared
//! with other lanes, nothing may still write it) and the wait's answer tells a lost context from
//! the photo's own failure, as the Python engine's `_check_context` does.

mod alloc;
pub mod encoder;
mod ffi;
pub mod hardware;
pub mod status;

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;

use crate::budget::ByteCount;
use crate::cuda::{CudaError, DeviceRange, Fault, Stream};
use crate::frame_pool::{AllocError, DeviceBuf, FramePool};
use crate::pool::{CancelToken, JobError, JobHandle, PoolError, WorkerPool};
pub use encoder::{Chroma, EncodeError, Encoder, Encoders};
use ffi::{LaneObjects, Shared, StreamInfo};
pub use hardware::{HardwareProbe, HardwareUnavailable, MAX_HARDWARE_BATCH};
pub use status::{Backend, NvjpegFailure, NvjpegStatus};

/// The photo size, in pixels, whose nvJPEG buffers a lane keeps. nvJPEG's device and pinned
/// buffers of a lane only grow, to the largest photo it decoded, and sit outside the frame cap
/// (F3, plan section 7); the engine sizes its lanes for photos of this size
/// (`frame_engine::lane_budget::SIZED_FOR_MEGAPIXELS`, tied to this constant by a test). A lane
/// that decoded a larger photo gives its buffers back once the decode is waited for.
pub const RETAIN_PIXELS: u64 = 26_000_000;

/// Whether a photo of this size grows a lane's buffers past what the engine budgets for.
pub fn exceeds_retention(width: u32, height: u32) -> bool {
    u64::from(width) * u64::from(height) > RETAIN_PIXELS
}

/// What one hardware batch answers: one entry per input, `None` for a photo the engine did not
/// take.
pub type HardwareBatch = Vec<Option<Decoded>>;

/// Why a lane gave no frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// nvJPEG could not be loaded or lacks a symbol (start-up only).
    Library(String),
    /// No backend decodes this stream (the API decodes it on the host).
    Unsupported,
    /// An nvJPEG call failed.
    Nvjpeg(NvjpegFailure),
    /// The frame's allocation failed.
    Alloc(AllocError),
    /// A CUDA call failed, or the stream wait after an nvJPEG failure did.
    Cuda(CudaError),
    /// The lane thread could not run the job (cancelled, panicked, shut down).
    Job(JobError),
}

impl DecodeError {
    /// Whether the photo answers `gpu_memory` (`prep_budget.is_memory_error`).
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Self::Nvjpeg(f) => f.status == NvjpegStatus::ALLOCATOR_FAILURE,
            Self::Alloc(e) => e.is_out_of_memory(),
            Self::Cuda(e) => e.fault() == Fault::OutOfMemory,
            _ => false,
        }
    }

    /// Whether the context is lost (refuse work, exit for a restart).
    pub fn is_context_lost(&self) -> bool {
        match self {
            Self::Cuda(e) | Self::Alloc(AllocError::Cuda(e)) => e.fault() == Fault::ContextLost,
            _ => false,
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Library(m) => write!(f, "nvJPEG: {m}"),
            Self::Unsupported => write!(f, "no nvJPEG backend supports this stream"),
            Self::Nvjpeg(e) => e.fmt(f),
            Self::Alloc(e) => e.fmt(f),
            Self::Cuda(e) => e.fmt(f),
            Self::Job(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for DecodeError {}

/// A decoded frame: interleaved RGB, `width x 3` bytes per row, on the device.
#[derive(Debug)]
pub struct DeviceFrame {
    buf: DeviceBuf,
    width: u32,
    height: u32,
}

impl DeviceFrame {
    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Bytes per row.
    pub fn pitch(&self) -> usize {
        self.width as usize * 3
    }

    /// The buffer (its stream is the lane's).
    pub fn buffer(&self) -> &DeviceBuf {
        &self.buf
    }

    /// The buffer, to keep after the frame's dimensions are no longer needed.
    pub fn into_buffer(self) -> DeviceBuf {
        self.buf
    }
}

impl DeviceRange for DeviceFrame {
    fn device_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

/// What a decode produced.
#[derive(Debug)]
pub struct Decoded {
    /// The RGB frame on the device, owned by this value.
    pub frame: DeviceFrame,
    /// Colour components in the file (1 for greyscale, 3 for colour); the frame is RGB either way.
    pub components: u32,
    /// The nvJPEG backend that decoded it.
    pub backend: Backend,
}

/// One decode lane, owned by its thread.
pub struct Lane {
    index: usize,
    objects: LaneObjects,
    stream: Arc<Stream>,
    frames: FramePool,
    /// Encoded inputs nvJPEG may still read, released at the next stream wait.
    held: Vec<Bytes>,
    /// A photo larger than [`RETAIN_PIXELS`] grew the buffers since the last release.
    oversized: bool,
}

impl fmt::Debug for Lane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lane")
            .field("index", &self.index)
            .field("held", &self.held.len())
            .finish_non_exhaustive()
    }
}

impl Lane {
    /// The lane's number in its pool.
    pub fn index(&self) -> usize {
        self.index
    }

    /// The lane's stream: the frame is written in order on it; queue further work here.
    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Queue the decode of `data` on the lane's stream (no wait). `data` is held until
    /// [`Lane::synchronize`].
    ///
    /// # Errors
    ///
    /// [`DecodeError::Unsupported`] when no backend decodes the stream; [`DecodeError::Nvjpeg`],
    /// [`DecodeError::Alloc`] or [`DecodeError::Cuda`] when a call or the frame's allocation fails.
    pub fn decode(&mut self, data: Bytes) -> Result<Decoded, DecodeError> {
        self.held.push(data.clone());
        let info = self
            .objects
            .parse(&data)
            .map_err(|e| self.after_failure(e))?;
        self.oversized |= exceeds_retention(info.width, info.height);
        for backend in Backend::ORDER {
            if !self
                .objects
                .supported(backend)
                .map_err(|e| self.after_failure(e))?
            {
                continue;
            }
            let frame = self.alloc_frame(info)?;
            self.objects
                .decode(
                    backend,
                    frame.device_addr(),
                    frame.byte_len(),
                    info,
                    self.stream.raw(),
                )
                .map_err(|e| self.after_failure(e))?;
            return Ok(Decoded {
                frame,
                components: info.components,
                backend,
            });
        }
        Err(DecodeError::Unsupported)
    }

    /// Whether this lane can decode on the card's hardware JPEG engine.
    pub fn hardware_ready(&self) -> bool {
        self.objects.hardware_ready()
    }

    /// Queue the hardware engine's batched decode of `inputs` on the lane's stream (no wait;
    /// the inputs are held until [`Lane::synchronize`]). The answer has one entry per input:
    /// `Some` for a photo the engine decodes (baseline, single scan, one or three components),
    /// `None` for one it does not, or all `None` when the lane has no engine. The caller decodes
    /// the `None` ones with [`Lane::decode`], which also reports a bad file: a header the engine
    /// could not read is treated as not taken, never as a verdict.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Nvjpeg`] when more than [`MAX_HARDWARE_BATCH`] inputs are given or the
    /// batch call fails, [`DecodeError::Alloc`] when a frame cannot be had.
    pub fn decode_hardware_batch(
        &mut self,
        inputs: Vec<Bytes>,
    ) -> Result<HardwareBatch, DecodeError> {
        if inputs.len() > MAX_HARDWARE_BATCH {
            return Err(DecodeError::Nvjpeg(NvjpegFailure {
                call: "decode_hardware_batch (more inputs than MAX_HARDWARE_BATCH)",
                status: NvjpegStatus(2),
            }));
        }
        let mut out: HardwareBatch = inputs.iter().map(|_| None).collect();
        if !self.objects.hardware_ready() {
            return Ok(out);
        }
        self.held.extend(inputs.iter().cloned());
        let mut taken: Vec<(usize, StreamInfo, DeviceFrame)> = Vec::new();
        for (i, data) in inputs.iter().enumerate() {
            if let Ok(Some(info)) = self.objects.hardware_supported(data) {
                let frame = self.alloc_frame(info)?;
                taken.push((i, info, frame));
            }
        }
        if taken.is_empty() {
            return Ok(out);
        }
        let datas: Vec<&[u8]> = taken.iter().map(|(i, ..)| &inputs[*i][..]).collect();
        let dsts: Vec<(u64, usize, StreamInfo)> = taken
            .iter()
            .map(|(_, info, frame)| (frame.device_addr(), frame.byte_len(), *info))
            .collect();
        self.objects
            .hardware_decode_batch(&datas, &dsts, self.stream.raw())
            .map_err(|e| self.after_failure(e))?;
        for (i, info, frame) in taken {
            out[i] = Some(Decoded {
                frame,
                components: info.components,
                backend: Backend::Hardware,
            });
        }
        Ok(out)
    }

    /// Wait for the lane's stream, then release the encoded inputs nvJPEG read. A lane whose
    /// buffers a photo over [`RETAIN_PIXELS`] grew gives them back here.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Cuda`] when the stream wait fails (the encoded inputs are then kept);
    /// [`DecodeError::Nvjpeg`] when the buffers could not be made again after their release.
    pub fn synchronize(&mut self) -> Result<(), DecodeError> {
        let waited = self.stream.synchronize();
        if waited.is_ok() {
            self.held.clear();
            if std::mem::take(&mut self.oversized) {
                self.objects
                    .release_buffers()
                    .map_err(DecodeError::Nvjpeg)?;
            }
        }
        waited.map_err(DecodeError::Cuda)
    }

    fn alloc_frame(&self, info: StreamInfo) -> Result<DeviceFrame, DecodeError> {
        let bytes = (info.width as usize)
            .checked_mul(info.height as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or(DecodeError::Unsupported)?;
        let buf = self
            .frames
            .alloc(bytes, &self.stream)
            .map_err(DecodeError::Alloc)?;
        Ok(DeviceFrame {
            buf,
            width: info.width,
            height: info.height,
        })
    }

    /// An nvJPEG failure is the photo's only while the context still works: wait for the stream
    /// and let its answer decide.
    fn after_failure(&mut self, failure: NvjpegFailure) -> DecodeError {
        match self.synchronize() {
            Err(DecodeError::Cuda(e)) if e.fault() == Fault::ContextLost => DecodeError::Cuda(e),
            _ => DecodeError::Nvjpeg(failure),
        }
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        // nvJPEG's objects and the held inputs go only after the stream finished with them.
        let _ = self.stream.synchronize();
    }
}

/// The decode lanes of one device: a [`WorkerPool`] of [`Lane`]s sharing one nvJPEG handle.
pub struct Lanes {
    pool: WorkerPool<Lane>,
    version: (i32, i32, i32),
    hardware: HardwareProbe,
    encoders: Encoders,
}

impl fmt::Debug for Lanes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lanes")
            .field("lanes", &self.pool.threads())
            .field("nvjpeg", &self.version)
            .field("hardware", &self.hardware)
            .finish_non_exhaustive()
    }
}

impl Lanes {
    /// Load nvJPEG (from `library_dir` first when given) and start `count` lanes whose frames
    /// and nvJPEG device buffers come from `frames`' pool: frames charged to its cap, nvJPEG's
    /// device bytes counted in `device` and its pinned bytes in `host`.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Library`] when nvJPEG cannot be loaded, [`DecodeError::Cuda`] or
    /// [`DecodeError::Nvjpeg`] when a lane's setup fails, [`DecodeError::Job`] when a lane thread
    /// cannot start.
    pub fn new(
        frames: &FramePool,
        host: &Arc<ByteCount>,
        device: &Arc<ByteCount>,
        count: usize,
        library_dir: Option<&Path>,
    ) -> Result<Self, DecodeError> {
        let ctx = frames.context().clone();
        ctx.bind().map_err(DecodeError::Cuda)?;
        let shared = Arc::new(
            Shared::new(library_dir, &ctx, &frames.pool, device, host)
                .map_err(DecodeError::Library)?,
        );
        let version = shared.version();
        let hardware = shared.hardware().clone();
        let encoders = Encoders::new(Arc::clone(&shared));
        let frames = frames.clone();
        let pool = WorkerPool::new("gpu-frame-lane", count, move |index| {
            ctx.bind().map_err(DecodeError::Cuda)?;
            let stream = Stream::new(&ctx).map_err(DecodeError::Cuda)?;
            let objects = LaneObjects::new(shared.clone()).map_err(DecodeError::Nvjpeg)?;
            Ok(Lane {
                index,
                objects,
                stream,
                frames: frames.clone(),
                held: Vec::new(),
                oversized: false,
            })
        })
        .map_err(|e| match e {
            PoolError::Init(e) => e,
            PoolError::Panicked(m) => {
                DecodeError::Library(format!("a lane panicked at start: {m}"))
            }
            PoolError::Spawn(e) => {
                DecodeError::Library(format!("a lane thread could not start: {e}"))
            }
        })?;
        Ok(Self {
            pool,
            version,
            hardware,
            encoders,
        })
    }

    /// Decode `data` on the next free lane and wait for its stream.
    ///
    /// # Errors
    ///
    /// [`JobError::Cancelled`] when `cancel` is already set and [`JobError::Closed`] when the lanes
    /// are shut down; decode failures arrive through the handle.
    pub fn decode(
        &self,
        data: Bytes,
        cancel: &CancelToken,
    ) -> Result<JobHandle<Result<Decoded, DecodeError>>, JobError> {
        self.run(cancel, move |lane| {
            let decoded = lane.decode(data)?;
            lane.synchronize()?;
            Ok(decoded)
        })
    }

    /// Decode `data` as one batch on the hardware engine of the next free lane and wait for its
    /// stream; see [`Lane::decode_hardware_batch`] for the answer's shape.
    ///
    /// # Errors
    ///
    /// [`JobError::Cancelled`] when `cancel` is already set and [`JobError::Closed`] when the lanes
    /// are shut down; decode failures arrive through the handle.
    pub fn decode_hardware_batch(
        &self,
        data: Vec<Bytes>,
        cancel: &CancelToken,
    ) -> Result<JobHandle<Result<HardwareBatch, DecodeError>>, JobError> {
        self.run(cancel, move |lane| {
            let decoded = lane.decode_hardware_batch(data)?;
            lane.synchronize()?;
            Ok(decoded)
        })
    }

    /// Whether the card's hardware JPEG engine is in use, and the recorded reason when it is not.
    pub fn hardware(&self) -> &HardwareProbe {
        &self.hardware
    }

    /// Run `job` on the next free lane (decode, then the caller's own work on the lane's
    /// stream, then one wait).
    ///
    /// # Errors
    ///
    /// [`JobError::Cancelled`] when `cancel` is already set and [`JobError::Closed`] when the lanes
    /// are shut down.
    pub fn run<T, F>(&self, cancel: &CancelToken, job: F) -> Result<JobHandle<T>, JobError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Lane) -> T + Send + 'static,
    {
        self.pool.submit(cancel, job)
    }

    /// The number of lanes.
    pub fn count(&self) -> usize {
        self.pool.threads()
    }

    /// What makes an encoder on another thread, from the lanes' library and handle.
    pub fn encoders(&self) -> Encoders {
        self.encoders.clone()
    }

    /// nvJPEG's version (major, minor, patch).
    pub fn library_version(&self) -> (i32, i32, i32) {
        self.version
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_and_lost_context_are_told_apart() {
        let oom = DecodeError::Nvjpeg(NvjpegFailure {
            call: "nvjpegDecodeJpegHost",
            status: NvjpegStatus(5),
        });
        assert!(oom.is_out_of_memory());
        let bad = DecodeError::Nvjpeg(NvjpegFailure {
            call: "nvjpegJpegStreamParse",
            status: NvjpegStatus(3),
        });
        assert!(!bad.is_out_of_memory() && !bad.is_context_lost());
        let cap = DecodeError::Alloc(AllocError::Cap(crate::budget::CapExceeded {
            need: 9,
            in_use: 1,
            limit: 4,
        }));
        assert!(cap.is_out_of_memory());
        let lost = DecodeError::Cuda(CudaError::Driver {
            call: "cuStreamSynchronize",
            code: crate::cuda::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
        });
        assert!(lost.is_context_lost() && !lost.is_out_of_memory());
    }

    #[test]
    fn a_photo_over_the_retained_size_is_the_one_whose_buffers_are_given_back() {
        assert!(!exceeds_retention(5_000, 5_200), "26.0 MP is kept");
        assert!(exceeds_retention(5_000, 5_201), "26.005 MP is released");
        assert!(!exceeds_retention(6_000, 4_000), "24 MP");
        assert!(exceeds_retention(12_000, 9_000), "108 MP");
        assert!(
            exceeds_retention(u32::MAX, u32::MAX),
            "the product does not wrap"
        );
        assert!(!exceeds_retention(0, 0));
    }
}
