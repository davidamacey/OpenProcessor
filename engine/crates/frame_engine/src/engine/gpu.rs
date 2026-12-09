//! The card as the photo flow uses it (`photo::device::Device` over `gpu_frame`): decode lanes,
//! the launch pool, the finish pool, the region and the model server.
//!
//! Who runs where (plan 17 section 2.1): a decode lane runs nvJPEG, the orientation, the round-1
//! fills and resamples and one wait for its stream; a launch thread, with its own stream, runs the
//! crop squares and the blur sums and one wait; a finish thread copies a crop's pixels to its
//! pinned staging (one rectangle copy) and encodes the JPEG. The network runtime only awaits.
//!
//! Every stream that touched a frame or a slice is waited for before either is let go
//! (`engine.py`'s rule made a guard): each job starts a [`WaitOnDrop`] after it took ownership of
//! its slices and its hold on the frame, so on success, on an error and on a panic alike the
//! stream is waited for before they drop. A frame's buffer is freed in order on the lane stream it
//! was allocated on.

use std::sync::Arc;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use gpu_frame::{
    AllocError, ByteCount, CallError, CancelToken, Context, DecodeError, DeviceBuf, DeviceRange,
    Encoder, Encoders, FramePool, InferCall, InputTensor, Lane, Lanes, ModelCalls, ModelServer,
    OutputTensor, Refused, SliceError, Stream, WorkerPool,
};
use gpu_runtime::CudaDevice;
use tokio::sync::Notify;

use super::slots::{Frame, Input, WaitOnDrop};
use crate::admission::Overload;
use crate::branches::InputSpec;
use crate::branches::colour_names;
use crate::branches::crops::{self, CropJpeg};
use crate::branches::derivatives::{self, InterleaveKernel, RenderTools, Rendered, RenditionJob};
use crate::branches::faces::warp::FaceWarpKernel;
use crate::branches::ocr::warp::TextWarpKernel;
use crate::branches::signals::{self, Picture, Signals};
use crate::fault::{GpuFault, job_failed, note_memory_failure};
use crate::kernels::{FrameRef, PrepKernels, Staging, WEIGHT_CACHE_BYTES, WeightCache, WeightSet};
use crate::models::{Handoff, Held, InProcess, Routed};
use crate::photo::clock::{DECODE, JobClock, SIGNALS, SYNCED};
use crate::photo::device::{
    CutSpec, DecodeJob, Decoded, Device, JobResult, LaunchJob, Launched, ModelCall, Warp, WarpKind,
    Write,
};
use crate::photo::source::Origin;
use crate::pipeline::{PipelineError, TensorCall, call_failure};
use crate::scale::Scale;

/// The two weight sets of each resample, per write.
type SetsPerWrite = Vec<Vec<[Arc<WeightSet<DeviceBuf>>; 2]>>;

/// What every pool thread reads.
struct Shared {
    frames: FramePool,
    kernels: PrepKernels,
    face_warp: FaceWarpKernel,
    text_warp: TextWarpKernel,
    interleave: InterleaveKernel,
    /// One cache per lane, locked only by that lane's thread (lanes own their state in `gpu_frame`).
    lane_weights: Vec<Mutex<WeightCache<DeviceBuf>>>,
    stage_sync: bool,
    /// `OP_FRAME_ENGINE_TRANSPORT=body`: written inputs are copied to the host.
    body: bool,
    /// Whether a launch job hands its inputs to the in-process models by event (the model server
    /// reads them in another process, so with it the job waits for its stream).
    handoff: bool,
}

/// The written inputs handed back by a job whose stream was waited for; with the body transport
/// each is copied to the host on that same stream (the thread that owns it, plan 17 section
/// 2.1), so the network runtime never touches the card.
fn with_body(
    shared: &Shared,
    stream: &Stream,
    inputs: impl IntoIterator<Item = Input>,
) -> Result<Vec<Input>, GpuFault> {
    inputs
        .into_iter()
        .map(|mut input| {
            if shared.body {
                input.body = Some(bytes::Bytes::from(stream.read_to_host(&input.slice)?));
            }
            Ok(input)
        })
        .collect()
}

struct LaunchThread {
    stream: Arc<Stream>,
    weights: WeightCache<DeviceBuf>,
    staging: Staging,
    encoder: Encoder,
    /// The colour class table on the card, uploaded by the first `signals` picture of the thread.
    colour_table: Option<DeviceBuf>,
}

/// The launch threads, each with its stream, weight cache, staging and nvJPEG encoder (made on
/// the thread, as nvJPEG requires of encoder states).
fn launch_pool(
    ctx: &Arc<Context>,
    threads: usize,
    encoders: Encoders,
) -> Result<WorkerPool<LaunchThread>, GpuFault> {
    let ctx = Arc::clone(ctx);
    WorkerPool::new("fe-launch", threads, move |_| {
        ctx.bind().map_err(|e| e.to_string())?;
        let stream = Stream::new(&ctx).map_err(|e| e.to_string())?;
        Ok::<_, String>(LaunchThread {
            encoder: encoders.create(&stream).map_err(|e| e.to_string())?,
            stream,
            weights: WeightCache::new(WEIGHT_CACHE_BYTES),
            staging: Staging::new(&ctx),
            colour_table: None,
        })
    })
    .map_err(|e| pool_failed("launch pool", e))
}

struct FinishThread {
    stream: Arc<Stream>,
    staging: Staging,
    encoder: turbojpeg::Compressor,
    max_side: u32,
}

/// How the pools are sized and what they do.
#[derive(Debug, Clone)]
pub struct GpuConfig {
    /// Decode lanes (nvJPEG decoders with their frame slabs) on the card.
    pub lanes: usize,
    /// Threads that stage inputs and launch the resample kernels, each with its own CUDA stream.
    pub launch_threads: usize,
    /// Threads that run the blur sums and the crop copy and JPEG encode, each with its own stream.
    pub finish_threads: usize,
    /// JPEG quality (1 to 100) of the encoded crops, `OP_FRAME_ENGINE_JPEG_QUALITY`.
    pub jpeg_quality: u32,
    /// `OP_FRAME_ENGINE_CROP_MAX_SIDE`: a crop's long side above it is shrunk before the encode.
    pub crop_max_side: u32,
    /// Whether each GPU stage synchronises its stream before returning, so stage timings are exact.
    pub stage_sync: bool,
    /// Whether the inputs travel in the request body (`OP_FRAME_ENGINE_TRANSPORT=body`).
    pub body: bool,
}

/// Where a model call goes: to the model server, or (while the families are gated) by model name
/// to the in-process runtime or the server ([`Routed`]). The branches call [`ModelCalls`] and
/// cannot tell.
pub(super) enum Calls {
    /// Every model on the model server.
    Server(Held<ModelServer>),
    /// The models of the enabled families in process, the rest on the model server.
    Routed(Routed<Held<InProcess<CudaDevice>>, Held<ModelServer>>),
}

impl ModelCalls for Calls {
    async fn infer<'a>(&'a self, call: InferCall<'a>) -> Result<Vec<OutputTensor>, CallError> {
        match self {
            Self::Server(server) => server.infer(call).await,
            Self::Routed(routed) => routed.infer(call).await,
        }
    }
}

impl Calls {
    /// One model call whose input a launch job may have handed off by event. The in-process models
    /// wait for the event on their own streams; the model server reads the slot in another process,
    /// so for it the host waits for the writer first, on the blocking pool.
    async fn infer_after<'a>(
        &'a self,
        call: InferCall<'a>,
        ready: Option<Arc<Handoff>>,
    ) -> Result<Vec<OutputTensor>, CallError> {
        if let Self::Routed(routed) = self
            && routed.is_native(call.model)
        {
            return routed.native().0.infer_after(call, ready).await;
        }
        if let Some(ready) = ready {
            tokio::task::spawn_blocking(move || ready.wait_host())
                .await
                .map_err(|e| CallError::Unavailable(format!("the writer's wait: {e}")))?
                .map_err(|e| CallError::Unavailable(format!("the writer's wait: {e}")))?;
        }
        self.infer(call).await
    }
}

/// The in-process runtime a [`Gpu`] routes to: the filling and the models it serves.
pub struct NativeCalls {
    /// The in-process filling.
    pub process: Arc<InProcess<CudaDevice>>,
    /// The models that go to it.
    pub names: Vec<String>,
}

/// The card's decode lanes, kernels, launch and finish pools and the model-server connection; the device side of the photo flow.
pub struct Gpu {
    ctx: Arc<Context>,
    shared: Arc<Shared>,
    lanes: Lanes,
    launch: WorkerPool<LaunchThread>,
    finish: WorkerPool<FinishThread>,
    pub(super) server: Arc<ModelServer>,
    calls: Calls,
    pub(super) wake: Notify,
    nvjpeg_device: Arc<ByteCount>,
}

fn pool_failed<E: std::fmt::Display>(what: &str, e: E) -> GpuFault {
    GpuFault::Failed(format!("{what}: {e}"))
}

impl Gpu {
    /// The lanes, the pools and the kernels of the context's card; `server` holds the region.
    ///
    /// # Errors
    ///
    /// A pool, lane or kernel set cannot be created on the card.
    pub fn start(
        ctx: &Arc<Context>,
        frames: FramePool,
        server: ModelServer,
        cfg: &GpuConfig,
        native: Option<NativeCalls>,
    ) -> Result<Self, GpuFault> {
        let host = Arc::new(ByteCount::default());
        let nvjpeg_device = Arc::new(ByteCount::default());
        let lanes = Lanes::new(&frames, &host, &nvjpeg_device, cfg.lanes, None)
            .map_err(|e| pool_failed("decode lanes", e))?;
        let loader = gpu_frame::Kernels::new(ctx)?;
        let kernels = PrepKernels::load(&loader)?;
        let face_warp = FaceWarpKernel::load(&loader)?;
        let text_warp = TextWarpKernel::load(&loader)?;
        let interleave = InterleaveKernel::load(&loader)?;
        let shared = Arc::new(Shared {
            frames,
            kernels,
            face_warp,
            text_warp,
            interleave,
            lane_weights: (0..lanes.count())
                .map(|_| Mutex::new(WeightCache::new(WEIGHT_CACHE_BYTES)))
                .collect(),
            stage_sync: cfg.stage_sync,
            body: cfg.body,
            handoff: native.is_some(),
        });
        let launch = launch_pool(ctx, cfg.launch_threads, lanes.encoders())?;
        let finish = {
            let ctx = Arc::clone(ctx);
            let quality = cfg.jpeg_quality;
            let max_side = cfg.crop_max_side;
            WorkerPool::new("fe-finish", cfg.finish_threads, move |_| {
                ctx.bind().map_err(|e| e.to_string())?;
                Ok::<_, String>(FinishThread {
                    stream: Stream::new(&ctx).map_err(|e| e.to_string())?,
                    staging: Staging::new(&ctx),
                    encoder: crops::encoder(quality)?,
                    max_side,
                })
            })
            .map_err(|e| pool_failed("finish pool", e))?
        };
        let server = Arc::new(server);
        let calls = match native {
            Some(NativeCalls { process, names }) => {
                Calls::Routed(Routed::new(Held(process), Held(Arc::clone(&server)), names))
            }
            None => Calls::Server(Held(Arc::clone(&server))),
        };
        Ok(Self {
            ctx: Arc::clone(ctx),
            shared,
            lanes,
            launch,
            finish,
            server,
            calls,
            wake: Notify::new(),
            nvjpeg_device,
        })
    }

    /// nvJPEG's device bytes in use and their peak (the lanes' buffers, outside the frame cap).
    pub fn nvjpeg_device(&self) -> (usize, usize) {
        (self.nvjpeg_device.in_use(), self.nvjpeg_device.peak())
    }

    /// The CUDA context of the card all work runs on.
    pub fn context(&self) -> &Arc<Context> {
        &self.ctx
    }

    /// Number of decode lanes, which bounds the photos decoding at once.
    pub fn lane_count(&self) -> usize {
        self.lanes.count()
    }

    /// The nvJPEG library version as `(major, minor, patch)`.
    pub fn nvjpeg_version(&self) -> (i32, i32, i32) {
        self.lanes.library_version()
    }

    /// Stop the pools (each finishes the job it holds; every wait in one is bounded), then hand
    /// back the model server, which holds the region.
    pub fn into_server(self) -> Arc<ModelServer> {
        let Self {
            server,
            lanes,
            launch,
            finish,
            shared,
            ..
        } = self;
        drop(launch);
        drop(finish);
        drop(lanes);
        drop(shared);
        server
    }
}

/// `prep_budget.is_memory_error`, then the context: a decode failure is the photo's (`decoder`)
/// only while the context still works (`engine._check_context`; the lane waits for its stream
/// after an nvJPEG failure and reports a lost context instead).
fn decode_refusal(e: DecodeError, size: (u32, u32)) -> Result<&'static str, GpuFault> {
    if e.is_context_lost() {
        return Err(GpuFault::ContextLost(e.to_string()));
    }
    if e.is_out_of_memory() {
        let detail = match &e {
            DecodeError::Alloc(AllocError::Cap(cap)) => cap.to_string(),
            other => format!("the card's memory: {other}"),
        };
        note_memory_failure("decode", size, &detail);
        return Ok("gpu_memory");
    }
    match e {
        DecodeError::Library(m) => Err(GpuFault::Failed(format!("nvJPEG: {m}"))),
        DecodeError::Job(j) => Err(GpuFault::Failed(j.to_string())),
        _ => Ok("decoder"),
    }
}

/// The fills and resamples of `writes`, each timed as its stage (waited for at its end under
/// `OP_FRAME_ENGINE_STAGE_SYNC`).
fn write_inputs<I: DeviceRange>(
    shared: &Shared,
    stream: &Arc<Stream>,
    frame: &dyn FrameRef,
    writes: &[Write<I>],
    sets: &SetsPerWrite,
    clock: &mut JobClock,
) -> Result<(), GpuFault> {
    for (w, sets) in writes.iter().zip(sets) {
        clock.time(w.stage, || -> Result<(), GpuFault> {
            if let Some(fill) = w.fill {
                stream.memset(&w.input, 0, w.input.byte_len(), fill)?;
            }
            for (r, set) in w.resamples.iter().zip(sets) {
                shared
                    .kernels
                    .resample(&shared.frames, stream, frame, &w.input, r, set)?;
            }
            if shared.stage_sync && SYNCED.contains(&w.stage) {
                stream.synchronize()?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Every weight set the writes need, fetched before the job queues anything else.
fn weight_sets<I>(
    shared: &Shared,
    cache: &mut WeightCache<DeviceBuf>,
    stream: &Arc<Stream>,
    writes: &[Write<I>],
) -> Result<SetsPerWrite, GpuFault> {
    writes
        .iter()
        .map(|w| {
            w.resamples
                .iter()
                .map(|r| shared.kernels.weights(cache, &shared.frames, stream, r))
                .collect()
        })
        .collect()
}

/// A decoded frame on the card, or the photo's status.
type LaneFrame = Result<(DeviceBuf, u32, u32), &'static str>;

/// nvJPEG, then the EXIF tag applied by `orient.cu`; a frame of another size is `decoder`.
fn nvjpeg_frame(
    shared: &Shared,
    lane: &mut Lane,
    image: bytes::Bytes,
    orientation: u32,
    size: (u32, u32),
) -> Result<LaneFrame, GpuFault> {
    let stream = Arc::clone(lane.stream());
    let d = match lane.decode(image) {
        Ok(d) => d,
        Err(e) => return decode_refusal(e, size).map(Err),
    };
    let (w, h) = (d.frame.width(), d.frame.height());
    let frame = match shared.kernels.orient(
        &shared.frames,
        &stream,
        d.frame.buffer(),
        (w, h),
        orientation,
    )? {
        Some(oriented) => oriented,
        None => (d.frame.into_buffer(), w, h),
    };
    if (frame.1, frame.2) != size {
        return Ok(Err("decoder"));
    }
    Ok(Ok(frame))
}

/// The host route (`FrameEngine._decode_host`): the upright frame decoded on this lane's CPU,
/// then copied into a frame-pool buffer on the lane's stream. The copy is from pageable memory,
/// which the driver stages before the call returns, so the host frame drops at once, and with it
/// the photo's `host_hold` on the host decode budget (on every path, a refusal included); the
/// buffer is read only after the lane's stream wait.
fn host_frame(
    shared: &Shared,
    stream: &Arc<Stream>,
    image: &[u8],
    size: (u32, u32),
    (scale, host_hold): (Scale, Option<Box<dyn Send + Sync>>),
) -> Result<LaneFrame, GpuFault> {
    if !scale.is_one() {
        tracing::debug!("reduced decode at {}/{}", scale.num, scale.denom);
    }
    let host = match crate::host::decode_checked(image, size, scale) {
        Ok(f) => f,
        Err(status) => return Ok(Err(status)),
    };
    let buf = shared.frames.alloc(host.rgb.len(), stream)?;
    stream.copy_from_host(&buf, 0, &host.rgb)?;
    let (width, height) = (host.width, host.height);
    drop(host);
    drop(host_hold);
    Ok(Ok((buf, width, height)))
}

fn decode_on_lane(
    shared: &Shared,
    lane: &mut Lane,
    job: DecodeJob<Input>,
) -> Result<Decoded<Frame, Input>, GpuFault> {
    let DecodeJob {
        image,
        origin,
        size,
        writes,
        colour,
        hold,
        host_hold,
        request,
    } = job;
    let stream = Arc::clone(lane.stream());
    // declared after what it guards, so it waits before they drop, on every path
    let _wait = WaitOnDrop::new(Arc::clone(&stream));
    let mut clock = JobClock::new(request);
    let sets = {
        let mut cache = shared.lane_weights[lane.index()]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        weight_sets(shared, &mut cache, &stream, &writes)?
    };
    let decoded = clock.time(DECODE, || -> Result<LaneFrame, GpuFault> {
        let decoded = match origin {
            Origin::Gpu { orientation } => {
                match nvjpeg_frame(shared, lane, image.clone(), orientation, size)? {
                    // nvJPEG refused a baseline JPEG that libjpeg may still read (a Samsung phone's
                    // DNG preview has a restart interval with bytes left over): the host decode
                    // has the last word, and is as strict as it always is.
                    Err("decoder") => {
                        tracing::warn!("nvJPEG refused a photo: decoding it on the host");
                        // unadmitted by the host budget and under the cap, so never reduced
                        host_frame(shared, &stream, &image, size, (Scale::ONE, None))?
                    }
                    other => other,
                }
            }
            Origin::Host { scale } => {
                host_frame(shared, &stream, &image, size, (scale, host_hold))?
            }
        };
        // the upright frame of either route, as `image_decode` converts after the orientation
        if let (Ok((buf, w, h)), Some(table)) = (&decoded, &colour) {
            let pixels = *w as usize * *h as usize;
            shared.kernels.colour(&stream, buf, pixels, &**table)?;
        }
        Ok(decoded)
    })?;
    let (buf, width, height) = match decoded {
        Ok(frame) => frame,
        Err(status) => {
            lane.synchronize()
                .map_err(|e| match decode_refusal(e, size) {
                    Err(fault) => fault,
                    Ok(_) => GpuFault::Failed("the lane's stream wait failed".into()),
                })?;
            return Ok(Decoded::Refused {
                status,
                stages: clock.stages,
            });
        }
    };
    let frame = Frame::new(buf, (width, height), hold);
    write_inputs(shared, &stream, &frame, &writes, &sets, &mut clock)?;
    lane.synchronize().map_err(|e| match e {
        DecodeError::Cuda(c) => GpuFault::from(c),
        other => GpuFault::Failed(other.to_string()),
    })?;
    Ok(Decoded::Frame {
        frame: Arc::new(frame),
        inputs: with_body(shared, &stream, writes.into_iter().map(|w| w.input))?,
        stages: clock.stages,
    })
}

/// The warps of a launch, each timed as its stage (waited for at its end under
/// `OP_FRAME_ENGINE_STAGE_SYNC`).
fn warp_inputs(
    shared: &Shared,
    stream: &Arc<Stream>,
    frame: &dyn FrameRef,
    warps: &[Warp<Input>],
    clock: &mut JobClock,
) -> Result<(), GpuFault> {
    for w in warps {
        clock.time(w.stage, || -> Result<(), GpuFault> {
            match &w.kind {
                WarpKind::Faces(f) => {
                    shared
                        .face_warp
                        .launch(&shared.frames, stream, frame, &w.input.slice, f)?;
                }
                WarpKind::Text(t) => {
                    shared
                        .text_warp
                        .launch(&shared.frames, stream, frame, &w.input.slice, t)?;
                }
            }
            if shared.stage_sync && SYNCED.contains(&w.stage) {
                stream.synchronize()?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn launch_on_thread(
    shared: &Shared,
    t: &mut LaunchThread,
    job: LaunchJob<Frame, Input>,
) -> Result<Launched<Input>, GpuFault> {
    let LaunchJob {
        frame,
        writes,
        warps,
        blur,
        blur_stage,
        signals,
        request,
    } = job;
    let mut wait = WaitOnDrop::new(Arc::clone(&t.stream));
    let mut clock = JobClock::new(request);
    let sets = weight_sets(shared, &mut t.weights, &t.stream, &writes)?;
    write_inputs(shared, &t.stream, &*frame, &writes, &sets, &mut clock)?;
    warp_inputs(shared, &t.stream, &*frame, &warps, &mut clock)?;
    let quality = match &signals {
        Some(picture) => {
            Some(clock.time(SIGNALS, || quality_on_thread(shared, t, &*frame, picture))?)
        }
        None => None,
    };
    // Nothing on the host reads this job's work (no sums, no picture, no body, no stage timing),
    // so when the models run in process the job records an event and returns: the model's stream
    // waits for it on the device, and the frame, which this stream read, is not freed before it.
    let handed = if shared.handoff
        && blur.is_empty()
        && quality.is_none()
        && !shared.body
        && !shared.stage_sync
    {
        let event = Arc::new(t.stream.record()?);
        frame.fence(Arc::clone(&event));
        wait.disarm();
        Some(event)
    } else {
        None
    };
    let sums = if blur.is_empty() {
        if handed.is_none() {
            t.stream.synchronize()?;
        }
        Vec::new()
    } else {
        // the sums are read back after a wait for the stream, which covers the squares too
        clock.time(blur_stage, || {
            shared
                .kernels
                .lap_sums(&shared.frames, &t.stream, &mut t.staging, &*frame, &blur)
        })?
    };
    let hand = |mut input: Input| {
        input.ready = handed.as_ref().map(|e| Handoff::of(Arc::clone(e)));
        input
    };
    Ok(Launched {
        inputs: with_body(shared, &t.stream, writes.into_iter().map(|w| w.input))?
            .into_iter()
            .map(&hand)
            .collect(),
        warped: with_body(shared, &t.stream, warps.into_iter().map(|w| w.input))?
            .into_iter()
            .map(&hand)
            .collect(),
        blur: sums,
        signals: quality,
        stages: clock.stages,
    })
}

/// The five sums and the colour counts of the `signals` picture, on the launch thread's stream
/// (waited for by the read-back).
fn quality_on_thread(
    shared: &Shared,
    t: &mut LaunchThread,
    frame: &dyn FrameRef,
    picture: &Picture,
) -> Result<Signals, GpuFault> {
    let LaunchThread {
        stream,
        weights,
        staging,
        encoder,
        colour_table,
    } = t;
    let table = match colour_table {
        Some(table) => table,
        None => colour_table.insert(shared.frames.upload(colour_names::class_table(), stream)?),
    };
    let mut tools = RenderTools {
        kernels: &shared.kernels,
        interleave: &shared.interleave,
        frames: &shared.frames,
        weights,
        encoder,
    };
    signals::device_sums(&mut tools, staging, table, frame, picture)
}

fn render_on_thread(
    shared: &Shared,
    t: &mut LaunchThread,
    job: RenditionJob<Frame>,
) -> Result<Rendered, GpuFault> {
    let RenditionJob {
        frame,
        renditions,
        placeholder,
        request,
    } = job;
    let _wait = WaitOnDrop::new(Arc::clone(&t.stream));
    let mut clock = JobClock::new(request);
    let tools = RenderTools {
        kernels: &shared.kernels,
        interleave: &shared.interleave,
        frames: &shared.frames,
        weights: &mut t.weights,
        encoder: &mut t.encoder,
    };
    let (jpegs, placeholder) = derivatives::render(
        tools,
        &*frame,
        &renditions,
        placeholder.as_ref(),
        &mut clock,
    )?;
    Ok(Rendered {
        jpegs,
        placeholder,
        stages: clock.stages,
    })
}

/// How a crop's pixels are encoded: the engine-wide cap, or a cut's own bounds.
enum Encode {
    Capped,
    Bounded { min_side: u32, max_side: u32 },
}

fn crop_on_thread(
    t: &mut FinishThread,
    frame: Arc<Frame>,
    rect: [i64; 4],
    how: Encode,
) -> Result<CropJpeg, GpuFault> {
    let [x1, y1, x2, y2] = rect.map(|v| usize::try_from(v).unwrap_or(0));
    let (width, height) = (x2.saturating_sub(x1), y2.saturating_sub(y1));
    if width == 0 || height == 0 {
        return Err(GpuFault::Failed(format!(
            "an empty crop rectangle {rect:?}"
        )));
    }
    let pitch = frame.width() as usize * 3;
    let FinishThread {
        stream,
        staging,
        encoder,
        max_side,
    } = t;
    let started = Instant::now();
    let pinned = staging.at_least(width * height * 3)?;
    let pixels = stream
        .copy_rect_to_pinned(
            &*frame,
            y1 * pitch + x1 * 3,
            pitch,
            width * 3,
            height,
            pinned,
        )?
        .wait()?;
    let copied = started.elapsed().as_secs_f64();
    // the copy was waited for: the frame may go
    drop(frame);
    let started = Instant::now();
    let jpeg = match how {
        Encode::Capped => crops::encode_capped(encoder, pixels, (width, height), *max_side),
        Encode::Bounded { min_side, max_side } => {
            crops::encode_cut(encoder, pixels, (width, height), min_side, max_side)
        }
    }
    .map_err(GpuFault::Failed)?;
    Ok(CropJpeg {
        data: bytes::Bytes::from(jpeg),
        copy_seconds: copied,
        encode_seconds: started.elapsed().as_secs_f64(),
    })
}

/// What a failure on the card means to a tensor call.
fn tensor_fault(fault: GpuFault) -> PipelineError {
    match fault {
        GpuFault::OutOfMemory(why) => PipelineError::Overload(Overload {
            cause: "budget".into(),
            detail: why,
        }),
        GpuFault::ContextLost(why) => PipelineError::ContextLost(why),
        GpuFault::Failed(why) => PipelineError::Engine(why),
    }
}

impl Gpu {
    /// One call of a tensor model (a text tower): each input is written into a slice of the
    /// region by a finish thread (the network runtime never touches the card), then the model
    /// server is called as for a photo's model input, so the same call serves whatever fills
    /// [`ModelCalls`] (the in-process runtime reads the slice in place).
    ///
    /// # Errors
    ///
    /// The region has no room within the call's deadline (overload), the copy fails on the card,
    /// or the model call fails.
    pub async fn infer_host(&self, call: TensorCall) -> Result<Vec<OutputTensor>, PipelineError> {
        let TensorCall {
            model,
            inputs,
            outputs,
            deadline,
        } = call;
        let region = self.server.region();
        let mut slices = Vec::with_capacity(inputs.len());
        for input in &inputs {
            let wait = deadline.saturating_duration_since(tokio::time::Instant::now());
            let slice = region
                .slice(input.data.len(), wait)
                .await
                .map_err(|e| match e {
                    SliceError::Overload { .. } => PipelineError::Overload(Overload {
                        cause: "slab".into(),
                        detail: format!("{model}: {e}"),
                    }),
                    SliceError::TooLarge { .. } => PipelineError::Engine(format!("{model}: {e}")),
                })?;
            slices.push(slice);
        }
        let host: Vec<bytes::Bytes> = inputs.iter().map(|i| i.data.clone()).collect();
        let handle = self
            .finish
            .submit(&CancelToken::new(), move |t: &mut FinishThread| {
                for (slice, bytes) in slices.iter().zip(&host) {
                    t.stream.copy_from_host(slice, 0, bytes)?;
                }
                t.stream.synchronize()?;
                Ok::<_, GpuFault>(slices)
            })
            .map_err(|e| job_failed(&model, &e))?;
        let slices = handle
            .wait()
            .await
            .map_err(|e| job_failed(&model, &e))?
            .map_err(tensor_fault)?;
        let tensors: Vec<InputTensor<'_>> = inputs
            .iter()
            .zip(&slices)
            .map(|(input, slice)| InputTensor {
                name: &input.name,
                datatype: &input.datatype,
                shape: &input.shape,
                slice,
                body: Some(&input.data),
            })
            .collect();
        let wanted: Vec<&str> = outputs.iter().map(String::as_str).collect();
        // the slices stay alive until the call is over (they are dropped after this await)
        self.calls
            .infer(InferCall {
                model: &model,
                inputs: &tensors,
                outputs: &wanted,
                deadline,
            })
            .await
            .map_err(|e| {
                self.call_failed(&e);
                call_failure(&model, e)
            })
    }
}

impl Device for Gpu {
    type Frame = Frame;
    type Input = Input;

    fn lost(&self) -> bool {
        self.ctx.is_lost()
    }

    async fn slice(&self, bytes: usize, wait: Duration) -> Result<Input, SliceError> {
        let slice = self.server.region().slice(bytes, wait).await?;
        Ok(Input::new(slice))
    }

    fn slice_now(&self, bytes: usize) -> Result<Input, Refused> {
        let slice = self.server.region().slice_now(bytes)?;
        Ok(Input::new(slice))
    }

    fn decode(
        &self,
        job: DecodeJob<Input>,
        cancel: &CancelToken,
    ) -> JobResult<Decoded<Frame, Input>> {
        let shared = Arc::clone(&self.shared);
        self.lanes
            .run(cancel, move |lane| decode_on_lane(&shared, lane, job))
    }

    fn launch(
        &self,
        job: LaunchJob<Frame, Input>,
        cancel: &CancelToken,
    ) -> JobResult<Launched<Input>> {
        let shared = Arc::clone(&self.shared);
        self.launch.submit(cancel, move |t: &mut LaunchThread| {
            launch_on_thread(&shared, t, job)
        })
    }

    fn crop_jpeg(
        &self,
        frame: Arc<Frame>,
        rect: [i64; 4],
        cancel: &CancelToken,
    ) -> JobResult<CropJpeg> {
        self.finish.submit(cancel, move |t: &mut FinishThread| {
            crop_on_thread(t, frame, rect, Encode::Capped)
        })
    }

    fn cut_jpeg(
        &self,
        frame: Arc<Frame>,
        cut: CutSpec,
        cancel: &CancelToken,
    ) -> JobResult<CropJpeg> {
        self.finish.submit(cancel, move |t: &mut FinishThread| {
            let how = Encode::Bounded {
                min_side: cut.min_side,
                max_side: cut.max_side,
            };
            crop_on_thread(t, frame, cut.rect, how)
        })
    }

    fn host<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> T + Send + 'static,
        cancel: &CancelToken,
    ) -> JobResult<T> {
        self.finish
            .submit(cancel, move |_: &mut FinishThread| Ok(f()))
    }

    fn colour_table(&self, host: &[u8]) -> Result<crate::colour::Table, GpuFault> {
        self.ctx.bind()?;
        let stream = Stream::new(&self.ctx)?;
        let table = self.shared.frames.upload(host, &stream)?;
        Ok(Arc::new(table))
    }

    fn renditions(&self, job: RenditionJob<Frame>, cancel: &CancelToken) -> JobResult<Rendered> {
        let shared = Arc::clone(&self.shared);
        self.launch.submit(cancel, move |t: &mut LaunchThread| {
            render_on_thread(&shared, t, job)
        })
    }

    async fn infer(
        self: Arc<Self>,
        call: ModelCall<Input>,
    ) -> (Result<Vec<OutputTensor>, CallError>, Input) {
        let ModelCall {
            model,
            input,
            slice,
            outputs,
            deadline,
        } = call;
        let answer = {
            let inputs = [InputTensor {
                name: input.name,
                datatype: InputSpec::DATATYPE,
                shape: &input.shape,
                slice: &slice.slice,
                body: slice.body.as_ref(),
            }];
            self.calls
                .infer_after(
                    InferCall {
                        model: &model,
                        inputs: &inputs,
                        outputs: &outputs,
                        deadline,
                    },
                    slice.ready.clone(),
                )
                .await
        };
        (answer, slice)
    }

    fn call_failed(&self, error: &CallError) {
        if error.suspects_server() {
            self.wake.notify_one();
        }
    }
}

impl Gpu {
    /// What the video service builds its card side from: the context, the frame pool, the input
    /// region, nvJPEG encoders and whether inputs travel in the request body. The service shares
    /// them with the photos, so a video frame meets the same models and the same cap a photo does.
    pub fn video_parts(&self) -> crate::video::card::CardParts {
        crate::video::card::CardParts {
            ctx: Arc::clone(&self.ctx),
            frames: self.shared.frames.clone(),
            region: self.server.region().clone(),
            encoders: self.lanes.encoders(),
            body: self.shared.body,
        }
    }
}

impl ModelCalls for Gpu {
    async fn infer<'a>(&'a self, call: InferCall<'a>) -> Result<Vec<OutputTensor>, CallError> {
        self.calls.infer(call).await
    }
}
