//! The real card sides of one video's analysis: [`GpuPixels`] (the decode side, a [`FrontCard`])
//! and [`GpuTrack`] (the track side, a [`TrackCard`]), over the resources of the photo engine (its
//! context, frame pool, input region, resample kernels, nvJPEG and model calls), so a video frame
//! meets the same resident models a photo does.
//!
//! One [`GpuPixels`] per video, on a stream of its own (the prep stream), on the blocking thread
//! that runs the video:
//!
//! 1. [`FrontCard::convert`]: the decoded planes become the shown RGB frame in a slot of the video's
//!    ring ([`GpuSlots`], frame-pool memory freed in order on the prep stream), on the card after
//!    the decoder's post-processing (its `ready_event`); the host waits for nothing: an event
//!    recorded after the convert goes back to the decoder, which unmaps its surface once the event
//!    is over, and stays with the slot for the readers on other streams (the still encoder's
//!    stream and the trackers' streams wait for it on the card);
//! 2. [`FrontCard::submit`]: every call of the frame takes its input slot from the region, and one
//!    letterbox launch writes every canvas of every call ([`VideoKernels::write_inputs`]); one
//!    event after the writes hands
//!    the inputs to the models (each model's stream waits for it on the card), and the calls go
//!    out together, each owning its slot ([`OwnedCall`]);
//! 3. [`FrontCard::encode_still`]: nvJPEG, on an encoder the videos share ([`Stills`]): a still is
//!    rare (one a second at most) and an encoder holds tens of MiB once it has encoded a frame, so
//!    the card keeps at most two, not one per video;
//! 4. [`TrackCard::step_with`]: the visual tracker's view of a held slot.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use gpu_frame::{
    AllocError, CallTurn, Charge, Chroma, Context, DeviceBuf, DeviceRange, Encoder, Encoders,
    Event, FramePool, InputArena, SliceError, Stream, TurnClass, WaitOnDrop,
};
use gpu_track::dcf::DcfParams;
use gpu_track::dcf::device::{DcfKernels, FrameView, GpuBackend};
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, ReadsDone};
use tokio::runtime::Handle;

use super::analyser::{DeviceCall, EmbedCall, FrontCard, TrackCard};
use super::analysers::PixelsFactory;
use super::encoders::CallCut;
use super::kernel::{InputWrite, InputWriter, VideoKernels};
use super::ring::{Fence, Lease, Release, RingError, SlotMemory, rgb_bytes};
use super::sampling::{FrameSize, Geometry};
use super::service::AnalyseError;
use super::stage::{Answer, BUSY_BOUND, Halt, OwnedCall, POLL, StageError, VideoCalls, retry_busy};
use super::stills::STILL_QUALITY;
use crate::branches::InputSpec;
use crate::branches::faces::warp::{FaceWarpKernel, FaceWarps};
use crate::fault::GpuFault;
use crate::kernels::{FrameRef, PrepKernels, Resample};
use gpu_frame::Kernels;

/// How long an input slot is waited for when the region is full.
const SLOT_WAIT: Duration = Duration::from_secs(30);
/// How long a video's call waits in a model's queue for company. A video's frames are serial, so a
/// call waiting for a preferred batch holds its own video back and gains only what other videos
/// have queued by then, which a zero-delay call takes along anyway. Zero until a measured delay
/// (0 to 1 ms, the wave's queue-time and rows-per-batch series) says otherwise.
const VIDEO_CALL_DELAY: Duration = Duration::ZERO;

/// What the engine lends the video service: the photo engine's card resources and its models.
pub struct CardParts<C: VideoCalls> {
    /// The card's context.
    pub ctx: Arc<Context>,
    /// The pool every frame is allocated from, and its cap.
    pub frames: FramePool,
    /// The arena whose slots carry model inputs.
    pub region: InputArena,
    /// What makes an nvJPEG encoder.
    pub encoders: Encoders,
    /// The model calls (the photo engine's own, so the resident models are shared).
    pub calls: Arc<C>,
}

/// A shown frame on the card: one slot of a video's ring.
#[derive(Debug)]
pub struct ShownFrame {
    buf: DeviceBuf,
    width: u32,
    height: u32,
    /// Recorded on the prep stream after the convert that wrote the slot last: what a reader on
    /// another stream waits for. `None` before the first convert.
    ready: Option<Arc<Event>>,
}

impl DeviceRange for ShownFrame {
    fn device_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

impl FrameRef for ShownFrame {
    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }
}

/// The memory of one video's ring: slots from the frame pool, on the video's prep stream, so a
/// slot's free is ordered after everything queued there (`cuMemFreeAsync` semantics, CUDA
/// Programming Guide 4.3), and the prep stream waits on the card for a slot's readers.
pub struct GpuSlots {
    frames: FramePool,
    prep: Arc<Stream>,
}

impl SlotMemory for GpuSlots {
    type Buf = ShownFrame;
    type Fence = Arc<Event>;
    type Charge = Charge;

    fn alloc(&self, size: FrameSize) -> Result<ShownFrame, RingError> {
        let buf = self
            .frames
            .alloc(rgb_bytes(size), &self.prep)
            .map_err(|e| match e {
                AllocError::Cap(cap) => RingError::Busy(cap.to_string()),
                AllocError::Cuda(e) => RingError::Device(e.to_string()),
            })?;
        Ok(ShownFrame {
            buf,
            width: size.width,
            height: size.height,
            ready: None,
        })
    }

    fn slot_bytes(&self, size: FrameSize) -> usize {
        rgb_bytes(size)
    }

    fn limit(&self) -> usize {
        self.frames.cap().limit()
    }

    fn charge(&self, bytes: usize) -> Result<Charge, RingError> {
        self.frames
            .cap()
            .charge(bytes)
            .map_err(|e| RingError::Busy(e.to_string()))
    }

    fn order_writer_after(&self, fences: &[Arc<Event>]) -> Result<(), RingError> {
        fences
            .iter()
            .filter(|e| !e.is_complete())
            .try_for_each(|e| self.prep.wait_event(e))
            .map_err(|e| RingError::Device(e.to_string()))
    }
}

/// The convert's event as the decoder's completion: its surface is free once it is over.
#[derive(Debug)]
struct ConvertDone(Arc<Event>);

impl ReadsDone for ConvertDone {
    fn is_done(&self) -> Result<bool, VideoError> {
        Ok(self.0.is_complete())
    }

    fn wait(&self) -> Result<(), VideoError> {
        self.0
            .synchronize()
            .map_err(|e| VideoError::Sink(format!("the convert's event: {e}")))
    }
}

impl Fence for Arc<Event> {
    fn is_complete(&self) -> bool {
        Event::is_complete(self)
    }

    fn wait_host(&self) -> Result<(), RingError> {
        self.synchronize()
            .map_err(|e| RingError::Device(e.to_string()))
    }
}

/// At most `limit` values, lent out one caller at a time and kept for the next: made only when
/// none is free, and a caller past the limit waits (bounded) for one to come back.
#[derive(Debug)]
pub struct Shelf<T> {
    state: Mutex<Kept<T>>,
    back: Condvar,
    limit: usize,
    wait: Duration,
}

#[derive(Debug)]
struct Kept<T> {
    free: Vec<T>,
    made: usize,
}

impl<T> Shelf<T> {
    /// A shelf of at most `limit` values (at least one) whose callers wait up to `wait` for one.
    #[must_use]
    pub fn new(limit: usize, wait: Duration) -> Self {
        Self {
            state: Mutex::new(Kept {
                free: Vec::new(),
                made: 0,
            }),
            back: Condvar::new(),
            limit: limit.max(1),
            wait,
        }
    }

    /// Runs `use_it` on a kept value, or on one `make` gives when none is free and fewer than the
    /// limit exist, and keeps the value afterwards (also when `use_it` failed: a failed encode
    /// leaves a usable encoder). The wait for a value looks at `halt` every [`POLL`]. A value whose
    /// `use_it` panicked is dropped and its place given back, so the shelf can make another.
    ///
    /// # Errors
    ///
    /// `make`'s error; `busy`'s when no value came back within the wait or the run halted;
    /// `use_it`'s result is returned as it is.
    pub fn with<R, E>(
        &self,
        make: impl FnOnce() -> Result<T, E>,
        use_it: impl FnOnce(&mut T) -> Result<R, E>,
        busy: impl FnOnce() -> E,
        halt: &Halt,
    ) -> Result<R, E> {
        let deadline = std::time::Instant::now() + self.wait;
        let mut kept = self.lock();
        let value = loop {
            if let Some(v) = kept.free.pop() {
                drop(kept);
                break v;
            }
            if kept.made < self.limit {
                kept.made += 1;
                drop(kept);
                match make() {
                    Ok(v) => break v,
                    Err(e) => {
                        self.lose();
                        return Err(e);
                    }
                }
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() || halt.check().is_err() {
                return Err(busy());
            }
            kept = self
                .back
                .wait_timeout(kept, left.min(POLL))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        };
        let mut value = value;
        // a panic in `use_it` drops `value` while unwinding, and the guard gives its place back
        let lent = Lent(self);
        let out = use_it(&mut value);
        std::mem::forget(lent);
        self.lock().free.push(value);
        self.back.notify_one();
        out
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Kept<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A value made and lost: its place is free for the next caller.
    fn lose(&self) {
        self.lock().made -= 1;
        self.back.notify_one();
    }

    /// Values made and not lost to a failed make.
    pub fn made(&self) -> usize {
        self.lock().made
    }
}

/// Gives a lent value's place back when its user panicked (the value itself is dropped by the
/// unwind); forgotten when the value comes back.
struct Lent<'a, T>(&'a Shelf<T>);

impl<T> Drop for Lent<'_, T> {
    fn drop(&mut self) {
        self.0.lose();
    }
}

/// The still encoders the videos share, each on a stream of its own.
pub type Stills = Shelf<Encoder>;

/// Still encoders the card keeps at most. A still takes milliseconds and a video asks for one at
/// most once a second of media; six slots made four encoders unbounded (26.7 MiB each at 1080p),
/// and two serve them with a short wait at worst.
const STILL_ENCODERS: usize = 2;

/// Everything the videos share.
pub struct Card<C: VideoCalls> {
    parts: CardParts<C>,
    stills: Stills,
    prep: PrepKernels,
    video: VideoKernels,
    /// The warp of a face into the recogniser's input (the photo path's kernel), for a face group's
    /// appearance crops.
    face_warp: FaceWarpKernel,
    runtime: Handle,
    visual: Option<Arc<DcfKernels>>,
    /// Videos opened so far: each gets its own round-robin key in the models' queues.
    opened: AtomicU64,
}

impl<C: VideoCalls> Card<C> {
    /// The card side over `parts`; `runtime` is the tokio runtime the model calls run on.
    /// `visual` is the correlation filter's kernels, present when the tracker's configuration
    /// selects that tracker.
    ///
    /// # Errors
    ///
    /// The kernels cannot be loaded for the card.
    pub fn new(
        parts: CardParts<C>,
        runtime: Handle,
        visual: Option<Arc<DcfKernels>>,
    ) -> Result<Self, GpuFault> {
        let loader = Kernels::new(&parts.ctx)?;
        let prep = PrepKernels::load(&loader)?;
        let video = VideoKernels::load(parts.ctx.ordinal())?;
        let face_warp = FaceWarpKernel::load(&loader)?;
        Ok(Self {
            parts,
            stills: Stills::new(STILL_ENCODERS, SLOT_WAIT),
            prep,
            video,
            face_warp,
            runtime,
            visual,
            opened: AtomicU64::new(0),
        })
    }

    /// The round-robin key of the next video. It is never the default key photos share, and no
    /// two videos of one card share one, so videos and photos each take turns in a model's queue.
    fn next_owner(&self) -> [u8; 16] {
        let n = self.opened.fetch_add(1, Ordering::Relaxed) + 1;
        u128::from(n).to_le_bytes()
    }
}

/// How the calls of one side of a video are queued: a clip's in the share and class of its caller, a video
/// of the product at bulk under a key of its own, which `next` gives.
fn queued(turn: Option<CallTurn>, next: impl FnOnce() -> [u8; 16]) -> CallTurn {
    let turn = turn.unwrap_or_else(|| CallTurn {
        owner: Some(next()),
        class: TurnClass::Bulk,
        delay: None,
    });
    CallTurn {
        delay: Some(VIDEO_CALL_DELAY),
        ..turn
    }
}

/// What writes the inputs of calls from a shown frame, and how its calls are queued.
struct Writer {
    inputs: InputWriter,
    turn: CallTurn,
}

/// One call to write and submit: its input, and how the input is written from the frame.
struct Job<'a> {
    model: &'a str,
    input: &'a InputSpec,
    fill: u8,
    outputs: &'static [&'static str],
    cut: JobCut<'a>,
}

enum JobCut<'a> {
    Resamples(&'a [Resample]),
    Warps(&'a FaceWarps),
}

/// One video's card side.
pub struct GpuPixels<C: VideoCalls> {
    writer: Writer,
    slots: Arc<GpuSlots>,
    card: Arc<Card<C>>,
    rotation_deg: i32,
}

fn fault(e: impl std::fmt::Display) -> AnalyseError {
    AnalyseError(e.to_string())
}

fn stage_fault(e: impl std::fmt::Display) -> StageError {
    StageError::Fault(e.to_string())
}

impl<C: VideoCalls> GpuPixels<C> {
    /// A video's card side, turning its frames by `rotation_deg`; a clip's calls are queued as `turn` says.
    ///
    /// # Errors
    ///
    /// The stream cannot be made.
    pub fn open(
        card: &Arc<Card<C>>,
        rotation_deg: i32,
        turn: Option<CallTurn>,
    ) -> Result<Self, AnalyseError> {
        let ctx = &card.parts.ctx;
        ctx.bind().map_err(fault)?;
        let stream = Stream::new(ctx).map_err(fault)?;
        Ok(Self {
            writer: Writer {
                inputs: InputWriter::new(Arc::clone(&stream)).map_err(fault)?,
                turn: queued(turn, || card.next_owner()),
            },
            slots: Arc::new(GpuSlots {
                frames: card.parts.frames.clone(),
                prep: stream,
            }),
            card: Arc::clone(card),
            rotation_deg,
        })
    }

    /// The wait for the decoder's post-processing, the convert and the event after it, all on the
    /// prep stream. The decoder unmaps its surface when the event is over, not when this returns:
    /// the host waits for nothing (CUDA Programming Guide 13, 4.2 "Streams": work on a stream runs
    /// in order, `cudaStreamWaitEvent` orders streams on the device).
    fn queue_convert(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        into: &mut ShownFrame,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        if frame.ready_event != 0 {
            let event = usize::try_from(frame.ready_event).map_err(fault)?;
            // SAFETY: the decoder's event, live for the length of the sink call that handed `frame`
            // over, made in the device's primary context, which is this stream's
            unsafe { self.writer.inputs.stream().wait_raw_event(event) }.map_err(fault)?;
        }
        self.card
            .video
            .convert(
                self.writer.inputs.stream(),
                frame,
                geometry,
                self.rotation_deg,
                into,
            )
            .map_err(fault)?;
        let done = Arc::new(self.writer.inputs.stream().record().map_err(fault)?);
        into.ready = Some(Arc::clone(&done));
        Ok(Some(Box::new(ConvertDone(done))))
    }
}

impl<C: VideoCalls> FrontCard for GpuPixels<C> {
    type Memory = GpuSlots;

    fn memory(&self) -> Arc<GpuSlots> {
        Arc::clone(&self.slots)
    }

    fn convert(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        into: &mut ShownFrame,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        self.card.parts.ctx.bind().map_err(fault)?;
        let queued = self.queue_convert(frame, geometry, into);
        if queued.is_err() {
            // what was queued before the failure reads the surface the decoder unmaps next
            let _ = self.writer.inputs.stream().synchronize();
        }
        queued
    }

    fn submit(
        &mut self,
        from: &Lease<GpuSlots>,
        calls: &[DeviceCall<'_>],
        halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        let card = Arc::clone(&self.card);
        card.parts.ctx.bind().map_err(stage_fault)?;
        self.submit_all(&card, from.buf(), calls, halt)
    }

    fn detector_floor(&self, model: &str) -> Option<f32> {
        self.card.parts.calls.detector_floor(model)
    }

    fn encode_still(
        &mut self,
        from: &Lease<GpuSlots>,
        halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        let frame = from.buf();
        let parts = &self.card.parts;
        parts.ctx.bind().map_err(fault)?;
        self.card.stills.with(
            || {
                let stream = Stream::new(&parts.ctx).map_err(fault)?;
                parts.encoders.create(&stream).map_err(fault)
            },
            |encoder| {
                // the encoder's stream is not the prep stream: it waits, on the card, for the
                // convert that wrote the slot (CUDA Programming Guide 13, `cudaStreamWaitEvent`)
                if let Some(ready) = &frame.ready {
                    encoder.stream().wait_event(ready).map_err(fault)?;
                }
                encoder
                    .encode(
                        frame,
                        (frame.width, frame.height),
                        u32::from(STILL_QUALITY),
                        Chroma::default(),
                    )
                    .map_err(fault)
            },
            || AnalyseError(format!("no still encoder came free within {SLOT_WAIT:?}")),
            halt,
        )
    }
}

impl<C: VideoCalls> GpuPixels<C> {
    /// Every call's input slot written from `frame` on the stream, one event recorded after the
    /// writes, and each call submitted owning its slot: the models' streams wait for the event on
    /// the card (`cuStreamWaitEvent`, CUDA Programming Guide 2.5.7) and the host waits for nothing.
    fn submit_all(
        &mut self,
        card: &Card<C>,
        frame: &ShownFrame,
        calls: &[DeviceCall<'_>],
        halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        let jobs: Vec<Job<'_>> = calls
            .iter()
            .map(|call| Job {
                model: call.model,
                input: call.input,
                fill: call.fill,
                outputs: call.outputs,
                cut: JobCut::Resamples(call.resamples),
            })
            .collect();
        submit_jobs(card, &mut self.writer, frame, &jobs, halt).map(|(answers, _)| answers)
    }
}

/// Every job's input slot written from `frame` on the writer's stream (the resamples of all the
/// jobs in one letterbox launch, each face warp in its own), one event recorded after the writes,
/// and each call submitted owning its slot. Returns the answers and that event, which is also what
/// ends the writes' reads of `frame`.
fn submit_jobs<C: VideoCalls>(
    card: &Card<C>,
    writer: &mut Writer,
    frame: &ShownFrame,
    jobs: &[Job<'_>],
    halt: &Halt,
) -> Result<(Vec<Answer>, Arc<Event>), StageError> {
    // a full region is busy, not broken: waited for in `POLL` steps that look at the halt
    let slots = jobs
        .iter()
        .map(|job| {
            retry_busy(BUSY_BOUND, halt, || {
                card.parts
                    .region
                    .slice_blocking(job.input.bytes(), POLL)
                    .map_err(|e| match e {
                        SliceError::Overload { .. } => RingError::Busy(e.to_string()),
                        SliceError::TooLarge { .. } => RingError::Device(e.to_string()),
                    })
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    // declared after the slots, so dropped before them: a failed launch leaves the earlier
    // ones writing the slots, which go back to the region only once the stream is waited for
    let mut wait = WaitOnDrop::new(Arc::clone(writer.inputs.stream()));
    let resampled: Vec<(usize, DeviceCall<'_>)> = jobs
        .iter()
        .enumerate()
        .filter_map(|(i, job)| match job.cut {
            JobCut::Resamples(resamples) => Some((
                i,
                DeviceCall {
                    model: job.model,
                    input: job.input,
                    fill: job.fill,
                    resamples,
                    outputs: job.outputs,
                },
            )),
            JobCut::Warps(_) => None,
        })
        .collect();
    let writes: Vec<_> = resampled
        .iter()
        .map(|(i, call)| InputWrite {
            call,
            input: &slots[*i],
        })
        .collect();
    card.video
        .write_inputs(
            &card.prep,
            &mut writer.inputs,
            &card.parts.frames,
            frame,
            &writes,
        )
        .map_err(stage_fault)?;
    for (job, slot) in jobs.iter().zip(&slots) {
        if let JobCut::Warps(warps) = job.cut {
            card.face_warp
                .launch(
                    &card.parts.frames,
                    writer.inputs.stream(),
                    frame,
                    slot,
                    warps,
                )
                .map_err(stage_fault)?;
        }
    }
    let ready = Arc::new(writer.inputs.stream().record().map_err(stage_fault)?);
    wait.disarm();
    let answers = jobs
        .iter()
        .zip(slots)
        .map(|(job, slot)| {
            Arc::clone(&card.parts.calls).submit(
                OwnedCall {
                    model: job.model.to_owned(),
                    input: job.input.clone(),
                    slot,
                    outputs: job.outputs,
                    turn: writer.turn,
                    ready: Arc::clone(&ready),
                },
                &card.runtime,
            )
        })
        .collect();
    Ok((answers, ready))
}

/// One video's card side on the track side: the visual tracker's backend and its view of a held
/// slot.
pub struct GpuTrack<C: VideoCalls> {
    card: Arc<Card<C>>,
    /// The stream the appearance crops are written on, made at the first embed.
    writer: Option<Writer>,
    turn: Option<CallTurn>,
}

impl<C: VideoCalls> TrackCard for GpuTrack<C> {
    type Memory = GpuSlots;
    type Backend = GpuBackend;

    fn backend(&mut self, params: DcfParams) -> Result<GpuBackend, AnalyseError> {
        let Some(kernels) = &self.card.visual else {
            return Err(AnalyseError(
                "the configuration selects the visual tracker and the card has no kernels for it"
                    .into(),
            ));
        };
        self.card.parts.ctx.bind().map_err(fault)?;
        GpuBackend::new(kernels, params).map_err(fault)
    }

    fn embed(
        &mut self,
        from: &mut Lease<GpuSlots>,
        calls: &[EmbedCall<'_>],
        halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        let card = Arc::clone(&self.card);
        card.parts.ctx.bind().map_err(stage_fault)?;
        if self.writer.is_none() {
            let stream = Stream::new(&card.parts.ctx).map_err(stage_fault)?;
            self.writer = Some(Writer {
                inputs: InputWriter::new(stream).map_err(stage_fault)?,
                turn: queued(self.turn, || card.next_owner()),
            });
        }
        let Some(writer) = self.writer.as_mut() else {
            return Err(StageError::Fault("the encoder stream was not made".into()));
        };
        // this stream reads the slot the prep stream converted into: it waits, on the card, for
        // the convert's event (CUDA Programming Guide 13, `cudaStreamWaitEvent`)
        if let Some(ready) = &from.buf().ready {
            writer
                .inputs
                .stream()
                .wait_event(ready)
                .map_err(stage_fault)?;
        }
        let jobs: Vec<Job<'_>> = calls
            .iter()
            .map(|call| Job {
                model: call.model,
                input: &call.call.input,
                fill: call.call.fill,
                outputs: call.outputs,
                cut: match &call.call.cut {
                    CallCut::Resamples(resamples) => JobCut::Resamples(resamples),
                    CallCut::Warps(warps) => JobCut::Warps(warps),
                },
            })
            .collect();
        let (answers, written) = submit_jobs(&card, writer, from.buf(), &jobs, halt)?;
        // recorded after the writes, which are the only reads of the slot: its next writer waits
        // for them on the card
        from.add_reader(Release::After(written));
        Ok(answers)
    }

    fn await_convert(
        &self,
        slot: &Lease<GpuSlots>,
        backend: &GpuBackend,
    ) -> Result<(), AnalyseError> {
        // every read of the slot runs on the backend's one stream, queued after this wait (CUDA
        // Programming Guide 13.x, "Streams": work on a stream runs in order), and the fence of the
        // step (`release_of_step`) is recorded behind them
        match &slot.buf().ready {
            Some(ready) => ready
                .order(&self.card.parts.ctx, backend.stream())
                .map_err(fault),
            None => Ok(()),
        }
    }

    fn step_with<R>(&self, slot: &Lease<GpuSlots>, step: impl FnOnce(&FrameView) -> R) -> R {
        let frame = slot.buf();
        // SAFETY: the view is `width * height * 3` bytes of the lease's pool buffer; the lease keeps
        // the slot allocated and unwritten (the ring hands it to no writer) for the whole step,
        // which is the only use of the view.
        let view = unsafe {
            FrameView::from_device(
                frame.device_addr(),
                frame.width as usize,
                frame.height as usize,
            )
        };
        step(&view)
    }

    fn release_of_step(&self, backend: &GpuBackend) -> Result<Release<Arc<Event>>, AnalyseError> {
        // Recorded after the step returned, so it covers everything the step queued on the
        // backend's stream, in order (CUDA Programming Guide 13.x, "Streams" and "Events"): the
        // slot's next writer waits for it on the card (`order_writer_after`).
        Event::record_on(&self.card.parts.ctx, backend.stream())
            .map(|event| Release::After(Arc::new(event)))
            .map_err(|e| {
                // no fence: wait for the stream, so no queued read of the slot outlives its
                // release. When that wait fails too the context is lost (the driver answers every
                // later call, a free included, with the sticky error), so nothing runs ahead of
                // a read.
                match backend.stream().synchronize() {
                    Ok(()) => fault(e),
                    Err(waited) => fault(format!(
                        "{e}; the stream could not be waited for either: {waited}"
                    )),
                }
            })
    }
}

/// Makes a [`GpuPixels`] and a [`GpuTrack`] per request.
pub struct GpuPixelsFactory<C: VideoCalls>(pub Arc<Card<C>>);

impl<C: VideoCalls> PixelsFactory for GpuPixelsFactory<C> {
    type Front = GpuPixels<C>;
    type Track = GpuTrack<C>;

    fn open(
        &self,
        rotation_deg: i32,
        turn: Option<CallTurn>,
    ) -> Result<(GpuPixels<C>, GpuTrack<C>), AnalyseError> {
        Ok((
            GpuPixels::open(&self.0, rotation_deg, turn)?,
            GpuTrack::new(&self.0, turn),
        ))
    }
}

impl<C: VideoCalls> GpuTrack<C> {
    /// The track side of a video on `card`; a clip's calls are queued as `turn` says.
    #[must_use]
    pub fn new(card: &Arc<Card<C>>, turn: Option<CallTurn>) -> Self {
        Self {
            card: Arc::clone(card),
            writer: None,
            turn,
        }
    }
}

#[cfg(test)]
mod tests;
