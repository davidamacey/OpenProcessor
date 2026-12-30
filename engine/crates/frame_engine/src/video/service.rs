//! The `op.video_engine.v1` service: request checks, admission, the per-video run, and the mapping of
//! what goes wrong to the contract's refusals and gRPC statuses. The behaviour is that of the C++
//! engine's `server/service.cpp`, `request_check.cpp`, `core/refusal.cpp` and `status.cpp`.
//!
//! A video runs on a blocking thread: demux, decode, analyse, group into windows, send. The
//! events cross a bounded channel to the response stream, which is the backpressure a client that
//! reads slowly puts on the run (the C++ engine's undelivered-window bound); a client that neither
//! reads nor closes is let go after `idle`. Decoding, analysis and demuxing are traits ([`Sources`],
//! [`Decoders`], [`Analysers`]), so the rules are tested with stubs and no card.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use gpu_frame::CallTurn;
use gpu_video::demux::{PacketSource, StreamInfo};
use gpu_video::facts::ClipFacts;
use gpu_video::session::Decoder;
use gpu_video::{Refusal as VideoRefusal, VideoError};
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};

use super::analyser::ActiveVideos;
use super::clip::{ClipFile, ClipFrames, ClipRun, ClipSource};
use super::metrics::{RunSink, RunTotals, StageClock, StageName, outcome_label};
use super::proto::video_engine_server::{VideoEngine, VideoEngineServer};
use super::proto::{
    AnalyseEvent, AnalyseRequest, CancelReply, CancelRequest, EngineStatus, LoadModelReply,
    LoadModelRequest, ModelStatus, Priority, Refusal, RefusalCode, StatusRequest, analyse_event,
};
use super::sampling::{Event, FrameSize, ObjectObs, WindowBuilder};
use super::slots::{Admission, AdmissionRequest, Admit, CancelWhere, SlotGuard};
use super::stage::{
    Bounds, DecodeStage, EndOfStream, Halt, Next, POLL, StageError, StageGuard, StagePair,
    StopCause, TrackStage, cause_of,
};
use super::vectors::TrackVectors;
use crate::front::Keepalive;
use crate::front::door::Door;
use crate::front::serve::{CLOSE, close, incoming};

/// What an analyser made of one frame.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Observation {
    /// The detectors ran on this frame (not a frame the tracker only carried over).
    pub inferred: bool,
    /// Its boxes, in pixels of the displayed frame.
    pub objects: Vec<ObjectObs>,
    /// Target ids the tracker ended at this frame.
    pub terminated: Vec<u64>,
}

/// A fault of the analysis (the card, the models), as opposed to a video that cannot be analysed.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct AnalyseError(pub String);

/// Opens a file as packets.
pub trait Sources: Send + Sync {
    /// # Errors
    ///
    /// The refusal-carrying errors of [`gpu_video::demux::Mp4Demuxer::open`].
    fn open(&self, path: &Path) -> Result<Box<dyn PacketSource>, VideoError>;

    /// As [`Sources::open`], for a clip that another app sent.
    ///
    /// # Errors
    ///
    /// As [`gpu_video::demux::open_clip`].
    fn open_clip(&self, path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
        self.open(path)
    }
}

/// Makes a decoder for a stream.
pub trait Decoders: Send + Sync {
    /// # Errors
    ///
    /// [`VideoError::Unsupported`] for a stream the card does not decode; faults of the card.
    fn create(&self, info: &StreamInfo) -> Result<Box<dyn Decoder>, VideoError>;
}

/// What a run hands the analysis when it starts.
pub struct RunContext {
    /// The run's stop, shared by its two stages.
    pub halt: Halt,
    /// How long the stages wait.
    pub bounds: Bounds,
    /// The container's frame size.
    pub container: FrameSize,
    /// The videos running on the card now.
    pub active_videos: ActiveVideos,
    /// How the model calls are queued; `None` for a video of the product, which has a share of its own.
    pub turn: Option<CallTurn>,
}

/// The version of the task statement this service runs: a request carries it as `tasks_version`
/// and `Status` reports it.
pub const TASKS_VERSION: u32 = 2;

/// Why the engine cannot run the tasks a request states, or load the model a call names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskRefusal {
    /// The request is wrong whatever the engine holds (`INVALID_ARGUMENT`).
    Invalid(String),
    /// The engine does not hold what the request needs now (`FAILED_PRECONDITION`).
    Precondition(String),
    /// The engine failed (`INTERNAL`).
    Internal(String),
}

impl std::fmt::Display for TaskRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Invalid(why) | Self::Precondition(why) | Self::Internal(why)) = self;
        f.write_str(why)
    }
}

impl From<TaskRefusal> for Status {
    fn from(refusal: TaskRefusal) -> Self {
        match refusal {
            TaskRefusal::Invalid(why) => Self::invalid_argument(why),
            TaskRefusal::Precondition(why) => Self::failed_precondition(why),
            TaskRefusal::Internal(why) => Self::internal(why),
        }
    }
}

/// Makes the two stages of a request's analysis.
#[tonic::async_trait]
pub trait Analysers: Send + Sync {
    /// Whether the engine can run the tasks `request` states: the detector it names is a loaded
    /// detect model. Called by the handler before the video takes a slot, so a refusal touches
    /// nothing else; reads memory and, the first time a name is seen, its manifest.
    ///
    /// # Errors
    ///
    /// [`TaskRefusal::Invalid`] for a model that is not a detector,
    /// [`TaskRefusal::Precondition`] for one that is not loaded or past the bound of detectors.
    fn check_tasks(&self, request: &AnalyseRequest) -> Result<(), TaskRefusal>;
    /// # Errors
    ///
    /// [`StageError::Fault`] when the models or the card cannot serve the request,
    /// [`StageError::Busy`] when the card stays full for the admission's bound.
    fn create(&self, request: &AnalyseRequest, run: RunContext) -> Result<StagePair, StageError>;
    /// As [`Analysers::create`], for a clip whose `frames` were picked before the run.
    ///
    /// # Errors
    ///
    /// As [`Analysers::create`]; [`StageError::Fault`] for analysers that take no clip.
    fn create_clip(
        &self,
        _request: &AnalyseRequest,
        _run: RunContext,
        _frames: Arc<ClipFrames>,
    ) -> Result<StagePair, StageError> {
        Err(StageError::Fault("these analysers take no clip".into()))
    }
    /// The class names of the object detector `request` runs, in index order (none without one).
    fn labels(&self, request: &AnalyseRequest) -> Vec<String>;
    /// The tracker's `maxShadowTrackingAge` for the detectors `request` runs, which the track
    /// expiry must exceed.
    fn max_shadow_tracking_age(&self, request: &AnalyseRequest) -> u32;
    /// Which classes of `request`'s detector have a track appearance vector, and from where
    /// (plan 14 section 4.8).
    ///
    /// # Errors
    ///
    /// The text of the refusal when the tracker profile cannot be resolved against the labels.
    fn track_vectors(&self, request: &AnalyseRequest) -> Result<TrackVectors, String>;
    /// Loads the detect model `name` for later requests; false when it was already loaded.
    ///
    /// # Errors
    ///
    /// [`TaskRefusal`]: not a detector, past the bound of detectors, or the load failed.
    async fn load_model(&self, name: &str) -> Result<bool, TaskRefusal>;
}

/// The three seams of a service.
#[derive(Clone)]
pub struct Deps {
    /// Files to packets.
    pub sources: Arc<dyn Sources>,
    /// Packets to frames.
    pub decoders: Arc<dyn Decoders>,
    /// Frames to boxes and stills.
    pub analysers: Arc<dyn Analysers>,
}

/// What `Status` reports besides the slot counts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Facts {
    /// False while a model is missing or the card is not usable; a video is then refused with `UNAVAILABLE`.
    pub ready: bool,
    /// Why not, when not ready.
    pub not_ready_reason: String,
    /// The models in use, with their precision and whether the engine file exists.
    pub models: Vec<ModelStatus>,
    /// The card's name.
    pub gpu_name: String,
    /// The card's UUID.
    pub gpu_uuid: String,
    /// The class-name registry agrees with the detector.
    pub registry_ok: bool,
}

/// Settings of a service.
#[derive(Clone)]
pub struct ServiceConfig {
    /// The slots its videos run on.
    pub admission: Admission,
    /// The read-only mounts a video's path must lie under (`VE_MEDIA_ROOTS`).
    pub media_roots: Vec<String>,
    /// How long a run waits to hand an event to a client that does not read (`VE_IDLE_SECONDS`).
    pub idle: Duration,
    /// Events a run may have in flight to its client: the backpressure bound.
    pub queue: usize,
    /// Where each run's stage totals go when it ends (`super::metrics::log_sink` in the engine).
    pub on_run_end: RunSink,
}

/// The service.
#[derive(Clone)]
pub struct VideoService {
    shared: Arc<Shared>,
}

struct Shared {
    deps: Deps,
    config: ServiceConfig,
    facts: Arc<dyn Fn() -> Facts + Send + Sync>,
    draining: AtomicBool,
    force_stop: AtomicBool,
}

const MAX_REF_BYTES: usize = 256;
const MAX_PATH_BYTES: usize = 4096;

/// A `.` or `..` segment, or an empty one before the last (`//`).
fn has_dot_segment(path: &str) -> bool {
    let segments: Vec<&str> = path.get(1..).unwrap_or("").split('/').collect();
    let last = segments.len() - 1;
    segments
        .iter()
        .enumerate()
        .any(|(i, s)| *s == "." || *s == ".." || (s.is_empty() && i != last))
}

fn under(path: &str, root: &str) -> bool {
    let folder = if root.len() > 1 {
        root.trim_end_matches('/')
    } else {
        root
    };
    path.len() > folder.len() && path.starts_with(folder) && path.as_bytes()[folder.len()] == b'/'
}

fn non_negative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// The first thing wrong with a request, as a sentence; `None` when it is fine.
#[must_use]
pub fn check_request(request: &AnalyseRequest, media_roots: &[String]) -> Option<String> {
    if request.video_ref.is_empty() || request.video_ref.len() > MAX_REF_BYTES {
        return Some("video_ref must be 1 to 256 bytes".into());
    }
    let path = request.path.as_str();
    if path.is_empty()
        || path.len() > MAX_PATH_BYTES
        || !path.starts_with('/')
        || path.contains('\0')
        || has_dot_segment(path)
    {
        return Some("path must be an absolute, normalised container path".into());
    }
    if !media_roots.iter().any(|root| under(path, root)) {
        return Some("path is not under a media mount of the engine".into());
    }
    if !non_negative(request.start_s)
        || !non_negative(request.duration_s)
        || !non_negative(request.frame_rate)
    {
        return Some("start_s, duration_s and frame_rate must be finite and not negative".into());
    }
    if !request.sample_every_s.is_finite() || request.sample_every_s <= 0.0 {
        return Some("sample_every_s must be finite and above 0".into());
    }
    if !matches!(request.rotation_deg, 0 | 90 | 180 | 270) {
        return Some("rotation_deg must be 0, 90, 180 or 270".into());
    }
    task_statement(request)
}

/// What is wrong with the way a request states its tasks; the engine runs no default set.
fn task_statement(request: &AnalyseRequest) -> Option<String> {
    if request.tasks_version != TASKS_VERSION {
        return Some(format!(
            "the request does not state its tasks: tasks_version must be {TASKS_VERSION}"
        ));
    }
    match (request.run_objects, request.object_model.is_empty()) {
        (true, true) => Some("object_model_missing: run_objects needs an object_model".into()),
        (false, false) => {
            Some("object_model_without_objects: an object_model needs run_objects to be set".into())
        }
        (false, true) if !request.crop_encoder.is_empty() => Some(
            "crop_encoder_without_objects: a crop_encoder makes the vectors of object tracks and needs run_objects"
                .into(),
        ),
        _ => None,
    }
}

/// Registration read a video track from this file when the request carries a duration and a frame rate.
fn request_has_video(request: &AnalyseRequest) -> bool {
    request.duration_s > 0.0 && request.frame_rate > 0.0
}

fn refusal(code: RefusalCode, detail: impl Into<String>) -> Refusal {
    Refusal {
        code: code.into(),
        detail: detail.into(),
    }
}

/// The contract's refusal for a video the demuxer or decoder could not take; `None` for a fault of
/// the engine or the card (those end the call with a status instead).
#[must_use]
pub fn refusal_of(error: &VideoError, request_has_video: bool) -> Option<Refusal> {
    let code = match error.refusal()? {
        VideoRefusal::Codec => RefusalCode::VideoCodec,
        VideoRefusal::NoStream if request_has_video => RefusalCode::VideoCodec,
        VideoRefusal::Unreadable | VideoRefusal::NoStream => RefusalCode::VideoUnreadable,
        VideoRefusal::Corrupt => RefusalCode::VideoCorrupt,
    };
    Some(refusal(code, error.to_string()))
}

/// The cause of a video the demuxer or decoder could not take: its refusal, or a fault.
fn from_video(error: &VideoError, has_video: bool) -> StopCause {
    refusal_of(error, has_video)
        .map_or_else(|| StopCause::Fault(error.to_string()), StopCause::Refused)
}

/// How the status of a run begins that the card had no room for.
pub const CARD_BUSY: &str = "the card is busy";

/// One event of a run, or the status that ends it.
pub type Item = Result<AnalyseEvent, Status>;

/// Hands events to the response stream from the run's track thread.
struct Outbox {
    tx: mpsc::Sender<Item>,
    handle: Handle,
    idle: Duration,
}

impl Outbox {
    /// Hands `item` to the client, waiting at most `idle` for room; the wait looks at `halt` every
    /// [`POLL`], so a cancel is seen while a client reads slowly (`mpsc::Sender::reserve`: the
    /// permit then sends without waiting).
    fn send(&self, item: Item, halt: &Halt) -> Result<(), StopCause> {
        let deadline = std::time::Instant::now() + self.idle;
        loop {
            if let Some(cause) = halt.cause() {
                return Err(cause);
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(StopCause::Idle);
            }
            let reserved = self
                .handle
                .block_on(async { tokio::time::timeout(left.min(POLL), self.tx.reserve()).await });
            match reserved {
                Ok(Ok(permit)) => {
                    permit.send(item);
                    return Ok(());
                }
                Ok(Err(_closed)) => return Err(StopCause::ClientGone),
                Err(_elapsed) => {}
            }
        }
    }

    /// The run's last word, after both stages stopped: bounded by `idle` alone.
    fn last(&self, item: Item) {
        let _ = self
            .handle
            .block_on(async { tokio::time::timeout(self.idle, self.tx.send(item)).await });
    }

    fn event(&self, event: analyse_event::Event, halt: &Halt) -> Result<(), StopCause> {
        self.send(Ok(AnalyseEvent { event: Some(event) }), halt)
    }
}

/// The external causes of a run: the cancel, the drain's force stop, a client that went away.
fn external(shared: &Arc<Shared>, guard: &Arc<SlotGuard>, outbox: &Outbox) -> Halt {
    let (shared, guard, tx) = (Arc::clone(shared), Arc::clone(guard), outbox.tx.clone());
    Halt::new(Box::new(move || {
        if guard.cancelled() {
            Some(StopCause::Cancelled)
        } else if shared.force_stop.load(Ordering::Acquire) {
            Some(StopCause::Stopped)
        } else if tx.is_closed() {
            Some(StopCause::ClientGone)
        } else {
            None
        }
    }))
}

/// The track side's loop: each frame's events to the client, then the last window (or the refusal
/// of a video that gave no frame).
fn track_loop(
    track: &mut dyn TrackStage,
    mut builder: WindowBuilder,
    outbox: &Outbox,
    shared: &Shared,
    has_video: bool,
    halt: &Halt,
) -> Result<(), StopCause> {
    let stage = |e: StageError| {
        cause_of(&e)
            .or_else(|| halt.cause())
            .unwrap_or_else(|| StopCause::Fault(e.to_string()))
    };
    loop {
        match track.next().map_err(stage)? {
            Next::Frame { obs, still, jpeg } => {
                let started = Instant::now();
                let events = builder.add_frame(&obs, still, jpeg);
                track.clock().add(StageName::Windows, started.elapsed());
                for event in events {
                    let started = Instant::now();
                    let sent = send(event, outbox, shared, halt);
                    track.clock().add(StageName::Send, started.elapsed());
                    sent?;
                }
            }
            Next::End(end) => return finish(&mut builder, end, outbox, shared, has_video, halt),
        }
    }
}

fn send(event: Event, outbox: &Outbox, shared: &Shared, halt: &Halt) -> Result<(), StopCause> {
    match event {
        Event::Still(s) => outbox.event(analyse_event::Event::Still(s), halt),
        Event::WindowEnd(w) => {
            let (done, end_s) = (w.done, w.end_s);
            outbox.event(analyse_event::Event::WindowEnd(w), halt)?;
            if !done && shared.draining.load(Ordering::Acquire) {
                return Err(StopCause::Draining { resume_s: end_s });
            }
            Ok(())
        }
    }
}

/// The end of a run that decoded to its end: the last window, or the refusal of a video that
/// never gave a frame.
fn finish(
    builder: &mut WindowBuilder,
    end: EndOfStream,
    outbox: &Outbox,
    shared: &Shared,
    has_video: bool,
    halt: &Halt,
) -> Result<(), StopCause> {
    if builder.frames_seen() == 0 {
        if let Some(e) = end.last_error {
            return Err(from_video(&e, has_video));
        }
        let why = refusal(
            if has_video {
                RefusalCode::VideoCodec
            } else {
                RefusalCode::VideoUnreadable
            },
            "the file gave no video frame",
        );
        return Err(StopCause::Refused(why));
    }
    match builder.finish() {
        Some(mut last) => {
            // errors after the last frame have no frame to ride on
            if let Event::WindowEnd(w) = &mut last
                && let Some(counters) = w.counters.as_mut()
            {
                counters.decode_errors += u64::from(end.trailing_errors);
            }
            send(last, outbox, shared, halt)
        }
        None => Ok(()),
    }
}

/// The decode side's loop (the C++ engine's): every packet to the decoder, whose display callbacks
/// ticket the shown frames, then the flush and the end. A damaged stream is analysed as far as it
/// decodes: a failed picture or a sample that cannot be read is counted, and only a video that
/// never gave a frame is refused (by the track side, at the end). A cause in `halt` wins over the
/// error the decoder returned.
fn decode_loop(
    decode: &mut dyn DecodeStage,
    source: &mut dyn PacketSource,
    decoder: &mut dyn Decoder,
    has_video: bool,
    halt: &Halt,
) -> Result<(), StopCause> {
    let ended = |error: &VideoError| halt.cause().unwrap_or_else(|| from_video(error, has_video));
    loop {
        if let Some(cause) = halt.cause() {
            return Err(cause);
        }
        let started = Instant::now();
        let next = source.next_packet();
        decode.clock().add(StageName::Demux, started.elapsed());
        let packet = match next {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            // a malformed sample (the demuxer has moved past it): lost, and the next one is read
            Err(e @ VideoError::Bitstream(_)) => {
                decode.lose(e);
                continue;
            }
            // a sample the file does not hold is the end of the file, as when a recording was cut
            // off; an I/O error or a damaged container is not (the video is not finished)
            Err(e @ VideoError::SampleTable(_)) if decode.frames_shown() > 0 => {
                decode.lose(e);
                break;
            }
            Err(e) => return Err(from_video(&e, has_video)),
        };
        let started = Instant::now();
        let decoded = decoder.decode(&packet, decode);
        decode.clock().add(StageName::Decode, started.elapsed());
        match decoded {
            Ok(()) => {}
            Err(e @ VideoError::Bitstream(_)) if halt.cause().is_none() => decode.lose(e),
            Err(e) => return Err(ended(&e)),
        }
    }
    if let Err(e) = decoder.flush(decode) {
        if halt.cause().is_some() || !matches!(e, VideoError::Bitstream(_)) {
            return Err(ended(&e));
        }
        decode.lose(e);
    }
    decode.end().map_err(|e| {
        cause_of(&e)
            .or_else(|| halt.cause())
            .unwrap_or_else(|| StopCause::Fault(e.to_string()))
    })
}

/// Runs one video to its end on two threads, the decode side (this one) and the track side
/// (a scoped thread joined before this returns); `Ok` when its last window or its refusal was sent.
fn analyse(
    shared: &Arc<Shared>,
    request: &AnalyseRequest,
    clip: Option<&ClipRun>,
    guard: &Arc<SlotGuard>,
    outbox: &Outbox,
) -> Result<(), StopCause> {
    let has_video = request_has_video(request);
    let (sources, path) = (&shared.deps.sources, Path::new(&request.path));
    let mut source = match clip {
        None => sources.open(path),
        Some(_) => sources.open_clip(path),
    }
    .map_err(|e| from_video(&e, has_video))?;
    let info = source.info().clone();
    let mut decoder = shared
        .deps
        .decoders
        .create(&info)
        .map_err(|e| from_video(&e, has_video))?;
    let halt = external(shared, guard, outbox);
    let run = RunContext {
        halt: halt.clone(),
        bounds: Bounds::for_idle(shared.config.idle),
        container: FrameSize {
            width: info.width,
            height: info.height,
        },
        active_videos: {
            let admission = shared.config.admission.clone();
            Arc::new(move || admission.snapshot().running)
        },
        turn: clip.map(|clip| clip.turn),
    };
    let analysers = &shared.deps.analysers;
    let StagePair { decode, track } = match clip {
        None => analysers.create(request, run),
        Some(clip) => analysers.create_clip(request, run, Arc::clone(&clip.frames)),
    }
    .map_err(|e| {
        cause_of(&e)
            .or_else(|| halt.cause())
            .unwrap_or_else(|| StopCause::Fault(e.to_string()))
    })?;
    let mut builder = window_builder(shared, request, decoder.name())?;
    if let Some(clip) = clip {
        builder.report_at_once();
        source = Box::new(ClipSource::new(source, Arc::clone(&clip.frames)));
    }
    if request.start_s > 0.0 {
        source.seek(request.start_s);
    }
    std::thread::scope(|scope| {
        let tracking = std::thread::Builder::new()
            .name(format!("video-trk-{}", next_run()))
            .spawn_scoped(scope, || {
                let mut track = track;
                // declared after the stage: dropped first, so the ring closes before the
                // receiver goes
                let _guard = StageGuard::new("track", &halt, track.closer());
                if let Err(cause) =
                    track_loop(&mut *track, builder, outbox, shared, has_video, &halt)
                {
                    halt.stop(cause);
                }
                track.clock().clone()
            });
        let tracking = match tracking {
            Ok(t) => t,
            Err(e) => {
                halt.stop(StopCause::Fault(format!("the track thread: {e}")));
                return;
            }
        };
        let decoded = {
            let mut decode = decode;
            let _guard = StageGuard::new("decode", &halt, decode.closer());
            if let Err(cause) = decode_loop(
                &mut *decode,
                source.as_mut(),
                decoder.as_mut(),
                has_video,
                &halt,
            ) {
                halt.stop(cause);
            }
            decode.totals()
        };
        let tracked = tracking.join().unwrap_or_else(|payload| {
            // the track guard recorded the fault; the payload goes to the log
            tracing::error!(
                video = %request.video_ref,
                "the track stage panicked: {}",
                gpu_video::panic_message(&*payload)
            );
            StageClock::default()
        });
        let outcome = outcome_label(halt.cause().as_ref());
        (shared.config.on_run_end)(&RunTotals::of(
            &request.video_ref,
            outcome,
            &decoded,
            &tracked,
        ));
    });
    halt.cause().map_or(Ok(()), Err)
}

/// The window builder of a request: its detector's labels, the tracker's shadow age and which
/// classes' tracks carry an appearance vector.
fn window_builder(
    shared: &Shared,
    request: &AnalyseRequest,
    decoder: &str,
) -> Result<WindowBuilder, StopCause> {
    let analysers = &shared.deps.analysers;
    let mut builder = WindowBuilder::new(
        request,
        analysers.labels(request),
        analysers.max_shadow_tracking_age(request),
    )
    .map_err(|e| StopCause::Fault(e.to_string()))?;
    builder.set_decoder(decoder);
    builder.set_track_vectors(analysers.track_vectors(request).map_err(StopCause::Fault)?);
    Ok(builder)
}

/// Numbers the runs of the process, for the track threads' names.
fn next_run() -> u64 {
    static RUNS: AtomicU64 = AtomicU64::new(0);
    RUNS.fetch_add(1, Ordering::Relaxed)
}

/// Runs a video and answers however it ends. A panic anywhere in the run (the analysis, the
/// tracker, a model) is a fault of the engine: it ends the stream with `INTERNAL`, never with a
/// clean end of stream and no status.
fn run_video(
    shared: &Arc<Shared>,
    request: &AnalyseRequest,
    clip: Option<&ClipRun>,
    guard: &Arc<SlotGuard>,
    outbox: &Outbox,
) {
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        analyse(shared, request, clip, guard, outbox)
    }))
    .unwrap_or_else(|payload| {
        Err(StopCause::Fault(format!(
            "the video run panicked: {}",
            gpu_video::panic_message(&*payload)
        )))
    });
    let last = match ended {
        Ok(()) | Err(StopCause::ClientGone) => return,
        Err(StopCause::Refused(r)) => Ok(AnalyseEvent {
            event: Some(analyse_event::Event::Refusal(r)),
        }),
        Err(StopCause::Cancelled) => Err(Status::cancelled("cancelled by Cancel")),
        Err(StopCause::Idle) => Err(Status::deadline_exceeded(
            "no progress to the client; the slot was released",
        )),
        Err(StopCause::Draining { resume_s }) => Err(Status::unavailable(format!(
            "the engine is draining; resume at {resume_s} s"
        ))),
        Err(StopCause::Stopped) => Err(Status::unavailable(
            "the engine stopped before the window ended",
        )),
        // no resume time: the job counts it and retries within its own bound
        Err(StopCause::Busy(what)) => Err(Status::unavailable(format!("{CARD_BUSY}: {what}"))),
        Err(StopCause::Fault(why)) => {
            tracing::error!(video = %request.video_ref, "the video run failed: {why}");
            Err(Status::internal(why))
        }
    };
    // The client may be gone; the run is over either way.
    outbox.last(last);
}

impl VideoService {
    /// A service of `config` over `deps`.
    #[must_use]
    pub fn new(
        config: ServiceConfig,
        deps: Deps,
        facts: Arc<dyn Fn() -> Facts + Send + Sync>,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                deps,
                config,
                facts,
                draining: AtomicBool::new(false),
                force_stop: AtomicBool::new(false),
            }),
        }
    }

    /// The slots its videos run on.
    #[must_use]
    pub fn slots(&self) -> &Admission {
        &self.shared.config.admission
    }

    /// The videos holding a slot now, those of a service that shares the slots included.
    #[must_use]
    pub fn running(&self) -> u32 {
        self.slots().snapshot().running
    }

    /// The engine's status, as `Status` answers it.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let facts = (self.shared.facts)();
        let snap = self.slots().snapshot();
        let draining = self.shared.draining.load(Ordering::Acquire);
        let (ready, reason) = if draining {
            (false, "the engine is draining".to_owned())
        } else {
            (facts.ready, facts.not_ready_reason)
        };
        EngineStatus {
            ready,
            not_ready_reason: reason,
            slots_total: snap.slots,
            slots_free: snap.slots.saturating_sub(snap.running),
            fresh_slots: snap.fresh_slots,
            waiting: snap.waiting,
            models: facts.models,
            gpu_name: facts.gpu_name,
            gpu_uuid: facts.gpu_uuid,
            registry_ok: facts.registry_ok,
            tasks_version: TASKS_VERSION,
        }
    }

    /// The facts of the clip in `file`, from its container alone. Blocks on the disk.
    ///
    /// # Errors
    ///
    /// Why the file cannot be read.
    pub fn clip_facts(&self, file: &ClipFile) -> Result<ClipFacts, VideoError> {
        let mut source = self.shared.deps.sources.open_clip((**file).as_ref())?;
        source.clip_facts()
    }

    /// Runs the video `request` names, a `clip` with its frames picked or, with none, one of the
    /// product's: the checks, the wait for a slot, then the run on a thread of its own. Dropping the
    /// events stops it.
    ///
    /// # Errors
    ///
    /// The status of a request that is wrong, of an engine that is not ready, and of a full line.
    pub async fn run(
        &self,
        request: AnalyseRequest,
        clip: Option<ClipRun>,
    ) -> Result<ReceiverStream<Item>, Status> {
        let shared = &self.shared;
        if let Some(why) = check_request(&request, &shared.config.media_roots) {
            return Err(Status::invalid_argument(why));
        }
        let now = self.status();
        if !now.ready {
            return Err(Status::unavailable(now.not_ready_reason));
        }
        // refused here, before a slot: a model that cannot run touches no other video
        shared.deps.analysers.check_tasks(&request)?;
        let ask = AdmissionRequest {
            video_ref: request.video_ref.clone(),
            priority: Priority::try_from(request.priority).unwrap_or(Priority::Backlog),
            solo: request.solo,
            client: clip.as_ref().map_or_else(String::new, |c| c.client.clone()),
        };
        let guard = match self.slots().acquire(ask).await {
            Admit::Admitted(guard) => guard,
            Admit::Full => {
                return Err(Status::resource_exhausted(
                    "every slot is busy and the waiting line is full",
                ));
            }
            Admit::Duplicate => {
                return Err(Status::already_exists(format!(
                    "video {} is already in the engine",
                    request.video_ref
                )));
            }
            Admit::Gone => return Err(Status::cancelled("cancelled while waiting for a slot")),
            Admit::Draining => return Err(Status::unavailable("the engine is draining")),
        };
        if guard.cancelled() {
            return Err(Status::cancelled("cancelled before the video started"));
        }
        let (tx, rx) = mpsc::channel(shared.config.queue.max(1));
        let outbox = Outbox {
            tx,
            handle: Handle::current(),
            idle: shared.config.idle,
        };
        let shared = Arc::clone(shared);
        let guard = Arc::new(guard);
        // A blocking thread: decode and analysis wait on the card. The guard moves in, so the slot
        // is given back when the run ends however it ends, after the clip's file: a drain waits for the slot.
        tokio::task::spawn_blocking(move || {
            run_video(&shared, &request, clip.as_ref(), &guard, &outbox);
            drop(clip);
            drop(guard);
        });
        Ok(ReceiverStream::new(rx))
    }

    /// Stops admitting: waiting requests leave with `UNAVAILABLE`, running ones end at their next window.
    pub fn begin_drain(&self) {
        self.shared.draining.store(true, Ordering::Release);
        self.slots().begin_drain();
    }

    /// Drains: true when every running video ended within `grace`; otherwise the rest are stopped.
    pub async fn drain(&self, grace: Duration) -> bool {
        self.begin_drain();
        if self.slots().wait_idle(grace).await {
            return true;
        }
        self.shared.force_stop.store(true, Ordering::Release);
        self.slots().wait_idle(Duration::from_secs(5)).await;
        false
    }
}

type AnalyseStream = Pin<Box<dyn Stream<Item = Item> + Send + 'static>>;

/// The largest message either way: a still of a 4K frame is a few megabytes.
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Serves the service behind `door` on `listener` until `shutdown` completes, then drains: waiting requests are
/// refused, running videos get `grace` to end (each ends at its next window), then the rest are
/// stopped and the connections get three seconds to close before they are severed.
///
/// # Errors
///
/// The gRPC server fails while serving.
pub async fn serve(
    listener: tokio::net::TcpListener,
    door: &Door,
    service: VideoService,
    grace: Duration,
    shutdown: impl Future<Output = ()>,
) -> Result<(), tonic::transport::Error> {
    let keepalive = Keepalive::default();
    let router = tonic::transport::Server::builder()
        .http2_keepalive_interval(Some(keepalive.interval))
        .http2_keepalive_timeout(Some(keepalive.timeout))
        .layer(door.clone())
        .add_service(
            VideoEngineServer::new(service.clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES)
                .max_encoding_message_size(MAX_MESSAGE_BYTES),
        );
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let sever = CancellationToken::new();
    let server = router.serve_with_incoming_shutdown(incoming(listener, sever.clone()), async {
        let _ = stopped.await;
    });
    tokio::pin!(server);
    tokio::select! {
        ended = &mut server => return ended,
        () = shutdown => {}
    }
    service.drain(grace).await;
    let _ = stop.send(());
    close(server, &sever, tokio::time::Instant::now() + CLOSE).await
}

#[tonic::async_trait]
impl VideoEngine for VideoService {
    type AnalyseStream = AnalyseStream;

    async fn analyse(
        &self,
        request: Request<AnalyseRequest>,
    ) -> Result<Response<Self::AnalyseStream>, Status> {
        let events = self.run(request.into_inner(), None).await?;
        Ok(Response::new(Box::pin(events)))
    }

    async fn status(
        &self,
        _request: Request<StatusRequest>,
    ) -> Result<Response<EngineStatus>, Status> {
        Ok(Response::new(Self::status(self)))
    }

    async fn load_model(
        &self,
        request: Request<LoadModelRequest>,
    ) -> Result<Response<LoadModelReply>, Status> {
        if self.shared.draining.load(Ordering::Acquire) {
            return Err(Status::unavailable("the engine is draining"));
        }
        let name = request.into_inner().name;
        let loaded = self.shared.deps.analysers.load_model(&name).await?;
        Ok(Response::new(LoadModelReply { loaded }))
    }

    async fn cancel(
        &self,
        request: Request<CancelRequest>,
    ) -> Result<Response<CancelReply>, Status> {
        let video_ref = request.into_inner().video_ref;
        match self.slots().cancel(&video_ref) {
            CancelWhere::Unknown => Err(Status::not_found(format!("no video {video_ref}"))),
            CancelWhere::Waiting | CancelWhere::Running => Ok(Response::new(CancelReply {})),
        }
    }
}

#[cfg(test)]
mod tests;
