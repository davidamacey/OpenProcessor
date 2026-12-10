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
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use gpu_video::demux::{PacketSource, StreamInfo};
use gpu_video::session::{DecodedFrame, Decoder, FrameSink};
use gpu_video::{Refusal as VideoRefusal, VideoError};
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use super::proto::video_engine_server::{VideoEngine, VideoEngineServer};
use super::proto::{
    AnalyseEvent, AnalyseRequest, CancelReply, CancelRequest, EngineStatus, ModelStatus, Priority,
    Refusal, RefusalCode, StatusRequest, analyse_event,
};
use super::sampling::{
    Event, FrameObs, FrameSize, Geometry, ObjectObs, StillOutcome, WindowBuilder, frame_geometry,
};
use super::slots::{Admission, AdmissionRequest, Admit, CancelWhere, SlotGuard};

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

/// What an analyser made of one frame and its still.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    /// The frame's boxes.
    pub obs: Observation,
    /// What the still step did: the analyser decides the still of each frame (the request's
    /// schedule) and encodes it from the frame's own slot.
    pub still: StillOutcome,
    /// The still's JPEG when it was encoded.
    pub jpeg: Vec<u8>,
}

impl Seen {
    /// A frame with no still.
    #[must_use]
    pub fn without_still(obs: Observation) -> Self {
        Self {
            obs,
            still: StillOutcome::None,
            jpeg: Vec::new(),
        }
    }
}

/// One video's analysis: turns a decoded frame upright, runs the detectors and the tracker on it,
/// and takes its still when the request's schedule asks for one. Made per request by
/// [`Analysers::create`].
pub trait Analyser: Send {
    /// Crops the frame to `geometry`, turns it, detects, takes its still when one is due, and
    /// tracks.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] for a fault of the card or the models.
    fn observe(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        t_s: f64,
    ) -> Result<Seen, AnalyseError>;
}

/// Opens a file as packets.
pub trait Sources: Send + Sync {
    /// # Errors
    ///
    /// The refusal-carrying errors of [`gpu_video::demux::Mp4Demuxer::open`].
    fn open(&self, path: &Path) -> Result<Box<dyn PacketSource>, VideoError>;
}

/// Makes a decoder for a stream.
pub trait Decoders: Send + Sync {
    /// # Errors
    ///
    /// [`VideoError::Unsupported`] for a stream the card does not decode; faults of the card.
    fn create(&self, info: &StreamInfo) -> Result<Box<dyn Decoder>, VideoError>;
}

/// Makes an analyser for a request.
pub trait Analysers: Send + Sync {
    /// # Errors
    ///
    /// [`AnalyseError`] when the models or the card cannot serve the request.
    fn create(&self, request: &AnalyseRequest) -> Result<Box<dyn Analyser>, AnalyseError>;
    /// The object detector's class names in index order.
    fn labels(&self) -> &[String];
    /// The tracker's `maxShadowTrackingAge`, which the track expiry must exceed.
    fn max_shadow_tracking_age(&self) -> u32;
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
#[derive(Debug, Clone)]
pub struct ServiceConfig {
    /// K.
    pub slots: u32,
    /// How many of the K are held for fresh videos.
    pub fresh_slots: u32,
    /// The read-only mounts a video's path must lie under (`VE_MEDIA_ROOTS`).
    pub media_roots: Vec<String>,
    /// How long a run waits to hand an event to a client that does not read (`VE_IDLE_SECONDS`).
    pub idle: Duration,
    /// Events a run may have in flight to its client: the backpressure bound.
    pub queue: usize,
}

/// The service.
#[derive(Clone)]
pub struct VideoService {
    shared: Arc<Shared>,
}

struct Shared {
    admission: Admission,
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
    None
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

/// How a run ended other than by finishing.
#[derive(Debug)]
enum Stop {
    /// `Cancel` reached it.
    Cancelled,
    /// The client went away.
    ClientGone,
    /// An event waited for the client longer than `idle`.
    Idle,
    /// The engine is draining and the window just sent was the last it ran.
    Draining { resume_s: f64 },
    /// The drain's grace ran out.
    Stopped,
    /// The video cannot be analysed.
    Refused(Refusal),
    /// A fault of the engine or the card.
    Fault(String),
}

impl Stop {
    fn from_video(error: &VideoError, has_video: bool) -> Self {
        refusal_of(error, has_video).map_or_else(|| Self::Fault(error.to_string()), Self::Refused)
    }
}

type Item = Result<AnalyseEvent, Status>;

/// Hands events to the response stream from the run's blocking thread.
struct Outbox {
    tx: mpsc::Sender<Item>,
    handle: Handle,
    idle: Duration,
}

impl Outbox {
    fn send(&self, item: Item) -> Result<(), Stop> {
        let sent = self
            .handle
            .block_on(async { tokio::time::timeout(self.idle, self.tx.send(item)).await });
        match sent {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_closed)) => Err(Stop::ClientGone),
            Err(_elapsed) => Err(Stop::Idle),
        }
    }

    fn event(&self, event: analyse_event::Event) -> Result<(), Stop> {
        self.send(Ok(AnalyseEvent { event: Some(event) }))
    }
}

/// A run that must end now: cancelled, or the drain's grace has run out.
fn stopped(shared: &Shared, guard: &SlotGuard) -> Option<Stop> {
    if guard.cancelled() {
        Some(Stop::Cancelled)
    } else if shared.force_stop.load(Ordering::Acquire) {
        Some(Stop::Stopped)
    } else {
        None
    }
}

/// The frames of one video: what the decoder hands over becomes boxes, stills and windows.
struct Run<'a> {
    analyser: Box<dyn Analyser>,
    builder: WindowBuilder,
    outbox: &'a Outbox,
    guard: &'a SlotGuard,
    shared: &'a Shared,
    container: FrameSize,
    rotation: i32,
    stop: Option<Stop>,
    /// Pictures the decoder or the demuxer lost since the last frame: carried by the next one.
    pending_errors: u32,
    /// The error behind the latest of them, which refuses the video if no frame ever decodes.
    last_error: Option<VideoError>,
}

impl Run<'_> {
    fn step(&mut self, frame: &DecodedFrame) -> Result<(), Stop> {
        if let Some(stop) = stopped(self.shared, self.guard) {
            return Err(stop);
        }
        if frame.pts_us < 0 {
            return Ok(()); // before the presentation start: decoded to feed the reorder buffer, not shown
        }
        let t_s = frame.pts_us as f64 / 1e6;
        let d = frame.display;
        let geometry = frame_geometry(
            (d.left, d.top, d.right, d.bottom),
            self.container,
            self.rotation,
        );
        let Seen { obs, still, jpeg } = self
            .analyser
            .observe(frame, &geometry, t_s)
            .map_err(|e| Stop::Fault(e.to_string()))?;
        let obs = FrameObs {
            t_s,
            size: geometry.shown,
            inferred: obs.inferred,
            objects: obs.objects,
            terminated: obs.terminated,
            decode_errors: std::mem::take(&mut self.pending_errors),
        };
        for event in self.builder.add_frame(&obs, still, jpeg) {
            self.send(event)?;
        }
        Ok(())
    }

    fn send(&self, event: Event) -> Result<(), Stop> {
        match event {
            Event::Still(s) => self.outbox.event(analyse_event::Event::Still(s)),
            Event::WindowEnd(w) => {
                let (done, end_s) = (w.done, w.end_s);
                self.outbox.event(analyse_event::Event::WindowEnd(w))?;
                if !done && self.shared.draining.load(Ordering::Acquire) {
                    return Err(Stop::Draining { resume_s: end_s });
                }
                Ok(())
            }
        }
    }
}

impl Run<'_> {
    /// A damaged picture or sample: counted, and the video goes on.
    fn lose(&mut self, error: VideoError) {
        self.pending_errors += 1;
        self.last_error = Some(error);
    }
}

impl FrameSink for Run<'_> {
    fn decode_errors(&mut self, count: u32) {
        self.pending_errors += count;
    }

    fn frame(&mut self, frame: &DecodedFrame) -> Result<(), VideoError> {
        if let Err(stop) = self.step(frame) {
            self.stop.get_or_insert(stop);
        }
        match self.stop {
            None => Ok(()),
            Some(_) => Err(VideoError::Sink("the run stopped".into())),
        }
    }
}

/// Runs one video to its end; `Ok` when its last window or its refusal was sent.
fn analyse(
    shared: &Shared,
    request: &AnalyseRequest,
    guard: &SlotGuard,
    outbox: &Outbox,
) -> Result<(), Stop> {
    let has_video = request_has_video(request);
    let mut source = shared
        .deps
        .sources
        .open(Path::new(&request.path))
        .map_err(|e| Stop::from_video(&e, has_video))?;
    let info = source.info().clone();
    let mut decoder = shared
        .deps
        .decoders
        .create(&info)
        .map_err(|e| Stop::from_video(&e, has_video))?;
    let analyser = shared
        .deps
        .analysers
        .create(request)
        .map_err(|e| Stop::Fault(e.to_string()))?;
    let mut builder = WindowBuilder::new(
        request,
        shared.deps.analysers.labels().to_vec(),
        shared.deps.analysers.max_shadow_tracking_age(),
    )
    .map_err(|e| Stop::Fault(e.to_string()))?;
    builder.set_decoder(decoder.name());
    if request.start_s > 0.0 {
        source.seek(request.start_s);
    }
    let mut run = Run {
        analyser,
        builder,
        outbox,
        guard,
        shared,
        container: FrameSize {
            width: info.width,
            height: info.height,
        },
        rotation: request.rotation_deg,
        stop: None,
        pending_errors: 0,
        last_error: None,
    };
    run.pump(source.as_mut(), decoder.as_mut(), has_video)?;
    run.finish(has_video)
}

impl Run<'_> {
    /// Feeds every packet to the decoder, then flushes it. A damaged stream is analysed as far as
    /// it decodes, as the C++ engine did: a failed picture or a sample that cannot be read is
    /// counted, and only a video that never gave a frame is refused (see [`Run::finish`]).
    fn pump(
        &mut self,
        source: &mut dyn PacketSource,
        decoder: &mut dyn Decoder,
        has_video: bool,
    ) -> Result<(), Stop> {
        let ended = |run: &mut Self, error: &VideoError| {
            run.stop
                .take()
                .unwrap_or_else(|| Stop::from_video(error, has_video))
        };
        loop {
            if let Some(stop) = stopped(self.shared, self.guard) {
                return Err(stop);
            }
            if self.outbox.tx.is_closed() {
                return Err(Stop::ClientGone);
            }
            let packet = match source.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                // a malformed sample (the demuxer has moved past it): lost, and the next one is read
                Err(e @ VideoError::Bitstream(_)) => {
                    self.lose(e);
                    continue;
                }
                // a sample the file does not hold is the end of the file, as when a recording was cut
                // off; an I/O error or a damaged container is not (the video is not finished)
                Err(e @ VideoError::SampleTable(_)) if self.builder.frames_seen() > 0 => {
                    self.lose(e);
                    break;
                }
                Err(e) => return Err(Stop::from_video(&e, has_video)),
            };
            match decoder.decode(&packet, self) {
                Ok(()) => {}
                Err(e @ VideoError::Bitstream(_)) if self.stop.is_none() => self.lose(e),
                Err(e) => return Err(ended(self, &e)),
            }
        }
        if let Err(e) = decoder.flush(self) {
            if self.stop.is_some() || !matches!(e, VideoError::Bitstream(_)) {
                return Err(ended(self, &e));
            }
            self.lose(e);
        }
        Ok(())
    }

    /// The end of a run that decoded to its end: the last window, or the refusal of a video that
    /// never gave a frame.
    fn finish(&mut self, has_video: bool) -> Result<(), Stop> {
        if self.builder.frames_seen() == 0 {
            if let Some(e) = self.last_error.take() {
                return Err(Stop::from_video(&e, has_video));
            }
            let why = refusal(
                if has_video {
                    RefusalCode::VideoCodec
                } else {
                    RefusalCode::VideoUnreadable
                },
                "the file gave no video frame",
            );
            return Err(Stop::Refused(why));
        }
        match self.builder.finish() {
            Some(mut last) => {
                // errors after the last frame have no frame to ride on
                if let Event::WindowEnd(w) = &mut last
                    && let Some(counters) = w.counters.as_mut()
                {
                    counters.decode_errors += u64::from(std::mem::take(&mut self.pending_errors));
                }
                self.send(last)
            }
            None => Ok(()),
        }
    }
}

/// Runs a video and answers however it ends. A panic anywhere in the run (the analysis, the
/// tracker, a model) is a fault of the engine: it ends the stream with `INTERNAL`, never with a
/// clean end of stream and no status.
fn run_video(shared: &Shared, request: &AnalyseRequest, guard: &SlotGuard, outbox: &Outbox) {
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        analyse(shared, request, guard, outbox)
    }))
    .unwrap_or_else(|payload| {
        Err(Stop::Fault(format!(
            "the video run panicked: {}",
            gpu_video::panic_message(&*payload)
        )))
    });
    let last = match ended {
        Ok(()) | Err(Stop::ClientGone) => return,
        Err(Stop::Refused(r)) => Ok(AnalyseEvent {
            event: Some(analyse_event::Event::Refusal(r)),
        }),
        Err(Stop::Cancelled) => Err(Status::cancelled("cancelled by Cancel")),
        Err(Stop::Idle) => Err(Status::deadline_exceeded(
            "no progress to the client; the slot was released",
        )),
        Err(Stop::Draining { resume_s }) => Err(Status::unavailable(format!(
            "the engine is draining; resume at {resume_s} s"
        ))),
        Err(Stop::Stopped) => Err(Status::unavailable(
            "the engine stopped before the window ended",
        )),
        Err(Stop::Fault(why)) => {
            tracing::error!(video = %request.video_ref, "the video run failed: {why}");
            Err(Status::internal(why))
        }
    };
    // The client may be gone; the run is over either way.
    let _ = outbox.send(last);
}

impl VideoService {
    /// # Errors
    ///
    /// [`super::slots::SlotConfigError`] for a slot count that is not usable.
    pub fn new(
        config: ServiceConfig,
        deps: Deps,
        facts: Arc<dyn Fn() -> Facts + Send + Sync>,
    ) -> Result<Self, super::slots::SlotConfigError> {
        Ok(Self {
            shared: Arc::new(Shared {
                admission: Admission::new(config.slots, config.fresh_slots)?,
                deps,
                config,
                facts,
                draining: AtomicBool::new(false),
                force_stop: AtomicBool::new(false),
            }),
        })
    }

    /// The engine's status, as `Status` answers it.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let facts = (self.shared.facts)();
        let snap = self.shared.admission.snapshot();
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
        }
    }

    /// Stops admitting: waiting requests leave with `UNAVAILABLE`, running ones end at their next window.
    pub fn begin_drain(&self) {
        self.shared.draining.store(true, Ordering::Release);
        self.shared.admission.begin_drain();
    }

    /// Drains: true when every running video ended within `grace`; otherwise the rest are stopped.
    pub async fn drain(&self, grace: Duration) -> bool {
        self.begin_drain();
        if self.shared.admission.wait_idle(grace).await {
            return true;
        }
        self.shared.force_stop.store(true, Ordering::Release);
        self.shared
            .admission
            .wait_idle(Duration::from_secs(5))
            .await;
        false
    }
}

type AnalyseStream = Pin<Box<dyn Stream<Item = Item> + Send + 'static>>;

/// The largest message either way: a still of a 4K frame is a few megabytes.
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Serves the service on `listener` until `shutdown` completes, then drains: waiting requests are
/// refused, running videos get `grace` to end (each ends at its next window), then the rest are
/// stopped and the connections close.
///
/// # Errors
///
/// The gRPC server fails while serving.
pub async fn serve(
    listener: tokio::net::TcpListener,
    service: VideoService,
    grace: Duration,
    shutdown: impl Future<Output = ()>,
) -> Result<(), tonic::transport::Error> {
    let router = tonic::transport::Server::builder().add_service(
        VideoEngineServer::new(service.clone())
            .max_decoding_message_size(MAX_MESSAGE_BYTES)
            .max_encoding_message_size(MAX_MESSAGE_BYTES),
    );
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = router.serve_with_incoming_shutdown(
        tokio_stream::wrappers::TcpListenerStream::new(listener),
        async {
            let _ = stopped.await;
        },
    );
    tokio::pin!(server);
    tokio::select! {
        ended = &mut server => return ended,
        () = shutdown => {}
    }
    service.drain(grace).await;
    let _ = stop.send(());
    server.await
}

#[tonic::async_trait]
impl VideoEngine for VideoService {
    type AnalyseStream = AnalyseStream;

    async fn analyse(
        &self,
        request: Request<AnalyseRequest>,
    ) -> Result<Response<Self::AnalyseStream>, Status> {
        let request = request.into_inner();
        let shared = &self.shared;
        if let Some(why) = check_request(&request, &shared.config.media_roots) {
            return Err(Status::invalid_argument(why));
        }
        let now = self.status();
        if !now.ready {
            return Err(Status::unavailable(now.not_ready_reason));
        }
        let ask = AdmissionRequest {
            video_ref: request.video_ref.clone(),
            priority: Priority::try_from(request.priority).unwrap_or(Priority::Backlog),
            solo: request.solo,
        };
        let guard = match shared.admission.acquire(ask).await {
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
        // A blocking thread: decode and analysis wait on the card. The guard moves in, so the slot
        // is given back when the run ends however it ends.
        tokio::task::spawn_blocking(move || {
            run_video(&shared, &request, &guard, &outbox);
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn status(
        &self,
        _request: Request<StatusRequest>,
    ) -> Result<Response<EngineStatus>, Status> {
        Ok(Response::new(Self::status(self)))
    }

    async fn cancel(
        &self,
        request: Request<CancelRequest>,
    ) -> Result<Response<CancelReply>, Status> {
        let video_ref = request.into_inner().video_ref;
        match self.shared.admission.cancel(&video_ref) {
            CancelWhere::Unknown => Err(Status::not_found(format!("no video {video_ref}"))),
            CancelWhere::Waiting | CancelWhere::Running => Ok(Response::new(CancelReply {})),
        }
    }
}

#[cfg(test)]
mod tests;
