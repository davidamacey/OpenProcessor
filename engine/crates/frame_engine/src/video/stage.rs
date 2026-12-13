//! The two stages of a video and what they hand each other (plan 06b section 4): the decode side
//! ([`DecodeStage`], the decoder's sink, on the run's blocking thread) tickets each shown frame
//! ([`Ticket`]) to the track side ([`TrackStage`], a scoped thread) over a bounded channel; the run's
//! [`Halt`] holds the first cause of a stop, and a [`StageGuard`] closes the ring however a stage
//! ends, so the other stage wakes within [`POLL`].
//!
//! The model calls of a video as the analysis submits them: every call of a detector frame goes out
//! at once, each owning its input slot, and the frame's answers are waited for together
//! ([`Answers::wait_all`]), so the object and face detectors of one frame run side by side instead
//! of one after the other (plan 06b section 4.1).
//!
//! An [`Answer`] is one call's answer in flight. Dropping it cancels the call, never aborts it: the
//! call's task drops the call's future on the blocking pool, because a future dropped while its
//! unit runs waits for that unit ([`crate::models::in_process`] `Pending`), which must not happen
//! on a runtime worker. The input slot goes back to the arena behind the hand-off's gate
//! ([`Handoff::slot_gate`]): the writer's event, no live job and the model's read, on every path.

use std::future::Future;
use std::sync::Arc;
use std::sync::{Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use gpu_frame::{
    CallError, CallSuppression, CallTurn, Event, Gate, InferCall, InputSlot, InputTensor,
    OutputTensor,
};
use tokio::runtime::Handle;
use tokio::sync::oneshot;

use gpu_video::VideoError;
use gpu_video::session::{FrameSink, PixelFormat};

use super::metrics::{DecodeTotals, StageClock};
use super::proto::Refusal;
use super::ring::{Lease, RingCloser, RingError, SlotMemory};
use super::sampling::{FrameObs, FrameSize, Geometry, StillOutcome};
use crate::branches::{InputSpec, detect, faces};
use crate::models::{Handoff, InProcess};

/// The bound of one model call.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Total retry time for a busy card (frame pool, input arena, model queue).
pub const BUSY_BOUND: Duration = Duration::from_secs(30);

/// Shown frames a video's ring holds at admission (plan 06 section 2.5): the frame being written,
/// the one in flight to the track side and the one the tracker reads.
pub const BASE_SLOTS: usize = 3;

/// Polled with this period by every wait of a stage: the bound on how late a stop is seen.
pub const POLL: Duration = Duration::from_millis(20);

/// Detector frames the videos on the card aim to have in the models' queues together (plan 06
/// section 2.5): each video looks ahead `ceil(LOOKAHEAD_TARGET_BATCH / active videos)` of them.
pub const LOOKAHEAD_TARGET_BATCH: u32 = 4;
/// The most detector frames one video looks ahead, alone on the card.
pub const MAX_DETECTOR_FRAMES_AHEAD: u32 = 4;

/// The detector frames a video looks ahead (W) when `active` videos run:
/// `clamp(ceil(LOOKAHEAD_TARGET_BATCH / active), 1, MAX_DETECTOR_FRAMES_AHEAD)`.
#[must_use]
pub fn lookahead(active: u32) -> u32 {
    LOOKAHEAD_TARGET_BATCH
        .div_ceil(active.max(1))
        .clamp(1, MAX_DETECTOR_FRAMES_AHEAD)
}

/// Which frames' slots outlive their frame's submit (plan 14 section 4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    /// None: the track side reads no slot.
    Nothing,
    /// The slots of the frames a detector ran on: an appearance encoder cuts its crops from
    /// them.
    DetectorFrames,
    /// Every frame's slot: a correlation filter reads each one.
    EveryFrame,
}

/// The ring's slot target for a look-ahead of `w` detector frames, one every `interval + 1`
/// frames: `w` detector frames, the frame being written and the frame the tracker reads for
/// [`Hold::DetectorFrames`], every frame between them too for [`Hold::EveryFrame`], and
/// [`BASE_SLOTS`] when no slot outlives its frame's submit.
#[must_use]
pub fn ring_target(w: u32, interval: u32, hold: Hold) -> usize {
    match hold {
        Hold::Nothing => BASE_SLOTS,
        Hold::DetectorFrames => BASE_SLOTS.max(w as usize + 2),
        Hold::EveryFrame => w as usize * (interval as usize + 1) + 1,
    }
}

/// The ticket channel's capacity: the largest ring target, so the channel bounds the decode side
/// as the ring does.
#[must_use]
pub fn ticket_cap(interval: u32) -> usize {
    ring_target(MAX_DETECTOR_FRAMES_AHEAD, interval, Hold::EveryFrame).max(ring_target(
        MAX_DETECTOR_FRAMES_AHEAD,
        interval,
        Hold::DetectorFrames,
    ))
}

/// Why a run ends other than by finishing: the cause the first stage that saw it records.
#[derive(Debug, Clone, PartialEq)]
pub enum StopCause {
    /// `Cancel` reached it.
    Cancelled,
    /// The client went away.
    ClientGone,
    /// An event waited for the client longer than `idle`.
    Idle,
    /// The engine is draining and the window just sent was the last it ran.
    Draining {
        /// Where the next request resumes.
        resume_s: f64,
    },
    /// The card stayed busy past the bound.
    Busy(String),
    /// The drain's grace ran out.
    Stopped,
    /// The video cannot be analysed.
    Refused(Refusal),
    /// A fault of the engine or the card.
    Fault(String),
}

/// Why a stage stopped.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StageError {
    /// The run was halted (its cause is in the [`Halt`]).
    #[error("the run was halted")]
    Halted,
    /// The card stayed busy past the bound.
    #[error("the card is busy: {0}")]
    Busy(String),
    /// A fault.
    #[error("{0}")]
    Fault(String),
}

type External = Box<dyn Fn() -> Option<StopCause> + Send + Sync>;

struct HaltState {
    first: Mutex<Option<StopCause>>,
    external: External,
}

/// The stop of one run, shared by its stages: the first cause recorded, and the external flags
/// (the cancel, the drain's force stop) read through `external`.
#[derive(Clone)]
pub struct Halt(Arc<HaltState>);

impl std::fmt::Debug for Halt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Halt").field(&self.cause()).finish()
    }
}

impl Halt {
    /// A halt whose external flags `external` reads.
    #[must_use]
    pub fn new(external: External) -> Self {
        Self(Arc::new(HaltState {
            first: Mutex::new(None),
            external,
        }))
    }

    /// Records `cause` if none is recorded yet; true when it was the first.
    pub fn stop(&self, cause: StopCause) -> bool {
        let mut first = self.0.first.lock().unwrap_or_else(PoisonError::into_inner);
        if first.is_some() {
            return false;
        }
        *first = Some(cause);
        true
    }

    /// `Err(StageError::Halted)` once a cause is recorded or an external flag is set.
    ///
    /// # Errors
    ///
    /// [`StageError::Halted`].
    pub fn check(&self) -> Result<(), StageError> {
        match self.cause() {
            Some(_) => Err(StageError::Halted),
            None => Ok(()),
        }
    }

    /// The external cause when a flag is set, else the first recorded one: a fault the stop
    /// itself caused (a model shut down under a drain) never hides the cancel or the force stop.
    #[must_use]
    pub fn cause(&self) -> Option<StopCause> {
        (self.0.external)().or_else(|| {
            self.0
                .first
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        })
    }
}

/// Added to [`CALL_TIMEOUT`] and [`BUSY_BOUND`] in [`stall_bound`].
pub const STALL_MARGIN: Duration = Duration::from_secs(5);

/// The decode side's bound on a slot or ticket wait, counted since the track side last finished
/// a ticket: past the track side's own worst case for one ticket (one answer wait, then a send to
/// a client that may take `idle`), so it fires only when the track side is stuck.
#[must_use]
pub fn stall_bound(idle: Duration) -> Duration {
    CALL_TIMEOUT + BUSY_BOUND + idle + STALL_MARGIN
}

/// What a track side with appearance encoders adds to its worst ticket (plan 14 section 4.3): the
/// encoder crops' wait for room in the input region ([`BUSY_BOUND`]) and for the encoder's answers
/// ([`CALL_TIMEOUT`] and [`BUSY_BOUND`]), after the detectors' answers the bound already covers. The
/// real cause of such a wait (busy, timeout) is then the run's, not a stall.
pub const ENCODER_STALL: Duration =
    Duration::from_secs(CALL_TIMEOUT.as_secs() + 2 * BUSY_BOUND.as_secs());

/// How long the stages of a run wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    /// The track side's wait for a frame's answers.
    pub answers: Duration,
    /// The decode side's wait for a slot or for room in the ticket channel, since the track side
    /// last finished a ticket.
    pub stall: Duration,
    /// The retries of a busy card at admission (the ring's base slots and the decoder's charge).
    pub busy: Duration,
}

impl Bounds {
    /// The bounds of a run whose client may take `idle` to read an event.
    #[must_use]
    pub fn for_idle(idle: Duration) -> Self {
        Self {
            answers: CALL_TIMEOUT + BUSY_BOUND,
            stall: stall_bound(idle),
            busy: BUSY_BOUND,
        }
    }
}

/// Which detectors run on a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ran {
    /// The object detector.
    pub objects: bool,
    /// The face detector.
    pub faces: bool,
}

impl Ran {
    /// Whether any detector runs.
    #[must_use]
    pub fn any(self) -> bool {
        self.objects || self.faces
    }
}

/// One shown frame as the decode side numbered it.
#[derive(Debug, Clone, Copy)]
pub struct Shown {
    /// Its place among the shown frames of the run, from 0.
    pub seq: u64,
    /// Presentation time in seconds.
    pub t_s: f64,
    /// The crop and the shown size.
    pub geometry: Geometry,
    /// The detectors that run on it.
    pub ran: Ran,
    /// Pictures the decoder or the demuxer lost since the previous shown frame.
    pub decode_errors: u32,
}

/// What the decode side hands the track side for one frame: `slot` is `None` on a frame the track
/// side does not read (the visual tracker off), `answers` on a frame with no detector run.
pub struct Ticket<M: SlotMemory> {
    /// The frame.
    pub shown: Shown,
    /// Its slot, for the visual tracker.
    pub slot: Option<Lease<M>>,
    /// Its detector calls in flight.
    pub answers: Option<Answers>,
    /// What the still step did.
    pub still: StillOutcome,
    /// The still's JPEG when it was encoded.
    pub jpeg: Vec<u8>,
}

/// One message of the ticket channel.
#[expect(
    clippy::large_enum_variant,
    reason = "every message but the last is a frame: boxing it would allocate per frame for nothing"
)]
pub enum Flow<M: SlotMemory> {
    /// A shown frame.
    Frame(Ticket<M>),
    /// The end of the stream.
    End(EndOfStream),
}

/// What the decode side knows at the end of the stream.
#[derive(Debug, Default)]
pub struct EndOfStream {
    /// Pictures lost after the last shown frame: they have no frame to ride on.
    pub trailing_errors: u32,
    /// The error behind the latest lost picture, which refuses a video that never gave a frame.
    pub last_error: Option<VideoError>,
}

/// What the track side gives for each frame, in display order, then the end.
#[derive(Debug)]
pub enum Next {
    /// One frame's boxes and its still.
    Frame {
        /// The frame's boxes.
        obs: FrameObs,
        /// What the still step did.
        still: StillOutcome,
        /// The still's JPEG when it was encoded.
        jpeg: Vec<u8>,
    },
    /// The end of the stream.
    End(EndOfStream),
}

/// The decode side of one video: the decoder's sink. Each shown frame is ticketed inside its
/// display callback (plan 06b section 3.2, rule 2); the first error is latched, and every later
/// callback of the call answers it without touching the ring, the arena or the models.
pub trait DecodeStage: FrameSink + Send {
    /// A picture or sample the demuxer or the decoder lost: counted on the next frame.
    fn lose(&mut self, error: VideoError);
    /// Shown frames ticketed so far.
    fn frames_shown(&self) -> u64;
    /// The end of the stream: hands the track side the trailing errors.
    ///
    /// # Errors
    ///
    /// [`StageError`] when the end cannot be handed over (the run halted).
    fn end(&mut self) -> Result<(), StageError>;
    /// Closes the video's ring (the stage guards).
    fn closer(&self) -> RingCloser;
    /// The stage's clock, for the steps the run times around it (demux, decode).
    fn clock(&mut self) -> &mut StageClock;
    /// What the stage counted so far.
    fn totals(&self) -> DecodeTotals;
}

/// The track side of one video.
pub trait TrackStage: Send {
    /// The next frame's boxes in display order, or the end.
    ///
    /// # Errors
    ///
    /// [`StageError`] for a halted run or a fault of the tracker, the answers or the order.
    fn next(&mut self) -> Result<Next, StageError>;
    /// Closes the video's ring (the stage guards).
    fn closer(&self) -> RingCloser;
    /// The stage's clock, for the steps the run times around it (windows, send).
    fn clock(&mut self) -> &mut StageClock;
}

/// Both sides of a video, joined by a bounded channel private to them.
pub struct StagePair {
    /// The decode side (`T_dec`).
    pub decode: Box<dyn DecodeStage>,
    /// The track side (`T_trk`).
    pub track: Box<dyn TrackStage>,
}

/// Records a stage that unwinds as a fault naming it, and closes the ring however the stage ends,
/// so the other stage wakes within [`POLL`].
pub struct StageGuard<'a> {
    name: &'static str,
    halt: &'a Halt,
    closer: RingCloser,
}

impl<'a> StageGuard<'a> {
    /// A guard for the stage `name` of the run `halt`.
    #[must_use]
    pub fn new(name: &'static str, halt: &'a Halt, closer: RingCloser) -> Self {
        Self { name, halt, closer }
    }
}

impl Drop for StageGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.halt.stop(StopCause::Fault(format!(
                "the {} stage panicked",
                self.name
            )));
        }
        self.closer.close();
    }
}

/// Decoder surfaces a video is charged for at admission (plan 06b section 3.4), before its decoder
/// reports its own count at the first frame.
pub const DECODER_SURFACES_ESTIMATE: usize = 8;

/// Bytes of one decoder surface of `format` at `width` x `height`: two 4:2:0 planes, one byte a
/// sample for NV12 and two for P016.
#[must_use]
pub fn surface_bytes(format: PixelFormat, width: u32, height: u32) -> usize {
    let samples = width as usize * height as usize * 3 / 2;
    match format {
        PixelFormat::Nv12 => samples,
        PixelFormat::P016 => 2 * samples,
    }
}

/// The admission charge for a video's decoder: [`DECODER_SURFACES_ESTIMATE`] NV12 surfaces of the
/// container size, its height rounded up to whole 16-row macroblocks.
#[must_use]
pub fn decoder_estimate(container: FrameSize) -> usize {
    DECODER_SURFACES_ESTIMATE
        * surface_bytes(
            PixelFormat::Nv12,
            container.width,
            container.height.next_multiple_of(16),
        )
}

/// `attempt` until it is not [`RingError::Busy`], every [`POLL`] within `busy`, looking at `halt`
/// between; a busy card past `busy` is [`StageError::Busy`].
///
/// # Errors
///
/// [`StageError::Busy`] past `busy`, [`StageError::Halted`] once the run halts, and any other
/// refusal of `attempt` as a fault.
pub fn retry_busy<T>(
    busy: Duration,
    halt: &Halt,
    mut attempt: impl FnMut() -> Result<T, RingError>,
) -> Result<T, StageError> {
    let since = Instant::now();
    loop {
        match attempt() {
            Ok(value) => return Ok(value),
            Err(RingError::Busy(why)) if since.elapsed() >= busy => {
                return Err(StageError::Busy(why));
            }
            Err(RingError::Busy(_)) => {}
            Err(RingError::Halted | RingError::Closed) => return Err(StageError::Halted),
            Err(e) => return Err(StageError::Fault(e.to_string())),
        }
        halt.check()?;
        std::thread::sleep(POLL.min(busy.saturating_sub(since.elapsed())));
    }
}

/// The cause a stage error records: a fault or a busy card; a halt was recorded by whoever halted.
#[must_use]
pub fn cause_of(error: &StageError) -> Option<StopCause> {
    match error {
        StageError::Halted => None,
        StageError::Busy(what) => Some(StopCause::Busy(what.clone())),
        StageError::Fault(why) => Some(StopCause::Fault(why.clone())),
    }
}

/// What a model call gives.
pub type CallResult = Result<Vec<OutputTensor>, CallError>;

/// One model call's answer in flight. Dropping it cancels the call (its task stops and drops the
/// call on the blocking pool); it never aborts the task.
#[derive(Debug)]
pub struct Answer {
    result: mpsc::Receiver<CallResult>,
    _cancel: oneshot::Sender<()>,
}

/// The call's side of an [`Answer`]: where its result goes, and the cancel it watches.
#[derive(Debug)]
pub struct Responder {
    /// Takes the call's result (a send to a dropped answer is lost, and that is fine).
    pub result: mpsc::Sender<CallResult>,
    /// Completes when the answer is dropped.
    pub cancel: oneshot::Receiver<()>,
}

impl Answer {
    /// An answer and the responder that gives it.
    #[must_use]
    pub fn channel() -> (Self, Responder) {
        let (tx, rx) = mpsc::channel();
        let (cancel_tx, cancel_rx) = oneshot::channel();
        (
            Self {
                result: rx,
                _cancel: cancel_tx,
            },
            Responder {
                result: tx,
                cancel: cancel_rx,
            },
        )
    }

    /// An answer that is already given.
    #[must_use]
    pub fn given(result: CallResult) -> Self {
        let (answer, responder) = Self::channel();
        let _ = responder.result.send(result);
        answer
    }

    /// The call's result by `deadline`, looking at `halt` every [`POLL`]. A call the stop made
    /// fail is a fault here; [`Halt::cause`] puts the stop before it (plan 06b section 5).
    fn wait_polled(&self, deadline: Instant, halt: &Halt) -> Result<Vec<OutputTensor>, StageError> {
        loop {
            halt.check()?;
            let step = deadline.min(Instant::now() + POLL);
            match self.wait_until(step) {
                Ok(outputs) => return Ok(outputs),
                Err(CallError::Deadline) if Instant::now() < deadline => {}
                // still full after the call's own retries (`VideoCalls::submit`)
                Err(CallError::Overload { detail, .. }) => return Err(StageError::Busy(detail)),
                Err(e) => return Err(StageError::Fault(e.to_string())),
            }
        }
    }

    /// The call's result, waiting until `deadline` at most.
    ///
    /// # Errors
    ///
    /// The call's error; [`CallError::Deadline`] past `deadline`; [`CallError::Unavailable`] when
    /// the call's task ended without an answer.
    pub fn wait_until(&self, deadline: Instant) -> CallResult {
        let left = deadline.saturating_duration_since(Instant::now());
        match self.result.recv_timeout(left) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(CallError::Deadline),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(CallError::Unavailable(
                "the call's task ended without an answer".into(),
            )),
        }
    }
}

/// Runs `work` on `runtime` and answers with its result. A cancel (the [`Answer`] dropped) moves the
/// unfinished `work` to the blocking pool and drops it there: `work` owns its input slot and its
/// call, and dropping a call whose unit runs waits for the unit.
pub fn spawn_answer<W>(runtime: &Handle, work: W) -> Answer
where
    W: Future<Output = CallResult> + Send + 'static,
{
    let (answer, responder) = Answer::channel();
    let Responder { result, mut cancel } = responder;
    runtime.spawn(async move {
        let mut work = Box::pin(work);
        tokio::select! {
            biased;
            out = &mut work => {
                let _ = result.send(out);
            }
            _ = &mut cancel => {
                drop(tokio::task::spawn_blocking(move || drop(work)));
            }
        }
    });
    answer
}

/// A model call that owns its input slot; `ready` is the event recorded after the input's writes.
pub struct OwnedCall {
    /// The model's name.
    pub model: String,
    /// The input tensor.
    pub input: InputSpec,
    /// The arena slot the input was written into.
    pub slot: InputSlot,
    /// The outputs to return.
    pub outputs: &'static [&'static str],
    /// How the call is queued.
    pub turn: CallTurn,
    /// The writer's event.
    pub ready: Arc<Event>,
}

/// The models as the video submits them.
pub trait VideoCalls: Send + Sync + 'static {
    /// Spawns the call on `runtime`; its answer comes back through the [`Answer`]. A call the
    /// model refuses as overloaded is tried again after its hint within [`BUSY_BOUND`], each time
    /// with a hand-off of its own.
    fn submit(self: Arc<Self>, call: OwnedCall, runtime: &Handle) -> Answer;

    /// The lowest score a compact read of the face detector `model` may drop, when it is loaded
    /// with one; `None` (the default) reads every anchor.
    fn detector_floor(&self, _model: &str) -> Option<f32> {
        None
    }
}

/// The pause before an overloaded call is tried again, `since` its first try: its hint, at least
/// [`POLL`], when the retry still starts within `busy`; `None` for any other result, or once the
/// bound would pass (the overload then stands, and the run ends busy).
#[must_use]
pub fn overload_pause(result: &CallResult, since: Instant, busy: Duration) -> Option<Duration> {
    match result {
        Err(CallError::Overload { retry_after, .. }) => {
            let pause = (*retry_after).max(POLL);
            (since.elapsed() + pause < busy).then_some(pause)
        }
        _ => None,
    }
}

/// Complete when every gate is: the slot of a call tried more than once waits for every try's
/// hand-off.
struct AllOf(Vec<Arc<dyn Gate>>);

impl Gate for AllOf {
    fn is_complete(&self) -> bool {
        self.0.iter().all(|g| g.is_complete())
    }
}

impl<D> VideoCalls for InProcess<D>
where
    D: gpu_runtime::DeviceBackend,
    D::Buffer: Sync,
{
    fn detector_floor(&self, model: &str) -> Option<f32> {
        Self::detector_floor(self, model)
    }

    fn submit(self: Arc<Self>, call: OwnedCall, runtime: &Handle) -> Answer {
        spawn_answer(runtime, async move {
            let mut call = call;
            let since = Instant::now();
            let mut gates: Vec<Arc<dyn Gate>> = Vec::new();
            loop {
                // a fresh hand-off per try: a hand-off records one read; the slot goes back
                // behind every try's however the call ends, cancelled included
                let handoff = Handoff::of(Arc::clone(&call.ready));
                gates.push(handoff.slot_gate());
                call.slot.release_after(Arc::new(AllOf(gates.clone())));
                let inputs = [InputTensor {
                    name: call.input.name,
                    datatype: InputSpec::DATATYPE,
                    shape: &call.input.shape,
                    slice: &call.slot,
                    body: None,
                }];
                let result = self
                    .infer_after(
                        InferCall {
                            model: &call.model,
                            inputs: &inputs,
                            outputs: call.outputs,
                            deadline: tokio::time::Instant::now() + CALL_TIMEOUT,
                            turn: call.turn,
                            suppression: CallSuppression::NONE,
                        },
                        Some(handoff),
                    )
                    .await;
                match overload_pause(&result, since, BUSY_BOUND) {
                    Some(pause) => tokio::time::sleep(pause).await,
                    None => return result,
                }
            }
        })
    }
}

/// Every answer of a set of calls waited for together within `bound`, looking at `halt` every
/// [`POLL`]: one host wait, the outputs in the calls' order.
///
/// # Errors
///
/// [`StageError::Halted`] once the run halts; else the first call's error in call order as a
/// fault (no answer within `bound` is one).
pub fn wait_answers(
    answers: Vec<Answer>,
    bound: Duration,
    halt: &Halt,
) -> Result<Vec<Vec<OutputTensor>>, StageError> {
    let deadline = Instant::now() + bound;
    answers
        .iter()
        .map(|answer| answer.wait_polled(deadline, halt))
        .collect()
}

/// The calls of one detector frame and what settling them needs.
#[derive(Debug, Default)]
pub struct Answers {
    /// The object detector's call, on a frame it runs on.
    pub objects: Option<(Answer, detect::Canvas)>,
    /// The face detector's calls, on a frame it runs on.
    pub faces: Option<(Vec<Answer>, Vec<faces::DetCall>)>,
}

/// The outputs of a detector frame's calls.
#[derive(Debug, Default)]
pub struct Answered {
    /// The object detector's outputs and its letterbox.
    pub objects: Option<(Vec<OutputTensor>, detect::Canvas)>,
    /// Each face call's outputs, and the calls.
    pub faces: Option<(Vec<Vec<OutputTensor>>, Vec<faces::DetCall>)>,
}

impl Answers {
    /// Every answer of the frame, waited for together within `bound`, looking at `halt` every
    /// [`POLL`]: one host wait.
    ///
    /// # Errors
    ///
    /// [`StageError::Halted`] once the run halts; else the first call's error in call order as a
    /// fault (no answer within `bound` is one).
    pub fn wait_all(self, bound: Duration, halt: &Halt) -> Result<Answered, StageError> {
        let deadline = Instant::now() + bound;
        let wait = |answer: &Answer| answer.wait_polled(deadline, halt);
        let objects = match self.objects {
            Some((answer, canvas)) => Some((wait(&answer)?, canvas)),
            None => None,
        };
        let faces = match self.faces {
            Some((answers, calls)) => Some((
                answers.iter().map(wait).collect::<Result<Vec<_>, _>>()?,
                calls,
            )),
            None => None,
        };
        Ok(Answered { objects, faces })
    }
}

#[cfg(test)]
mod tests;
