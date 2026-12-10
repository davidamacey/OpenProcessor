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

use gpu_frame::{CallError, CallTurn, Event, InferCall, InputSlot, InputTensor, OutputTensor};
use tokio::runtime::Handle;
use tokio::sync::oneshot;

use super::proto::Refusal;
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
    /// Spawns the call on `runtime`; its answer comes back through the [`Answer`].
    fn submit(self: Arc<Self>, call: OwnedCall, runtime: &Handle) -> Answer;
}

impl<D> VideoCalls for InProcess<D>
where
    D: gpu_runtime::DeviceBackend,
    D::Buffer: Sync,
{
    fn submit(self: Arc<Self>, call: OwnedCall, runtime: &Handle) -> Answer {
        spawn_answer(runtime, async move {
            let mut call = call;
            let handoff = Handoff::of(Arc::clone(&call.ready));
            // the slot goes back behind the hand-off however the call ends, cancelled included
            call.slot.release_after(handoff.slot_gate());
            let inputs = [InputTensor {
                name: call.input.name,
                datatype: InputSpec::DATATYPE,
                shape: &call.input.shape,
                slice: &call.slot,
                body: None,
            }];
            self.infer_after(
                InferCall {
                    model: &call.model,
                    inputs: &inputs,
                    outputs: call.outputs,
                    deadline: tokio::time::Instant::now() + CALL_TIMEOUT,
                    turn: call.turn,
                },
                Some(handoff),
            )
            .await
        })
    }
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
    /// Every answer of the frame, waited for together within `bound`: one host wait.
    ///
    /// # Errors
    ///
    /// The first call's error in call order; [`CallError::Deadline`] past `bound`.
    pub fn wait_all(self, bound: Duration) -> Result<Answered, CallError> {
        let deadline = Instant::now() + bound;
        let objects = match self.objects {
            Some((answer, canvas)) => Some((answer.wait_until(deadline)?, canvas)),
            None => None,
        };
        let faces = match self.faces {
            Some((answers, calls)) => Some((
                answers
                    .iter()
                    .map(|a| a.wait_until(deadline))
                    .collect::<Result<Vec<_>, _>>()?,
                calls,
            )),
            None => None,
        };
        Ok(Answered { objects, faces })
    }
}

#[cfg(test)]
mod tests;
