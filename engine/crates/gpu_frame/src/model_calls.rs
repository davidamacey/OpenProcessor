//! The model call, behind one interface (plan 17 sections 1.5 and 2.0): inputs are slots of the
//! input arena, the answer is the named output tensors or a typed error. The engine's in-process
//! runtime is the filling (`frame_engine::models`, v0.8.0 plan section 6.1).
//!
//! A call's future owns nothing but borrows: the slices it reads stay with the caller, who
//! releases them only after the future completed or was dropped (dropping it cancels the call).

use std::fmt;
use std::future::Future;
use std::time::Duration;

use bytes::Bytes;
use tokio::time::Instant;

use crate::input_arena::InputSlot;

/// One input tensor read from an arena slot.
#[derive(Debug)]
pub struct InputTensor<'a> {
    /// The input's name in the model's configuration.
    pub name: &'a str,
    /// The KServe datatype (`UINT8`, `FP32`, ...).
    pub datatype: &'a str,
    /// The shape, batch first.
    pub shape: &'a [i64],
    /// The arena bytes read as this input; the slot stays borrowed for the call.
    pub slice: &'a InputSlot,
    /// The same bytes on the host when the caller holds them (a tensor call's request bytes), for
    /// a model that reads its input on the host (the text towers' token ids); `None` otherwise.
    pub body: Option<&'a Bytes>,
}

/// How urgent a call is, highest first: the classes of the shared service's contract. An enum of this
/// crate's own, because it may not depend on the scheduler; the filling maps it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TurnClass {
    /// A live source that drops what comes late (a camera).
    Live,
    /// A person waits for the answer.
    Interactive,
    /// Work nobody waits for by the second: what every photo being ingested is.
    #[default]
    Bulk,
    /// Reprocessing, behind everything else.
    Backfill,
}

impl TurnClass {
    /// Whether work of this class lets the waiting work of a person or of a live source pass it.
    #[must_use]
    pub const fn gives_way(self) -> bool {
        match self {
            Self::Live | Self::Interactive => false,
            Self::Bulk | Self::Backfill => true,
        }
    }
}

/// How a call asks to be queued: who it belongs to, how urgent it is and how long it may wait for
/// company. The filling turns it into its scheduler's terms, so the interface stays free of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CallTurn {
    /// The round-robin key of the call's owner: calls of different owners take turns in the model's
    /// queue. `None` is the filling's default owner, which every photo shares.
    pub owner: Option<[u8; 16]>,
    /// The class the call waits in, ahead of or behind the calls of other classes.
    pub class: TurnClass,
    /// How long the call may wait for a preferred batch to fill, from its submission; `None` is the
    /// model's configured delay. A caller that has nothing to gain from waiting passes zero.
    pub delay: Option<Duration>,
}

/// What a call asks a detector's suppression to use in place of the model's own: any of the score
/// floor, the overlap threshold, the class rule and the row limit. `None` is the model's own value,
/// so a call that asks for nothing is [`Self::NONE`]. A model with no suppression of its own (an
/// end-to-end head) takes only `conf` and `max_det` and refuses the other two.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CallSuppression {
    /// Rows score strictly above this, 0 to 1.
    pub conf: Option<f32>,
    /// A box is dropped when a better one overlaps it above this, 0 to 1.
    pub iou: Option<f32>,
    /// `true`: classes share one set of boxes; `false`: each class suppresses alone.
    pub agnostic: Option<bool>,
    /// Rows kept at most.
    pub max_det: Option<u32>,
}

impl CallSuppression {
    /// Asks for nothing: every value the model's own.
    pub const NONE: Self = Self {
        conf: None,
        iou: None,
        agnostic: None,
        max_det: None,
    };
}

/// One model call.
#[derive(Debug)]
pub struct InferCall<'a> {
    /// The model's name in the repository.
    pub model: &'a str,
    /// The input tensors, in the model's input order.
    pub inputs: &'a [InputTensor<'a>],
    /// The outputs to return, in this order.
    pub outputs: &'a [&'a str],
    /// The photo's request deadline: a queued call waits until then at most, and a running one for
    /// the filling's per-call timeout or until then, whichever is sooner.
    pub deadline: Instant,
    /// How the call is queued ([`CallTurn::default`] for the filling's own choice).
    pub turn: CallTurn,
    /// The suppression the call asks a detector for ([`CallSuppression::NONE`] for the model's own).
    pub suppression: CallSuppression,
}

/// One output tensor: its raw little-endian bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputTensor {
    /// The output's name in the model's configuration.
    pub name: String,
    /// The KServe datatype (`UINT8`, `FP32`, ...).
    pub datatype: String,
    /// The shape, batch first.
    pub shape: Vec<i64>,
    /// The raw little-endian tensor bytes, `shape` times the datatype's size.
    pub data: Bytes,
}

/// Why a call gave no outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallError {
    /// The model is not loaded or its runner is gone: retryable.
    Unavailable(String),
    /// No answer within the call's bound.
    Deadline,
    /// The model refused the call: the branch fails.
    Model {
        /// The error code.
        code: String,
        /// The error message.
        message: String,
    },
    /// The model's queue is full or the card is out of memory for the call: the engine is busy,
    /// not broken, and the call may be retried after the hint (`RESOURCE_EXHAUSTED`).
    Overload {
        /// When a retry may succeed.
        retry_after: Duration,
        /// What was full, for the answer's text.
        detail: String,
    },
}

impl CallError {
    /// Whether the engine may be failing, so readiness should be probed now (a deadline or an
    /// unavailable model is evidence about that call only; the probe decides).
    pub fn suspects_server(&self) -> bool {
        matches!(self, Self::Unavailable(_) | Self::Deadline)
    }
}

impl fmt::Display for CallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "model server unavailable: {m}"),
            Self::Deadline => write!(f, "no answer within the call's deadline"),
            Self::Model { code, message } => write!(f, "model error {code}: {message}"),
            Self::Overload {
                retry_after,
                detail,
            } => write!(
                f,
                "model overloaded: {detail} (retry after {} ms)",
                retry_after.as_millis()
            ),
        }
    }
}

impl std::error::Error for CallError {}

/// The model call interface.
pub trait ModelCalls: Send + Sync {
    /// Run one call; dropping the future cancels it.
    fn infer<'a>(
        &'a self,
        call: InferCall<'a>,
    ) -> impl Future<Output = Result<Vec<OutputTensor>, CallError>> + Send + 'a;
}

/// The bound of one running call: the per-call timeout or what is left of the request, whichever
/// is sooner; `None` once the request deadline passed (plan 17 section 2.2, "Model calls").
pub fn call_timeout(
    per_call: Duration,
    request_deadline: Instant,
    now: Instant,
) -> Option<Duration> {
    let left = request_deadline.checked_duration_since(now)?;
    if left.is_zero() {
        return None;
    }
    Some(per_call.min(left))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_call_bound_is_the_sooner_of_its_timeout_and_the_request() {
        let now = Instant::now();
        let s = Duration::from_secs;
        assert_eq!(call_timeout(s(10), now + s(60), now), Some(s(10)));
        assert_eq!(call_timeout(s(10), now + s(3), now), Some(s(3)));
        assert_eq!(call_timeout(s(10), now, now), None, "nothing left");
        assert_eq!(call_timeout(s(10), now, now + s(1)), None, "already past");
    }

    #[test]
    fn only_an_unavailable_model_or_a_deadline_asks_for_a_probe() {
        assert!(CallError::Deadline.suspects_server());
        assert!(CallError::Unavailable("reset".into()).suspects_server());
        assert!(
            !CallError::Model {
                code: "InvalidArgument".into(),
                message: "bad shape".into()
            }
            .suspects_server()
        );
        let busy = CallError::Overload {
            retry_after: Duration::from_millis(40),
            detail: "queue full".into(),
        };
        assert!(!busy.suspects_server(), "a busy model is not a gone one");
        assert_eq!(
            busy.to_string(),
            "model overloaded: queue full (retry after 40 ms)"
        );
    }

    /// A filling without a card, standing in for the runtime in engine tests.
    struct Echo;

    impl ModelCalls for Echo {
        async fn infer<'a>(&'a self, call: InferCall<'a>) -> Result<Vec<OutputTensor>, CallError> {
            let left = call_timeout(Duration::from_secs(1), call.deadline, Instant::now())
                .ok_or(CallError::Deadline)?;
            tokio::time::sleep(Duration::from_millis(500)).await;
            if left < Duration::from_millis(500) {
                return Err(CallError::Deadline);
            }
            Ok(call
                .outputs
                .iter()
                .map(|n| OutputTensor {
                    name: (*n).to_string(),
                    datatype: "FP32".into(),
                    shape: vec![1],
                    data: Bytes::from_static(&[0; 4]),
                })
                .collect())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_dropped_call_is_cancelled_and_a_filling_can_stand_in() {
        let echo = Echo;
        let outputs = ["a", "b"];
        let call = InferCall {
            model: "m",
            inputs: &[],
            outputs: &outputs,
            deadline: Instant::now() + Duration::from_secs(5),
            turn: CallTurn::default(),
            suppression: CallSuppression::NONE,
        };
        let got = echo.infer(call).await.unwrap();
        assert_eq!(
            got.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        let call = InferCall {
            model: "m",
            inputs: &[],
            outputs: &outputs,
            deadline: Instant::now() + Duration::from_secs(5),
            turn: CallTurn::default(),
            suppression: CallSuppression::NONE,
        };
        let raced = tokio::time::timeout(Duration::from_millis(100), echo.infer(call)).await;
        assert!(
            raced.is_err(),
            "the caller gave up first; dropping the future ends the call"
        );
        let call = InferCall {
            model: "m",
            inputs: &[],
            outputs: &outputs,
            deadline: Instant::now() + Duration::from_millis(200),
            turn: CallTurn::default(),
            suppression: CallSuppression::NONE,
        };
        assert_eq!(echo.infer(call).await, Err(CallError::Deadline));
    }
}
