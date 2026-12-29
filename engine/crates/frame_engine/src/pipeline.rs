//! The seam between the front and what makes the answers: a [`Pipeline`] takes one admitted
//! photo and returns its tensors. `stub` answers without CUDA (the contract test's subject); the
//! real pipeline (decode lanes, kernels, model calls through `gpu_frame`) is the other one.
//! Everything the front owns, and nothing else, is on this side of the trait: the statuses of
//! protocol version 1, the response tensors and the check order.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bytes::Bytes;
use gpu_frame::{
    CallError, CallSuppression, CallTurn, CancelToken, InferCall, InputTensor, OutputTensor,
};
use tokio::sync::Notify;

use crate::admission::{Overload, RequestClock};
use crate::branches::plates::PlatesAnswer;
use crate::branches::square::{self, Square};
use crate::photo::derived_files::DerivedRequest;
use crate::repository::ModelRepository;
use crate::wire::EnginePlan;
use crate::wire::branch_status::BranchState;
pub use crate::wire::request::ImageInput;
use crate::wire::request::RequestError;
use op_local_file::FileRef;

/// One output tensor with its datatype; `shape` is the response's (`-1` never appears).
#[derive(Debug, Clone, PartialEq)]
pub enum Tensor {
    /// BOOL tensor.
    Bool {
        /// Dimensions as the response states them.
        shape: Vec<i64>,
        /// Elements in row-major order, as many as the shape's product.
        data: Vec<bool>,
    },
    /// INT32 tensor.
    Int32 {
        /// Dimensions as the response states them.
        shape: Vec<i64>,
        /// Elements in row-major order, as many as the shape's product.
        data: Vec<i32>,
    },
    /// INT64 tensor.
    Int64 {
        /// Dimensions as the response states them.
        shape: Vec<i64>,
        /// Elements in row-major order, as many as the shape's product.
        data: Vec<i64>,
    },
    /// FP32 tensor.
    Fp32 {
        /// Dimensions as the response states them.
        shape: Vec<i64>,
        /// Elements in row-major order, as many as the shape's product.
        data: Vec<f32>,
    },
    /// FP64 tensor.
    Fp64 {
        /// Dimensions as the response states them.
        shape: Vec<i64>,
        /// Elements in row-major order, as many as the shape's product.
        data: Vec<f64>,
    },
    /// BYTES, one element per entry (`crop_jpegs`, `ocr_texts`); the shape is `[len]`.
    Bytes(Vec<Bytes>),
}

impl Tensor {
    /// The KServe datatype name.
    pub fn datatype(&self) -> &'static str {
        match self {
            Self::Bool { .. } => "BOOL",
            Self::Int32 { .. } => "INT32",
            Self::Int64 { .. } => "INT64",
            Self::Fp32 { .. } => "FP32",
            Self::Fp64 { .. } => "FP64",
            Self::Bytes(_) => "BYTES",
        }
    }
}

/// The photo's own failure, mapped to a gRPC status by the front.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineError {
    /// Budget, region or colour-table wait ran out: `RESOURCE_EXHAUSTED`, retried by the API.
    Overload(Overload),
    /// The model server did not answer: `UNAVAILABLE`.
    ModelServerUnavailable(String),
    /// The CUDA context is lost: `UNAVAILABLE`, and the process exits for a restart.
    ContextLost(String),
    /// Anything else: `INTERNAL`, details starting with the engine's error prefix.
    Engine(String),
}

/// One input of a tensor call, as the request carried it: the raw little-endian bytes of the
/// tensor, a slice of the request message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTensor {
    /// The input's name in the model's configuration.
    pub name: String,
    /// The KServe datatype (`INT64`, ...).
    pub datatype: String,
    /// The shape, batch first.
    pub shape: Vec<i64>,
    /// The elements, row-major, as many bytes as the shape and datatype call for.
    pub data: Bytes,
}

/// One call of a tensor model (a text tower), already checked against the contract's table.
#[derive(Debug)]
pub struct TensorCall {
    /// The model's name.
    pub model: String,
    /// The inputs in the model's order.
    pub inputs: Vec<HostTensor>,
    /// The outputs to answer, in this order.
    pub outputs: Vec<String>,
    /// When the request must be answered by.
    pub deadline: tokio::time::Instant,
    /// Whose call it is and how urgent.
    pub turn: CallTurn,
}

impl TensorCall {
    /// This call as the models take it, its `inputs` already in slots, asking for `outputs`.
    pub fn as_infer<'a>(
        &'a self,
        inputs: &'a [InputTensor<'a>],
        outputs: &'a [&'a str],
    ) -> InferCall<'a> {
        InferCall {
            model: &self.model,
            inputs,
            outputs,
            deadline: self.deadline,
            turn: self.turn,
            suppression: CallSuppression::NONE,
        }
    }
}

/// What a failed model call means to the caller of `model`: a busy model is an overload (retried
/// after the queue's own hint), a gone server or an unknown model `UNAVAILABLE`, a refusal by the model an engine error.
pub fn call_failure(model: &str, error: CallError) -> PipelineError {
    match error {
        CallError::Overload { retry_after, .. } => PipelineError::Overload(Overload {
            cause: "model".into(),
            detail: format!("{model}: {error}"),
            retry_after,
        }),
        CallError::Model { code, message } if code != "NotFound" => {
            PipelineError::Engine(format!("{model}: model error {code}: {message}"))
        }
        other => PipelineError::ModelServerUnavailable(format!("{model}: {other}")),
    }
}

/// What one admitted photo is answered with.
#[derive(Debug)]
pub struct PhotoAnswer {
    /// `ok` or one of the contract's photo statuses.
    pub status: String,
    /// `gpu`, `cpu_<reason>` or `none`.
    pub decode_route: String,
    /// One entry per reported branch.
    pub branches: BTreeMap<String, BranchState>,
    /// The tensors of the plan, in the order they are answered.
    pub outputs: Vec<(String, Tensor)>,
    /// The number plates, where the plan asks for them; no answer of the tensor route carries them.
    pub plates: Option<PlatesAnswer>,
    /// The whole picture as a square of pixels, where the plan asks for it; no answer of the tensor
    /// route carries it.
    pub square: Option<Square>,
}

/// Why a photo gave no square.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhotoError {
    /// The photo itself was refused: its status, one of the contract's and never `ok`.
    Refused(String),
    /// The request failed.
    Failed(PipelineError),
}

/// The state of one request that every stage reads: its deadline, whose it is and how urgent, the
/// stage it is in, and whether its caller is gone (the stream ended or the deadline passed). Each hand-off checks
/// the cancel token (`gpu_frame`'s pools check it before a job starts) and releases what the
/// photo holds instead of starting work.
#[derive(Debug)]
pub struct RequestState {
    /// The request's deadline and arrival time.
    pub clock: RequestClock,
    turn: CallTurn,
    stage: Mutex<&'static str>,
    cancelled: CancelToken,
}

impl RequestState {
    /// A state for a request with `clock`, in stage `queue`, not cancelled, of nobody in particular
    /// and in the class of an ingest ([`CallTurn::default`]).
    pub fn new(clock: RequestClock) -> Self {
        Self {
            clock,
            turn: CallTurn::default(),
            stage: Mutex::new("queue"),
            cancelled: CancelToken::new(),
        }
    }

    /// This request with whose it is and how urgent: its place at the budgets and in every model's
    /// queue.
    #[must_use]
    pub fn with_turn(mut self, turn: CallTurn) -> Self {
        self.turn = turn;
        self
    }

    /// Whose request it is and how urgent; every model call of it carries this.
    pub fn turn(&self) -> CallTurn {
        self.turn
    }

    /// The stage the request last entered (`op_frame_engine_request_deadlines` is labelled by it).
    pub fn enter(&self, stage: &'static str) {
        if let Ok(mut current) = self.stage.lock() {
            *current = stage;
        }
    }

    /// The stage the request last entered; `queue` before any.
    pub fn stage(&self) -> &'static str {
        self.stage.lock().map_or("queue", |s| *s)
    }

    /// Marks the caller gone, so queued pool jobs of the request end without running.
    pub fn cancel(&self) {
        self.cancelled.cancel();
    }

    /// Whether the caller is gone.
    pub fn cancelled(&self) -> bool {
        self.cancelled.is_cancelled()
    }

    /// The token every pool job of this request is submitted with.
    pub fn cancel_token(&self) -> &CancelToken {
        &self.cancelled
    }

    /// When the request reached the front.
    pub fn arrived(&self) -> Instant {
        self.clock.arrived
    }
}

/// One admitted photo: the encoded file (a slice of the request message, or the file to read),
/// its validated plan and the stored boxes (`Some` when the request carried `boxes`, even with no
/// rows).
#[derive(Debug)]
pub struct Photo {
    /// The encoded image file: a slice of the request message, or a file the pipeline reads.
    pub image: ImageInput,
    /// The plan the request asked for, already validated.
    pub plan: EnginePlan,
    /// Stored boxes as `x1, y1, x2, y2`; `Some` when the request carried `boxes`, even with no rows.
    pub boxes: Option<Vec<[f64; 4]>>,
    /// The derived files to write and answer the names of; `Some` when the request carried `derived`.
    pub derived: Option<DerivedRequest>,
    /// The request's deadline, stage and cancel state.
    pub request: std::sync::Arc<RequestState>,
}

/// The card a pipeline runs on, as it is now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardFacts {
    /// The product name the driver gives.
    pub name: String,
    /// The card's memory, bytes.
    pub total_bytes: u64,
    /// What the engine may lease of it, bytes.
    pub budget_bytes: u64,
    /// What its models hold of that, bytes.
    pub held_bytes: u64,
}

/// What the front calls to answer a photo and to learn whether it can take work.
pub trait Pipeline: Send + Sync + 'static {
    /// Whether the pipeline can take work: the health check has run and the context is not
    /// lost. One atomic read; never waits (the API asks before every photo).
    fn ready(&self) -> bool;

    /// Whether the CUDA context is lost: the health tick then stops the process with a failure
    /// for the restart policy.
    fn lost(&self) -> bool;

    /// Notified when a model call failed, so the health tick probes at once instead of waiting
    /// out its period (readiness follows the probe, never one failed call).
    fn wake(&self) -> &Notify;

    /// The model repository the front serves (`RepositoryIndex`, `RepositoryModelLoad`, ...); none
    /// answers those calls `UNIMPLEMENTED`.
    fn repository(&self) -> Option<Arc<dyn ModelRepository>> {
        None
    }

    /// The card the models run on; `None` without one, or when it does not answer.
    fn card(&self) -> Option<CardFacts> {
        None
    }

    /// One health probe (the context, the card's gauges), run every
    /// `OP_FRAME_ENGINE_HEALTH_SECONDS` and at once after a failed call; it refreshes what
    /// [`Pipeline::ready`] reads.
    fn check(&self) -> impl Future<Output = ()> + Send;

    /// Whether this pipeline can read `file`: the engine has a root for its key. Checked before
    /// the photo is admitted, with no disk access; the default refuses, so a pipeline that does
    /// not read by key fails closed.
    ///
    /// # Errors
    ///
    /// `root_not_configured`, as `INVALID_ARGUMENT`.
    fn check_source(&self, file: &FileRef) -> Result<(), RequestError> {
        Err(RequestError(format!(
            "root_not_configured: {} (this pipeline reads no files)",
            crate::pyfmt::repr_str(file.root().as_str())
        )))
    }

    /// Whether this pipeline can write `derived`: the engine has a store for it. Checked before
    /// the photo is admitted, with no disk access; the default refuses, so a pipeline that does
    /// not write derived files fails closed.
    ///
    /// # Errors
    ///
    /// `derived_store_missing`, as `INVALID_ARGUMENT`.
    fn check_derived(&self, _derived: &DerivedRequest) -> Result<(), RequestError> {
        Err(RequestError::missing_store())
    }

    /// Whether the tensor model `model` can be called now. The default serves none.
    fn tensor_model_ready(&self, _model: &str) -> bool {
        false
    }

    /// One call of a tensor model, its inputs already checked. The future is dropped when the
    /// request ends early. The default serves none, so a pipeline that does not fails closed.
    fn infer_tensors(
        &self,
        call: TensorCall,
    ) -> impl Future<Output = Result<Vec<OutputTensor>, PipelineError>> + Send {
        async move {
            Err(PipelineError::Engine(format!(
                "{}: this pipeline serves no tensor models",
                call.model
            )))
        }
    }

    /// The answer for one admitted photo. The future is dropped when the request ends early.
    fn process(
        &self,
        photo: Photo,
    ) -> impl Future<Output = Result<PhotoAnswer, PipelineError>> + Send;

    /// The displayed picture of `photo` as a square of pixels, for a model outside this process: one decode
    /// and nothing else. Of the photo's own plan only the longest side it takes a square of is looked at
    /// ([`square::alone`]; none for a plan that asks for no square), not its boxes or derived files; its
    /// request carries the deadline, the class and the cancel token. A pipeline that makes no square is an engine
    /// fault, never an empty picture.
    ///
    /// # Errors
    ///
    /// [`PhotoError`]: the photo was refused, or the request failed.
    fn square(&self, photo: Photo) -> impl Future<Output = Result<Square, PhotoError>> + Send {
        let asked = Photo {
            plan: square::alone(photo.plan.square.unwrap_or(u32::MAX)),
            boxes: None,
            derived: None,
            ..photo
        };
        async move {
            // boxed: the work of a photo is a large future, and this one is awaited inside a call
            let answer = Box::pin(self.process(asked)).await;
            let answer = answer.map_err(PhotoError::Failed)?;
            if answer.status != "ok" {
                return Err(PhotoError::Refused(answer.status));
            }
            answer.square.ok_or_else(|| {
                let none = "this pipeline makes no square of a photo";
                PhotoError::Failed(PipelineError::Engine(none.into()))
            })
        }
    }

    /// After the drain, at a clean stop: give back what outlives the process's photos (the GPU
    /// pipeline stops its pools and frees its card memory).
    fn close(self) -> impl Future<Output = ()> + Send
    where
        Self: Sized,
    {
        async {}
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_request_starts_in_the_queue_and_reports_the_stage_it_last_entered() {
        let state = RequestState::new(RequestClock::start(Instant::now(), 60.0));
        assert_eq!(state.stage(), "queue");
        state.enter("embed_pe_frame");
        assert_eq!(state.stage(), "embed_pe_frame");
        assert!(!state.cancelled());
        state.cancel();
        assert!(state.cancelled());
        assert_eq!(state.arrived(), state.clock.arrived);
    }

    #[test]
    fn an_overload_keeps_the_queues_hint() {
        let busy = CallError::Overload {
            retry_after: Duration::from_millis(40),
            detail: "queue full".into(),
        };
        let PipelineError::Overload(overload) = call_failure("det", busy) else {
            panic!("a busy model is an overload");
        };
        assert_eq!(overload.retry_after, Duration::from_millis(40));
        assert_eq!(overload.cause, "model");
    }

    #[test]
    fn each_tensor_names_its_kserve_datatype() {
        let tensors = [
            (
                Tensor::Bool {
                    shape: vec![1],
                    data: vec![true],
                },
                "BOOL",
            ),
            (
                Tensor::Int32 {
                    shape: vec![1],
                    data: vec![1],
                },
                "INT32",
            ),
            (
                Tensor::Int64 {
                    shape: vec![1],
                    data: vec![1],
                },
                "INT64",
            ),
            (
                Tensor::Fp32 {
                    shape: vec![1],
                    data: vec![1.0],
                },
                "FP32",
            ),
            (
                Tensor::Fp64 {
                    shape: vec![1],
                    data: vec![1.0],
                },
                "FP64",
            ),
            (Tensor::Bytes(vec![]), "BYTES"),
        ];
        for (tensor, datatype) in tensors {
            assert_eq!(tensor.datatype(), datatype);
        }
    }
}
