//! The gRPC side: masks of one picture for the engine (`op.segment.v1`, plan 39 section D2).
//!
//! A thin adapter over the [`Segmenter`]: a call is one mask job on the model thread, in the queue of its
//! priority, and waiting for it holds no thread. When the caller goes away or its deadline
//! (`grpc-timeout`) passes, tonic drops the call, and with it the job's pending answer, so a job that has
//! not started leaves its queue.
//!
//! A model loaded on demand is waited for at most 10 s: the call then ends `FAILED_PRECONDITION`, as one
//! whose load was refused for memory does, and the load goes on.
//!
//! No log line and no status holds a word, a point or a box: the model's own error texts can hold them,
//! so they are dropped here.

use std::sync::Arc;
use std::time::Duration;

use op_segment::{
    FoundMask, MaskJob, MaskOutcome, MaskPrompt, Priority, PromptSpec, SegmentError, Segmenter,
    Shape, Status,
};
use op_segment_proto::v1::prompt::Kind;
use op_segment_proto::v1::prompt_answer::Outcome;
use op_segment_proto::v1::prompt_error::Reason;
use op_segment_proto::v1::segmenter_server::{Segmenter as Rpc, SegmenterServer};
use op_segment_proto::v1::{
    Bounds, Candidate, Candidates, LoadReply, LoadRequest, MaskRuns, MasksReply, MasksRequest,
    Point, Priority as AskedPriority, PromptAnswer, PromptError, Residency, StateReply,
    StateRequest, UnloadReply, UnloadRequest,
};
use op_segment_proto::{MAX_REPLY_BYTES, MAX_REQUEST_BYTES};
use tonic::{Request, Response};

use crate::wait;

/// The model's name on both ports.
pub const MODEL: &str = "sam3";
const MODEL_FAILED: &str = "the model failed on this picture";
const NOT_LOADED: &str = "the model is not loaded yet";
/// The longest a call for masks waits for a load (plan 39 section D3).
pub const LOAD_WAIT: Duration = Duration::from_secs(10);

/// `op.segment.v1.Segmenter` over the model.
pub struct MaskService {
    segmenter: Arc<dyn Segmenter>,
}

impl MaskService {
    /// The service over `segmenter`.
    #[must_use]
    pub fn new(segmenter: Arc<dyn Segmenter>) -> Self {
        Self { segmenter }
    }

    /// The service, with the message limits of the contract.
    pub fn server(segmenter: Arc<dyn Segmenter>) -> SegmenterServer<Self> {
        SegmenterServer::new(Self::new(segmenter))
            .max_decoding_message_size(MAX_REQUEST_BYTES)
            .max_encoding_message_size(MAX_REPLY_BYTES)
    }
}

#[tonic::async_trait]
impl Rpc for MaskService {
    async fn state(
        &self,
        request: Request<StateRequest>,
    ) -> Result<Response<StateReply>, tonic::Status> {
        let asked = request.into_inner();
        self.segmenter.polled(asked.leases, asked.load_refused);
        let (residency, reason) = match self.segmenter.status() {
            Status::Loading => (Residency::Loading, String::new()),
            Status::Ready => (Residency::Ready, String::new()),
            Status::Idle | Status::WaitingForMemory => (Residency::Idle, String::new()),
            Status::NotReady(reason) => (Residency::Failed, reason),
        };
        let card = self.segmenter.card();
        Ok(Response::new(StateReply {
            model: MODEL.into(),
            residency: residency.into(),
            reason,
            busy: self.segmenter.busy(),
            load_wanted: self.segmenter.load_wanted(),
            need_bytes: card.need_bytes,
            gpu_uuid: card.uuid,
            on_demand: self.segmenter.on_demand(),
        }))
    }

    async fn load(&self, _: Request<LoadRequest>) -> Result<Response<LoadReply>, tonic::Status> {
        self.segmenter.load();
        Ok(Response::new(LoadReply {}))
    }

    async fn unload(
        &self,
        _: Request<UnloadRequest>,
    ) -> Result<Response<UnloadReply>, tonic::Status> {
        // a model thread that is gone holds nothing it could still give back
        let unloaded = self.segmenter.unload().await.unwrap_or(false);
        Ok(Response::new(UnloadReply { unloaded }))
    }

    async fn masks(
        &self,
        request: Request<MasksRequest>,
    ) -> Result<Response<MasksReply>, tonic::Status> {
        let request = request.into_inner();
        let priority = match request.priority() {
            AskedPriority::First => Priority::First,
            AskedPriority::Second | AskedPriority::Unspecified => Priority::Second,
        };
        let job = job(request)?;
        // before the job takes a place in the model's queue
        job.check().map_err(refused)?;
        let display = job.display;
        let reply = self
            .segmenter
            .submit_masks(job, priority)
            .map_err(refused)?;
        let outcomes = wait::answered(self.segmenter.changes(), reply, LOAD_WAIT)
            .await
            .ok_or_else(|| tonic::Status::failed_precondition(NOT_LOADED))?
            .map_err(|_| refused(SegmentError::Stopped))?
            .map_err(refused)?;
        let answers = outcomes
            .into_iter()
            .enumerate()
            .map(|(index, outcome)| answer(index, outcome, display))
            .collect();
        Ok(Response::new(MasksReply { answers }))
    }
}

fn job(request: MasksRequest) -> Result<MaskJob, tonic::Status> {
    let points =
        |points: Vec<Point>| -> Vec<[f32; 2]> { points.into_iter().map(|p| [p.x, p.y]).collect() };
    let prompts = request
        .prompts
        .into_iter()
        .enumerate()
        .map(|(index, prompt)| match prompt.kind {
            Some(Kind::Words(words)) => Ok(MaskPrompt::Words(PromptSpec {
                text: words.text,
                min_score: words.score_min,
                max_candidates: words.max_candidates as usize,
            })),
            Some(Kind::Shape(shape)) => Ok(MaskPrompt::Shape(Shape {
                include: points(shape.include),
                exclude: points(shape.exclude),
            })),
            None => Err(tonic::Status::invalid_argument(format!(
                "prompt {index}: neither words nor a shape"
            ))),
        })
        .collect::<Result<_, _>>()?;
    Ok(MaskJob {
        square: request.square,
        display: (request.display_width_px, request.display_height_px),
        prompts,
        want_runs: request.want_runs,
        want_outline: request.want_outlines,
    })
}

/// The status of a call that failed whole.
fn refused(error: SegmentError) -> tonic::Status {
    match error {
        SegmentError::NotReady(_) | SegmentError::Stopped => {
            tonic::Status::unavailable(error.to_string())
        }
        SegmentError::QueueFull => tonic::Status::resource_exhausted(error.to_string()),
        SegmentError::WaitingForMemory => tonic::Status::failed_precondition(error.to_string()),
        SegmentError::BadPrompt(_) => tonic::Status::invalid_argument(error.to_string()),
        SegmentError::BadImage(_) | SegmentError::TooManyRuns | SegmentError::Model(_) => {
            tracing::error!("the model failed on a call for masks");
            tonic::Status::internal(MODEL_FAILED)
        }
    }
}

fn answer(index: usize, outcome: MaskOutcome, display: (u32, u32)) -> PromptAnswer {
    let outcome = match outcome {
        Ok(found) => Outcome::Found(Candidates {
            candidates: found.into_iter().map(|f| candidate(f, display)).collect(),
        }),
        Err(error) => {
            let (reason, message) = if matches!(error, SegmentError::TooManyRuns) {
                (Reason::TooManyRuns, error.to_string())
            } else {
                tracing::error!(prompt = index, "the model failed on a prompt");
                (Reason::ModelFailed, MODEL_FAILED.to_owned())
            };
            Outcome::Error(PromptError {
                reason: reason.into(),
                message,
            })
        }
    };
    PromptAnswer {
        outcome: Some(outcome),
    }
}

fn candidate(found: FoundMask, (width_px, height_px): (u32, u32)) -> Candidate {
    let [x1, y1, x2, y2] = found.bbox_norm.map(|v| v as f32);
    Candidate {
        r#box: Some(Bounds { x1, y1, x2, y2 }),
        score: found.score,
        mask: found.runs.map(|runs| MaskRuns {
            height_px,
            width_px,
            runs,
        }),
        outline_xy: found
            .outline
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .map(|v| v as f32)
            .collect(),
    }
}
