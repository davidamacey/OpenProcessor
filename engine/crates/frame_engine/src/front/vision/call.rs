//! One call on one picture, whatever tasks it asks for: the checks in the contract's order, the cap,
//! the models, then one photo through the pipeline with the caller's turn and deadline. What
//! `ModelInfer` does for the product's own photos is done here by the same parts.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpu_frame::CallTurn;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{AnalyzeRequest, AnalyzeResponse, Task};
use op_vision_server::clients::Caller;
use op_vision_server::refusal::Refusal;

use super::map::photo_refusal;
use super::{Vision, answer, models, source, tasks};
use crate::admission::{InFlightPermit, LIMIT_RETRY_AFTER, RequestClock};
use crate::front::{CancelUnlessDone, State, door};
use crate::pipeline::{ImageInput, Photo, PhotoAnswer, Pipeline, PipelineError, RequestState};

/// A call as every one-image method hands it over.
pub(super) struct Call {
    pub(super) caller: Caller,
    pub(super) arrived: Instant,
    /// How long the engine works on it, from its arrival.
    pub(super) budget: Duration,
    /// The task of a one-task method; `None` for `Analyze`.
    pub(super) one: Option<Task>,
    pub(super) request: AnalyzeRequest,
}

/// The answer of `call`.
///
/// # Errors
///
/// The first reason not to answer.
pub(super) async fn answer<P: Pipeline>(
    state: &State<P>,
    vision: &Vision,
    call: Call,
) -> Result<AnalyzeResponse, Refusal> {
    let (arrived, budget, turn) = (call.arrived, call.budget, door::turn_of(&call.caller));
    let work = |request| work(state, vision, call, request);
    timed(state, arrived, budget, turn, work).await
}

/// `work` under the deadline and the turn of one call. A caller that goes away drops this future,
/// and what the call runs is cancelled as a photo of the product is.
///
/// # Errors
///
/// What `work` says, or [`Reason::Deadline`] when it did not end in time.
pub(super) async fn timed<P: Pipeline, T, F: Future<Output = Result<T, Refusal>>>(
    state: &State<P>,
    arrived: Instant,
    budget: Duration,
    turn: CallTurn,
    work: impl FnOnce(Arc<RequestState>) -> F,
) -> Result<T, Refusal> {
    let clock = RequestClock::start(arrived, budget.as_secs_f64());
    let request = Arc::new(RequestState::new(clock).with_turn(turn));
    let mut guard = CancelUnlessDone {
        request: Arc::clone(&request),
        done: false,
    };
    let deadline = tokio::time::Instant::from_std(clock.deadline);
    let worked = tokio::time::timeout_at(deadline, work(Arc::clone(&request))).await;
    let out_of_time = || {
        let stage = request.stage();
        state.metrics.count_deadline(stage);
        Err(Refusal::new(Reason::Deadline).fact("stage", stage))
    };
    match worked {
        // what ran under the call's time ended it there itself, a moment before this did
        Ok(Err(refusal)) if refusal.reason() == Reason::Deadline => out_of_time(),
        Ok(answered) => {
            guard.done = answered.is_ok();
            answered
        }
        Err(_elapsed) => out_of_time(),
    }
}

async fn work<P: Pipeline>(
    state: &State<P>,
    vision: &Vision,
    call: Call,
    shared: Arc<RequestState>,
) -> Result<AnalyzeResponse, Refusal> {
    let Call {
        caller,
        one,
        mut request,
        ..
    } = call;
    tasks::check(&request, one)?;
    let image = source::of(request.image.take(), &caller, &*state.pipeline)?;
    awake(state)?;
    let client_ref = std::mem::take(&mut request.client_ref);
    let (named, wanted) = tasks::names(vision, &request, one)?;
    let found = models::find(vision.model_dir.as_ref(), state.repository.as_ref(), wanted).await;
    let mut asked = tasks::resolve(vision, request, one, (&named, &found))?;
    let mut photo = None;
    if asked.any() {
        // the wait for a load holds no place in flight: a photo whose models serve must not queue behind it
        let until = models::wait_until(tokio::time::Instant::from_std(shared.clock.deadline));
        let missed = models::ready(state.repository.as_ref(), asked.needed(), until).await;
        for (model, miss) in missed {
            asked.without(&model, miss);
        }
        photo = run(state, &asked, image, &shared).await?;
    }
    let floors = vision.templates.text_floors;
    answer::respond(asked, photo.as_ref(), client_ref, one.is_some(), floors)
}

/// The photo of `asked` through the pipeline, in a place in flight that is given back before the
/// answer is built; `None` when no task is left.
///
/// # Errors
///
/// A full engine, a photo that could not be read, or a failed pipeline.
pub(super) async fn run<P: Pipeline>(
    state: &State<P>,
    asked: &tasks::Asked,
    image: ImageInput,
    shared: &Arc<RequestState>,
) -> Result<Option<PhotoAnswer>, Refusal> {
    let (work, boxes) = asked.work();
    let Some(plan) = work.plan() else {
        return Ok(None);
    };
    let permit = admit(state, shared)?;
    let photo = Photo {
        image,
        plan,
        boxes,
        derived: None,
        request: Arc::clone(shared),
    };
    let processed = state.pipeline.process(photo).await;
    drop(permit);
    let answer = processed.map_err(|failure| refused(state, &failure))?;
    match photo_refusal(&answer.status) {
        None => Ok(Some(answer)),
        Some(reason) => Err(Refusal::new(reason).field("image")),
    }
}

/// Whether the engine takes work now.
pub(super) fn awake<P: Pipeline>(state: &State<P>) -> Result<(), Refusal> {
    if state.ready() {
        return Ok(());
    }
    let draining = state.draining.load(std::sync::atomic::Ordering::Acquire);
    Err(Refusal::new(if draining {
        Reason::EngineDraining
    } else if state.pipeline.lost() {
        Reason::EngineRestarting
    } else {
        Reason::EngineNotReady
    }))
}

/// One of the engine's photos in flight, under the same cap as the product's.
pub(super) fn admit<P: Pipeline>(
    state: &State<P>,
    shared: &RequestState,
) -> Result<InFlightPermit, Refusal> {
    state.cap.try_admit(shared.turn().class).map_err(|_| {
        state.metrics.count_overload("in_flight");
        Refusal::new(Reason::QueueFull).retry_after(LIMIT_RETRY_AFTER)
    })
}

/// What a failed call of the pipeline means to a caller of the task layer. The engine's own words
/// go to the log.
pub(super) fn refused<P: Pipeline>(state: &State<P>, failure: &PipelineError) -> Refusal {
    match failure {
        PipelineError::Overload(overload) => {
            state.metrics.count_overload(&overload.cause);
            let reason = match overload.cause.as_str() {
                "in_flight" | "model" => Reason::QueueFull,
                _ => Reason::MemoryBudget,
            };
            Refusal::new(reason).retry_after(overload.retry_after)
        }
        PipelineError::ModelServerUnavailable(why) => {
            tracing::warn!("a model did not answer: {why}");
            Refusal::new(Reason::EngineNotReady)
        }
        PipelineError::ContextLost(why) => {
            tracing::error!("frame engine restarting: {why}");
            Refusal::new(Reason::EngineRestarting)
        }
        PipelineError::Engine(why) => {
            tracing::error!("a call of the task layer failed: {why}");
            Refusal::new(Reason::EngineFault)
        }
    }
}
