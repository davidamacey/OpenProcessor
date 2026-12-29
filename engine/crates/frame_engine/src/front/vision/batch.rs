//! The methods over a list of pictures: `Text`, and the pictures of `Score`. Each picture is one
//! photo of its own, run as a call on one picture runs it, with its own place in flight and its own
//! status; at most [`RUNNING`] photos of one call are in the engine at once. The models are looked up
//! and loaded once for the call, and what the call runs ends with it.

use std::sync::Arc;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{self as pb, AnalyzeRequest, AnalyzeResponse, ImageSource, Task};
use op_vision_server::clients::Caller;
use op_vision_server::refusal::{Refusal, item_status};
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::call::{awake, run};
use super::map::Floors;
use super::{Vision, answer, models, source, tasks};
use crate::front::State;
use crate::pipeline::{ImageInput, Pipeline, RequestState};

/// The most photos of one call in the engine at once: a long list takes no more of the card and of
/// the cap than four calls on one picture do.
const RUNNING: usize = 4;

/// A call of one task over a list of pictures.
pub(super) struct Pictures {
    pub(super) caller: Caller,
    pub(super) task: Task,
    /// The spec of the task, as an `Analyze` that asks only it writes it, without a picture.
    pub(super) request: AnalyzeRequest,
    pub(super) images: Vec<ImageSource>,
}

/// The answer of each picture of a call, in request order.
pub(super) type Answers = Vec<Result<AnalyzeResponse, Refusal>>;

/// Runs the task of `call` over each of its pictures. What one picture is refused for is its own
/// answer and leaves the others whole.
///
/// # Errors
///
/// What refuses the whole call: no picture, an engine that takes no work, a model that does not
/// answer.
pub(super) async fn pictures<P: Pipeline>(
    state: &Arc<State<P>>,
    vision: &Vision,
    call: Pictures,
    shared: &Arc<RequestState>,
) -> Result<Answers, Refusal> {
    let Pictures {
        caller,
        task,
        request,
        images,
    } = call;
    if images.is_empty() {
        return Err(Refusal::new(Reason::RequestMalformed).field("images"));
    }
    awake(state)?;
    let (named, wanted) = tasks::names(vision, &request, Some(task))?;
    let found = models::find(vision.model_dir.as_ref(), state.repository.as_ref(), wanted).await;
    let mut asked = tasks::resolve(vision, request, Some(task), (&named, &found))?;
    if asked.any() {
        let until = models::wait_until(Instant::from_std(shared.clock.deadline));
        let missed = models::ready(state.repository.as_ref(), asked.needed(), until).await;
        for (model, miss) in missed {
            asked.without(&model, miss);
        }
    }
    if let Some(miss) = asked.missed() {
        return Err(miss.refusal());
    }

    let floors = vision.templates.text_floors;
    let mut answered = Vec::with_capacity(images.len());
    let mut waiting = images.into_iter().enumerate();
    // dropped with the call, which ends the photos it still runs
    let mut running = JoinSet::new();
    loop {
        while running.len() < RUNNING
            && let Some((at, image)) = waiting.next()
        {
            match source::of(Some(image), &caller, &*state.pipeline) {
                Ok(image) => {
                    let photo = one(
                        Arc::clone(state),
                        asked.clone(),
                        image,
                        Arc::clone(shared),
                        floors,
                    );
                    running.spawn(async move { (at, photo.await) });
                }
                Err(refusal) => answered.push((at, Err(refusal))),
            }
        }
        match running.join_next().await {
            Some(Ok(done)) => answered.push(done),
            Some(Err(e)) => {
                tracing::error!("a photo of a batch did not end: {e}");
                return Err(Refusal::new(Reason::EngineFault));
            }
            None => break,
        }
    }
    answered.sort_unstable_by_key(|&(at, _)| at);
    Ok(answered.into_iter().map(|(_, answer)| answer).collect())
}

/// The photo of one picture and its answer.
async fn one<P: Pipeline>(
    state: Arc<State<P>>,
    asked: tasks::Asked,
    image: ImageInput,
    shared: Arc<RequestState>,
    floors: Floors,
) -> Result<AnalyzeResponse, Refusal> {
    let photo = run(&state, &asked, image, &shared).await?;
    answer::respond(asked, photo.as_ref(), String::new(), true, floors)
}

/// The text of each picture of `request`, a page each.
///
/// # Errors
///
/// As [`pictures`].
pub(super) async fn text<P: Pipeline>(
    state: &Arc<State<P>>,
    vision: &Vision,
    caller: Caller,
    request: pb::TextRequest,
    shared: Arc<RequestState>,
) -> Result<pb::TextResponse, Refusal> {
    let call = Pictures {
        caller,
        task: Task::Text,
        request: AnalyzeRequest {
            text: Some(request.spec.unwrap_or_default()),
            ..AnalyzeRequest::default()
        },
        images: request.images,
    };
    let answers = pictures(state, vision, call, &shared).await?;
    Ok(pb::TextResponse {
        client_ref: request.client_ref,
        pages: answers.into_iter().map(page).collect(),
    })
}

fn page(answer: Result<AnalyzeResponse, Refusal>) -> pb::TextPage {
    match answer {
        Ok(answer) => pb::TextPage {
            status: Some(item_status(None, None)),
            image: answer.image,
            result: answer.text,
        },
        Err(refusal) => pb::TextPage {
            status: Some(refusal.item()),
            image: None,
            result: None,
        },
    }
}
