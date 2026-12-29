//! The segmenter over gRPC (`op.segment.v1`): one channel, its state asked every 2 s in the background,
//! and one call for the masks of a picture, under what is left of the caller's time and never tried again.
//!
//! No log line holds a word, a point or the segmenter's own message about a call: the code says enough.

use std::time::{Duration, Instant};

use op_segment_proto::v1::prompt::Kind;
use op_segment_proto::v1::prompt_answer::Outcome;
use op_segment_proto::v1::prompt_error::Reason as Failure;
use op_segment_proto::v1::segmenter_client::SegmenterClient;
use op_segment_proto::v1::{self as seg, Residency};
use op_segment_proto::{MAX_REPLY_BYTES, MAX_REQUEST_BYTES};
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use op_vision_server::refusal::{Refusal, item_status};
use tokio::sync::watch;
use tokio::task::AbortHandle;
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Status};

use super::{MaskAsk, MaskPrompt, MaskState, Masks, SEGMENTER, SEGMENTER_RETRY};
use crate::admission::LIMIT_RETRY_AFTER;
use crate::front::vision::plan::VisionError;
use crate::settings::refuse;

/// How often the state is asked.
const POLL_EVERY: Duration = Duration::from_secs(2);
/// The longest a question of its state, or a connection to it, takes.
const POLL_LIMIT: Duration = Duration::from_secs(1);

/// The segmenter at one address.
pub struct RemoteMasks {
    client: SegmenterClient<Channel>,
    state: watch::Receiver<MaskState>,
    poll: AbortHandle,
}

impl RemoteMasks {
    /// The segmenter at `address` (`host:port`). It may start later than the engine: the connection is
    /// made when it is first used, and made again after it breaks. Called inside a Tokio runtime, which
    /// runs the poll.
    ///
    /// # Errors
    ///
    /// An address that is none.
    pub fn connect(address: &str) -> Result<Self, VisionError> {
        let endpoint = match Endpoint::from_shared(format!("http://{address}")) {
            Ok(endpoint) => endpoint.connect_timeout(POLL_LIMIT),
            Err(_) => return Ok(refuse(format!("{SEGMENTER} is not host:port"))?),
        };
        let client = SegmenterClient::new(endpoint.connect_lazy())
            .max_encoding_message_size(MAX_REQUEST_BYTES)
            .max_decoding_message_size(MAX_REPLY_BYTES);
        let (said, state) = watch::channel(MaskState::Unreachable);
        let poll = tokio::spawn(poll(client.clone(), said)).abort_handle();
        Ok(Self {
            client,
            state,
            poll,
        })
    }
}

impl Drop for RemoteMasks {
    fn drop(&mut self) {
        self.poll.abort();
    }
}

#[tonic::async_trait]
impl Masks for RemoteMasks {
    async fn shapes(&self, ask: MaskAsk) -> Result<Vec<pb::PromptResult>, Refusal> {
        let within = ask.within;
        let ends = Instant::now() + within;
        // as the call starts: the poll may see the model loaded before the call has ended
        let loads = matches!(self.state(), MaskState::OnDemand(_));
        let mut request = Request::new(wire(ask));
        // the channel holds the call to it, and the segmenter's server reads it too
        request.set_timeout(within);
        let reply = self.client.clone().masks(request).await;
        let reply = reply.map_err(|status| refused(&status, Instant::now() >= ends, loads))?;
        reply.into_inner().answers.into_iter().map(result).collect()
    }

    fn state(&self) -> MaskState {
        self.state.borrow().clone()
    }
}

async fn poll(mut client: SegmenterClient<Channel>, said: watch::Sender<MaskState>) {
    loop {
        // no lease: the segmenter's own guard says when the model is loaded
        let mut request = Request::new(seg::StateRequest::default());
        request.set_timeout(POLL_LIMIT);
        let answered = tokio::time::timeout(POLL_LIMIT, client.state(request)).await;
        let now = match answered {
            Ok(Ok(reply)) => state_of(&reply.into_inner()),
            _ => MaskState::Unreachable,
        };
        said.send_if_modified(|held| {
            let changed = *held != now;
            if changed {
                say(&now);
                *held = now;
            }
            changed
        });
        tokio::time::sleep(POLL_EVERY).await;
    }
}

fn state_of(reply: &seg::StateReply) -> MaskState {
    let model = reply.model.clone();
    match reply.residency() {
        Residency::Idle => MaskState::OnDemand(model),
        Residency::Loading if reply.on_demand => MaskState::OnDemand(model),
        Residency::Loading => MaskState::Loading(model),
        Residency::Ready => MaskState::Ready(model),
        Residency::Failed => MaskState::Failed(model),
        Residency::Unspecified => MaskState::Unreachable,
    }
}

fn say(state: &MaskState) {
    match state {
        MaskState::Unreachable => tracing::warn!("the segmenter does not answer"),
        MaskState::OnDemand(model) => {
            tracing::info!("the segmenter loads {model} when a call needs it");
        }
        MaskState::Loading(model) => tracing::info!("the segmenter is loading {model}"),
        MaskState::Ready(model) => tracing::info!("the segmenter serves {model}"),
        MaskState::Failed(model) => {
            tracing::warn!("the segmenter has no {model}: its own log says why");
        }
    }
}

fn wire(ask: MaskAsk) -> seg::MasksRequest {
    let points = |points: Vec<pb::Point>| -> Vec<seg::Point> {
        let point = |p: pb::Point| seg::Point { x: p.x, y: p.y };
        points.into_iter().map(point).collect()
    };
    // the classes that give way wait behind the ones somebody waits for
    let priority = if ask.class.gives_way() {
        seg::Priority::Second
    } else {
        seg::Priority::First
    };
    let prompts = ask.prompts.into_iter().map(|prompt| {
        let kind = match prompt {
            MaskPrompt::Words {
                text,
                most,
                score_min,
            } => Kind::Words(seg::Words {
                text,
                max_candidates: most,
                score_min,
            }),
            MaskPrompt::Shape {
                include, exclude, ..
            } => Kind::Shape(seg::Shape {
                include: points(include),
                exclude: points(exclude),
            }),
        };
        seg::Prompt { kind: Some(kind) }
    });
    seg::MasksRequest {
        square: Vec::from(ask.square),
        display_width_px: ask.display.0,
        display_height_px: ask.display.1,
        prompts: prompts.collect(),
        want_runs: ask.want_runs,
        want_outlines: ask.want_outlines,
        priority: priority.into(),
    }
}

fn result(answer: seg::PromptAnswer) -> Result<pb::PromptResult, Refusal> {
    let fault = || Refusal::new(Reason::EngineFault);
    Ok(match answer.outcome.ok_or_else(fault)? {
        Outcome::Found(found) => pb::PromptResult {
            candidates: found.candidates.into_iter().map(candidate).collect(),
            status: Some(item_status(None, None)),
        },
        Outcome::Error(error) => {
            let reason = match error.reason() {
                Failure::TooManyRuns => Reason::MessageTooLarge,
                Failure::ModelFailed => Reason::ModelError,
                Failure::Unspecified => Reason::EngineFault,
            };
            pb::PromptResult {
                candidates: Vec::new(),
                status: Some(item_status(Some(reason), None)),
            }
        }
    })
}

fn candidate(found: seg::Candidate) -> pb::PromptCandidate {
    let area = found.r#box.map(|b| pb::Box {
        x1: b.x1,
        y1: b.y1,
        x2: b.x2,
        y2: b.y2,
    });
    let outline = found.outline_xy.as_chunks::<2>().0.iter();
    let outline = outline.map(|&[x, y]| pb::Point { x, y }).collect();
    let mask = found.mask.map(|mask| pb::MaskRuns {
        height_px: i32::try_from(mask.height_px).unwrap_or(0),
        width_px: i32::try_from(mask.width_px).unwrap_or(0),
        runs: mask.runs,
    });
    pb::PromptCandidate {
        r#box: area,
        score: found.score,
        outline,
        mask,
    }
}

/// Whether the channel itself ended the call at its time.
fn timed_out(status: &Status) -> bool {
    let mut source = std::error::Error::source(status);
    std::iter::from_fn(|| {
        let held = source?;
        source = held.source();
        Some(held)
    })
    .any(<dyn std::error::Error>::is::<tonic::TimeoutExpired>)
}

/// What a failed call means to the caller; `late` when the call's time was up, `loads` when the model
/// was not loaded as the call started.
fn refused(status: &Status, late: bool, loads: bool) -> Refusal {
    let not_there = || Refusal::new(Reason::EngineNotReady).retry_after(SEGMENTER_RETRY);
    let loading = || Refusal::new(Reason::ModelLoading).retry_after(SEGMENTER_RETRY);
    let ran_out = late
        || timed_out(status)
        || matches!(status.code(), Code::DeadlineExceeded | Code::Cancelled);
    // the time ran out while the model was on its way: the load goes on, and the call is worth another try
    if ran_out && loads {
        return loading();
    }
    if late || timed_out(status) {
        return Refusal::new(Reason::Deadline);
    }
    tracing::warn!("a call for masks ended {:?}", status.code());
    // a status that the library made of an error of its own: the connection broke, not the model
    if std::error::Error::source(status).is_some() {
        return not_there();
    }
    match status.code() {
        Code::Unavailable => not_there(),
        // loaded on demand and not loaded yet
        Code::FailedPrecondition => loading(),
        Code::ResourceExhausted => Refusal::new(Reason::QueueFull).retry_after(LIMIT_RETRY_AFTER),
        // the segmenter ends a call at the time it was given
        Code::DeadlineExceeded | Code::Cancelled => Refusal::new(Reason::Deadline),
        Code::Internal => Refusal::new(Reason::ModelError),
        _ => Refusal::new(Reason::EngineFault),
    }
}
