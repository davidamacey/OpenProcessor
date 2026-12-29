//! The segmenter over gRPC (`op.segment.v1`): one channel, its state asked every 2 s in the background,
//! and one call for the masks of a picture, under what is left of the caller's time and never tried again.
//!
//! Where the segmenter loads on the engine's own card, the card's memory is booked first: a `Load` is
//! sent only after [`SideCarLease::ask`] granted its bytes, and an idle model is given back when a load of
//! the engine's own has no room ([`GiveBack`]).
//!
//! No log line holds a word, a point or the segmenter's own message about a call: the code says enough.

use std::sync::mpsc::sync_channel;
use std::sync::{Arc, OnceLock};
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
use tokio::runtime::Handle;
use tokio::sync::watch;
use tokio::task::AbortHandle;
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Response, Status};

use super::{MaskAsk, MaskPrompt, MaskState, Masks, SEGMENTER, SEGMENTER_RETRY};
use crate::admission::LIMIT_RETRY_AFTER;
use crate::engine::sidecar_lease::{SideCar, SideCarLease, SideCarState, no_room};
use crate::front::vision::plan::VisionError;
use crate::repository::GiveBack;
use crate::settings::refuse;

/// How often the state is asked.
const POLL_EVERY: Duration = Duration::from_secs(2);
/// The longest a question of its state, a `Load`, or a connection to it, takes.
const POLL_LIMIT: Duration = Duration::from_secs(1);
/// The longest a load of the engine's own waits for the segmenter's memory.
const GIVE_BACK_LIMIT: Duration = Duration::from_secs(5);

/// How the segmenter is asked: how often, by what clock, and how long its memory is waited for.
#[derive(Clone)]
pub struct Polling {
    /// The pause between two questions of its state.
    pub every: Duration,
    /// The time now, for the silence after which nothing of it stays booked.
    pub clock: Arc<dyn Fn() -> Instant + Send + Sync>,
    /// The longest [`GiveBack::give_back`] takes.
    pub give_back_within: Duration,
}

impl Default for Polling {
    fn default() -> Self {
        Self {
            every: POLL_EVERY,
            clock: Arc::new(Instant::now),
            give_back_within: GIVE_BACK_LIMIT,
        }
    }
}

/// The segmenter at one address.
pub struct RemoteMasks {
    link: Arc<Link>,
    state: watch::Receiver<MaskState>,
    poll: AbortHandle,
    runtime: Handle,
    give_back_within: Duration,
}

/// The channel, and the books of the card's memory where the engine keeps any.
struct Link {
    client: SegmenterClient<Channel>,
    lease: OnceLock<SideCarLease>,
    clock: Arc<dyn Fn() -> Instant + Send + Sync>,
}

impl RemoteMasks {
    /// The segmenter at `address` (`host:port`). It may start later than the engine: the connection is
    /// made when it is first used, and made again after it breaks. Called inside a Tokio runtime, which
    /// runs the poll.
    ///
    /// # Errors
    ///
    /// An address that is none.
    pub fn connect(address: &str, polling: Polling) -> Result<Self, VisionError> {
        let endpoint = match Endpoint::from_shared(format!("http://{address}")) {
            Ok(endpoint) => endpoint.connect_timeout(POLL_LIMIT),
            Err(_) => return Ok(refuse(format!("{SEGMENTER} is not host:port"))?),
        };
        let client = SegmenterClient::new(endpoint.connect_lazy())
            .max_encoding_message_size(MAX_REQUEST_BYTES)
            .max_decoding_message_size(MAX_REPLY_BYTES);
        let (said, state) = watch::channel(MaskState::Unreachable);
        let link = Arc::new(Link {
            client,
            lease: OnceLock::new(),
            clock: polling.clock,
        });
        let poll = tokio::spawn(poll(Arc::clone(&link), said, polling.every)).abort_handle();
        Ok(Self {
            link,
            state,
            poll,
            runtime: Handle::current(),
            give_back_within: polling.give_back_within,
        })
    }
}

impl SideCar for RemoteMasks {
    fn book(&self, lease: SideCarLease) {
        // one engine keeps one ledger: a second is not expected and not taken
        let _ = self.link.lease.set(lease);
    }
}

impl GiveBack for RemoteMasks {
    fn give_back(&self) -> bool {
        let (said, answer) = sync_channel(1);
        let (link, within) = (Arc::clone(&self.link), self.give_back_within);
        self.runtime.spawn(async move {
            // nobody listens once the wait is over
            let _ = said.send(link.give_back(within).await);
        });
        answer.recv_timeout(within).unwrap_or(false)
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
        let ends = Instant::now() + ask.within;
        // as the call starts: the poll may see the model loaded before the call has ended
        let loads = matches!(self.state(), MaskState::OnDemand(_));
        let books = self.link.lease.get().filter(|lease| lease.is_ours());
        if loads
            && let Some(lease) = books
            && let Some(need) = lease.load_needed()
        {
            lease.ask(need)?;
            self.link.load().await;
        }
        let mut request = Request::new(wire(ask));
        // the channel holds the call to it, and the segmenter's server reads it too
        request.set_timeout(ends.saturating_duration_since(Instant::now()));
        let reply = self.link.client.clone().masks(request).await;
        let reply = match reply {
            Ok(reply) => reply,
            Err(status) => {
                let late = Instant::now() >= ends;
                // not loaded: on its way, or refused for want of room, which only its state tells
                if !late && books.is_some() && status.code() == Code::FailedPrecondition {
                    let now = self.link.hear(true, false).await;
                    if now.is_some_and(|reply| reply.residency() == Residency::Idle) {
                        return Err(no_room());
                    }
                }
                return Err(refused(&status, late, loads));
            }
        };
        reply.into_inner().answers.into_iter().map(result).collect()
    }

    fn state(&self) -> MaskState {
        self.state.borrow().clone()
    }
}

impl Link {
    /// One question of the state, its answer booked. `None` when it has none within [`POLL_LIMIT`].
    async fn hear(&self, leases: bool, load_refused: bool) -> Option<seg::StateReply> {
        let books = self.lease.get().map(|lease| (lease, lease.mark()));
        let mut request = Request::new(seg::StateRequest {
            leases,
            load_refused,
        });
        request.set_timeout(POLL_LIMIT);
        let mut client = self.client.clone();
        let answered = tokio::time::timeout(POLL_LIMIT, client.state(request)).await;
        let reply = answered.ok().and_then(Result::ok).map(Response::into_inner);
        if let Some((lease, asked)) = books {
            let now = (self.clock)();
            match &reply {
                Some(reply) => {
                    let state = SideCarState {
                        residency: reply.residency(),
                        gpu_uuid: &reply.gpu_uuid,
                        need_bytes: reply.need_bytes,
                        asked,
                    };
                    lease.on_state(&state, now);
                }
                None => lease.unanswered(now),
            }
        }
        reply
    }

    /// Sends the `Load` that [`SideCarLease::ask`] granted and tells the books its answer. In a task of
    /// its own, so that a caller that leaves does not leave the books waiting for it.
    async fn load(self: &Arc<Self>) {
        let link = Arc::clone(self);
        let sent = tokio::spawn(async move {
            let mut request = Request::new(seg::LoadRequest {});
            request.set_timeout(POLL_LIMIT);
            let mut client = link.client.clone();
            let answered = tokio::time::timeout(POLL_LIMIT, client.load(request)).await;
            if !matches!(answered, Ok(Ok(_))) {
                tracing::warn!("the segmenter did not take the Load");
            }
            if let Some(lease) = link.lease.get() {
                lease.load_answered();
            }
        });
        // it fails only when the runtime ends, and the books end with it
        let _ = sent.await;
    }

    /// Asks an idle model that is loaded on demand to leave the engine's card: true once it has. A busy
    /// one, one that loads at the segmenter's start and one on another card are left alone.
    async fn give_back(&self, within: Duration) -> bool {
        let Some(lease) = self.lease.get() else {
            return false;
        };
        let Some(reply) = self.hear(lease.is_ours(), false).await else {
            return false;
        };
        let idle = reply.on_demand && !reply.busy && reply.residency() == Residency::Ready;
        if !(idle && lease.is_ours()) {
            return false;
        }
        let mut request = Request::new(seg::UnloadRequest {});
        request.set_timeout(within);
        let mut client = self.client.clone();
        let answered = tokio::time::timeout(within, client.unload(request)).await;
        let unloaded = matches!(answered, Ok(Ok(reply)) if reply.get_ref().unloaded);
        if unloaded {
            lease.given_back();
            tracing::info!("the segmenter gave its memory back for a model of the engine's own");
        }
        unloaded
    }
}

async fn poll(link: Arc<Link>, said: watch::Sender<MaskState>, every: Duration) {
    // whether the load the segmenter last wanted was refused, until it has been told
    let mut refused = false;
    loop {
        let ours = link.lease.get().is_some_and(SideCarLease::is_ours);
        let reply = link.hear(ours, refused && ours).await;
        if let Some(reply) = &reply {
            refused = false;
            let books = link.lease.get().filter(|lease| lease.is_ours());
            if let Some(lease) = books.filter(|_| reply.load_wanted) {
                match lease.ask(reply.need_bytes) {
                    Ok(()) => link.load().await,
                    Err(_) => refused = true,
                }
            }
        }
        let now = reply.as_ref().map_or(MaskState::Unreachable, state_of);
        said.send_if_modified(|held| {
            let changed = *held != now;
            if changed {
                say(&now);
                *held = now;
            }
            changed
        });
        tokio::time::sleep(every).await;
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
