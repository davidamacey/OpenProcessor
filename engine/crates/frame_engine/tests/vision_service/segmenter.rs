//! A segmenter for the tests: the `op.segment.v1` contract on a local port, answering as the test says and
//! keeping what it was asked.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use frame_engine::front::vision::masks::{MaskState, Masks, Polling, RemoteMasks};
use op_segment_proto::v1::segmenter_server::{Segmenter, SegmenterServer};
use op_segment_proto::v1::{self as seg, Residency, prompt, prompt_answer};
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use tonic::{Code, Request, Response, Status};

use crate::door_host::{LIMIT, within};

/// How it answers a call for masks.
#[derive(Clone, Default)]
pub enum Answers {
    /// One object around every first point, two for words.
    #[default]
    Found,
    /// Never.
    Never,
    /// With this code.
    Fails(Code),
    /// With these, whatever was asked.
    With(Vec<seg::PromptAnswer>),
}

/// What it says of its model beside the residency, and how it takes `Load` and `Unload`.
#[derive(Clone, Default)]
pub struct Card {
    pub gpu_uuid: String,
    pub need_bytes: u64,
    /// `None`: on demand while it is idle.
    pub on_demand: Option<bool>,
    pub busy: bool,
    pub load_wanted: bool,
    pub fault: Fault,
}

/// What goes wrong with its model.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Fault {
    #[default]
    None,
    /// Its own guard sends a `Load` back: it stays idle.
    LoadSentBack,
    /// `Unload` is never answered.
    UnloadHangs,
}

/// One call for masks as it arrived.
#[derive(Clone)]
pub struct Call {
    pub request: seg::MasksRequest,
    /// The `grpc-timeout` header, where the call states its time.
    pub timeout: Option<String>,
}

#[derive(Default)]
struct Shared {
    residency: Mutex<Option<Residency>>,
    answers: Mutex<Answers>,
    calls: Mutex<Vec<Call>>,
    states: AtomicUsize,
    card: Mutex<Card>,
    /// What each question of the state said of the books: `leases`, `load_refused`.
    said: Mutex<Vec<(bool, bool)>>,
    /// `Load`, `Unload` and `Masks`, in the order they came.
    log: Mutex<Vec<&'static str>>,
    /// Every question of the state fails.
    dead: AtomicBool,
    /// The next questions of the state that are never answered.
    silent: AtomicUsize,
    /// The calls for masks that were given up before they were answered.
    dropped: AtomicUsize,
}

fn held<T>(lock: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Counts a call that is dropped unanswered.
struct Given<'a>(Option<&'a AtomicUsize>);

impl Drop for Given<'_> {
    fn drop(&mut self) {
        if let Some(dropped) = self.0 {
            dropped.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// The server, and the handle a test steers it by.
#[derive(Clone, Default)]
pub struct Fake(Arc<Shared>);

/// The mask of one object in a picture of `width x height`: all of it but its last pixel.
pub fn all_but_one(width: u32, height: u32) -> seg::MaskRuns {
    seg::MaskRuns {
        height_px: height,
        width_px: width,
        runs: vec![0, width * height - 1, 1],
    }
}

fn candidate(of: &seg::MasksRequest, score: f32) -> seg::Candidate {
    seg::Candidate {
        r#box: Some(seg::Bounds {
            x1: 0.25,
            y1: 0.5,
            x2: 0.75,
            y2: 1.0,
        }),
        score,
        mask: of
            .want_runs
            .then(|| all_but_one(of.display_width_px, of.display_height_px)),
        outline_xy: if of.want_outlines {
            vec![0.25, 0.5, 0.75, 0.5, 0.75, 1.0]
        } else {
            Vec::new()
        },
    }
}

fn found(of: &seg::MasksRequest) -> Vec<seg::PromptAnswer> {
    let answer = |asked: &seg::Prompt| {
        let scores: &[f32] = match asked.kind {
            Some(prompt::Kind::Words(_)) => &[0.9, 0.75],
            _ => &[0.625],
        };
        let candidates = scores.iter().map(|score| candidate(of, *score)).collect();
        seg::PromptAnswer {
            outcome: Some(prompt_answer::Outcome::Found(seg::Candidates {
                candidates,
            })),
        }
    };
    of.prompts.iter().map(answer).collect()
}

#[tonic::async_trait]
impl Segmenter for Fake {
    async fn state(
        &self,
        request: Request<seg::StateRequest>,
    ) -> Result<Response<seg::StateReply>, Status> {
        let asked = request.into_inner();
        held(&self.0.said).push((asked.leases, asked.load_refused));
        self.0.states.fetch_add(1, Ordering::SeqCst);
        if self.0.dead.load(Ordering::SeqCst) {
            return Err(Status::unavailable("gone"));
        }
        let silent = self
            .0
            .silent
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
        if silent.is_ok() {
            std::future::pending::<()>().await;
        }
        let residency = held(&self.0.residency).unwrap_or(Residency::Ready);
        let card = held(&self.0.card).clone();
        Ok(Response::new(seg::StateReply {
            model: "sam3".to_owned(),
            residency: residency.into(),
            on_demand: card.on_demand.unwrap_or(residency == Residency::Idle),
            busy: card.busy,
            load_wanted: card.load_wanted,
            need_bytes: card.need_bytes,
            gpu_uuid: card.gpu_uuid,
            ..seg::StateReply::default()
        }))
    }

    async fn load(
        &self,
        _request: Request<seg::LoadRequest>,
    ) -> Result<Response<seg::LoadReply>, Status> {
        held(&self.0.log).push("load");
        let mut card = held(&self.0.card);
        if card.fault != Fault::LoadSentBack {
            card.load_wanted = false;
            *held(&self.0.residency) = Some(Residency::Loading);
        }
        Ok(Response::new(seg::LoadReply {}))
    }

    async fn unload(
        &self,
        _request: Request<seg::UnloadRequest>,
    ) -> Result<Response<seg::UnloadReply>, Status> {
        held(&self.0.log).push("unload");
        let hangs = held(&self.0.card).fault == Fault::UnloadHangs;
        if hangs {
            std::future::pending::<()>().await;
        }
        *held(&self.0.residency) = Some(Residency::Idle);
        Ok(Response::new(seg::UnloadReply { unloaded: true }))
    }

    async fn masks(
        &self,
        request: Request<seg::MasksRequest>,
    ) -> Result<Response<seg::MasksReply>, Status> {
        let timeout = request.metadata().get("grpc-timeout");
        let timeout = timeout.and_then(|value| value.to_str().ok().map(str::to_owned));
        let request = request.into_inner();
        held(&self.0.log).push("masks");
        held(&self.0.calls).push(Call {
            request: request.clone(),
            timeout,
        });
        let answers = held(&self.0.answers).clone();
        let mut given = Given(Some(&self.0.dropped));
        let answered = match answers {
            Answers::Found => Ok(found(&request)),
            Answers::Never => std::future::pending().await,
            Answers::Fails(code) => Err(Status::new(code, "a message the engine keeps to itself")),
            Answers::With(answers) => Ok(answers),
        };
        given.0 = None;
        answered.map(|answers| Response::new(seg::MasksReply { answers }))
    }
}

impl Fake {
    pub fn answers(&self, answers: Answers) {
        *held(&self.0.answers) = answers;
    }

    pub fn residency(&self, residency: Residency) {
        *held(&self.0.residency) = Some(residency);
    }

    /// Changes what it says of its card.
    pub fn card(&self, change: impl FnOnce(&mut Card)) {
        change(&mut held(&self.0.card));
    }

    /// Fails every question of the state from now on, or answers them again.
    pub fn dead(&self, dead: bool) {
        self.0.dead.store(dead, Ordering::SeqCst);
    }

    /// `leases` and `load_refused` of each question of the state so far.
    pub fn said(&self) -> Vec<(bool, bool)> {
        held(&self.0.said).clone()
    }

    /// The `Load`s, `Unload`s and calls for masks so far, in order.
    pub fn log(&self) -> Vec<&'static str> {
        held(&self.0.log).clone()
    }

    /// Waits until it was asked its state twice more: what it said before has then been acted on.
    pub async fn heard(&self) {
        let from = self.states();
        let asked = within(LIMIT, || self.states() >= from + 3).await;
        assert!(asked, "the state is not asked");
    }

    /// Leaves the next `n` questions of the state unanswered.
    pub fn silent(&self, n: usize) {
        self.0.silent.store(n, Ordering::SeqCst);
    }

    /// The calls for masks so far.
    pub fn calls(&self) -> Vec<Call> {
        held(&self.0.calls).clone()
    }

    /// The questions of the state so far.
    pub fn states(&self) -> usize {
        self.0.states.load(Ordering::SeqCst)
    }

    /// The calls for masks that were given up.
    pub fn dropped(&self) -> usize {
        self.0.dropped.load(Ordering::SeqCst)
    }

    /// Serves on a port of its own.
    pub async fn serve(&self) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("address");
        let service = SegmenterServer::new(self.clone())
            .max_decoding_message_size(op_segment_proto::MAX_REQUEST_BYTES);
        let incoming = TcpListenerStream::new(listener);
        let server = Server::builder().add_service(service);
        tokio::spawn(server.serve_with_incoming(incoming));
        address
    }
}

/// The engine's own client of the segmenter at `address`.
pub fn remote(address: SocketAddr) -> Arc<RemoteMasks> {
    let remote = RemoteMasks::connect(&address.to_string(), Polling::default());
    Arc::new(remote.expect("an address"))
}

/// Waits until `masks` reads `wanted`: the state is polled.
pub async fn settled(masks: &dyn Masks, wanted: &MaskState) {
    let settles = within(LIMIT, || masks.state() == *wanted).await;
    assert!(settles, "{:?} and not {wanted:?}", masks.state());
}
