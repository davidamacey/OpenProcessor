//! The gRPC methods over a model that is loaded on demand: its state, `Load` and `Unload`, and the wait of
//! a call for the load. The service is called directly, over the real model thread with a stub engine. A
//! binary of its own: `grpc.rs` measures the memory of its whole process.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use op_segment::{
    Card, CardFacts, Engine, Job, JobResult, KEEP_FREE_BYTES, MaskJob, MasksResult, OnDemand,
    SQUARE_SIDE, SegmentModel,
};
use op_segment_proto::v1::prompt::Kind;
use op_segment_proto::v1::segmenter_server::Segmenter;
use op_segment_proto::v1::{
    LoadRequest, MasksReply, MasksRequest, Point, Priority, Prompt, Residency, Shape, StateReply,
    StateRequest, UnloadRequest,
};
use op_segmenter::grpc::MaskService;
use tokio::task::JoinHandle;
use tonic::{Code, Request, Status};

const PATIENCE: Duration = Duration::from_secs(20);
const NEED: u64 = 2881 << 20;
const CARD: &str = "GPU-0000";
const WAITING: &str = "The segmenter is waiting for memory on the graphics card.";

/// Answers every prompt with no candidate.
struct Empty;

impl Engine for Empty {
    fn run(&mut self, job: Job) -> JobResult {
        Ok(job.prompts.iter().map(|_| Ok(Vec::new())).collect())
    }

    fn masks(&mut self, job: MaskJob) -> MasksResult {
        Ok(job.prompts.iter().map(|_| Ok(Vec::new())).collect())
    }
}

struct Roomy;

impl Card for Roomy {
    fn free_bytes(&self) -> Result<u64, String> {
        Ok(NEED + KEEP_FREE_BYTES)
    }
}

type Service = Arc<MaskService>;

/// The service of a model loaded on demand; each load waits at `gate` where there is one.
fn served(loads: Arc<AtomicUsize>, gate: Option<mpsc::Receiver<()>>) -> Service {
    let rules = OnDemand {
        card: Arc::new(Roomy),
        fault: None,
        need_bytes: NEED,
        idle_unload: None,
        clock: Arc::new(std::time::Instant::now),
    };
    let gate = Mutex::new(gate);
    let model = SegmentModel::start_on_demand("cuda:0", 4, rules, move || {
        if let Some(gate) = gate.lock().unwrap().as_ref() {
            let _ = gate.recv_timeout(PATIENCE);
        }
        loads.fetch_add(1, Ordering::SeqCst);
        Ok(Empty)
    })
    .unwrap();
    let facts = CardFacts {
        uuid: CARD.into(),
        need_bytes: NEED,
    };
    Arc::new(MaskService::new(Arc::new(model.with_card(facts))))
}

async fn state_of(service: &Service, leases: bool, load_refused: bool) -> StateReply {
    let asked = StateRequest {
        leases,
        load_refused,
    };
    service
        .state(Request::new(asked))
        .await
        .unwrap()
        .into_inner()
}

/// One click, answered or not.
async fn click(service: &Service) -> Result<MasksReply, Status> {
    let asked = MasksRequest {
        square: vec![0; SQUARE_SIDE * SQUARE_SIDE * 3],
        display_width_px: 80,
        display_height_px: 60,
        prompts: vec![Prompt {
            kind: Some(Kind::Shape(Shape {
                include: vec![Point { x: 0.5, y: 0.5 }],
                exclude: vec![],
            })),
        }],
        want_runs: false,
        want_outlines: false,
        priority: Priority::First.into(),
    };
    Ok(service.masks(Request::new(asked)).await?.into_inner())
}

fn calling(service: &Service) -> JoinHandle<Result<MasksReply, Status>> {
    let service = Arc::clone(service);
    tokio::spawn(async move { click(&service).await })
}

/// Ask for the state until a load is wanted: the call is then waiting.
async fn until_wanted(service: &Service) {
    for _ in 0..2000 {
        if state_of(service, true, false).await.load_wanted {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("no load is wanted");
}

#[tokio::test]
async fn an_idle_model_says_so_and_a_call_loads_it() {
    let loads = Arc::new(AtomicUsize::new(0));
    let service = served(Arc::clone(&loads), None);
    let idle = StateReply {
        model: "sam3".into(),
        residency: Residency::Idle.into(),
        need_bytes: NEED,
        gpu_uuid: CARD.into(),
        on_demand: true,
        ..StateReply::default()
    };
    assert_eq!(state_of(&service, false, false).await, idle);
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    click(&service).await.unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    let after = state_of(&service, false, false).await;
    assert_eq!(after.residency(), Residency::Ready);
}

#[tokio::test]
async fn a_booking_caller_sees_the_load_wanted_loads_and_unloads() {
    let loads = Arc::new(AtomicUsize::new(0));
    let service = served(Arc::clone(&loads), None);
    state_of(&service, true, false).await;
    let call = calling(&service);
    until_wanted(&service).await;
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    service.load(Request::new(LoadRequest {})).await.unwrap();
    call.await.unwrap().unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    let unloaded = service.unload(Request::new(UnloadRequest {})).await;
    assert!(unloaded.unwrap().into_inner().unloaded);
    let after = state_of(&service, true, false).await;
    assert_eq!(after.residency(), Residency::Idle);
}

#[tokio::test]
async fn a_load_the_booking_caller_has_no_room_for_ends_the_call_as_not_loaded() {
    let loads = Arc::new(AtomicUsize::new(0));
    let service = served(Arc::clone(&loads), None);
    state_of(&service, true, false).await;
    let call = calling(&service);
    until_wanted(&service).await;
    state_of(&service, true, true).await;
    let status = call.await.unwrap().unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (Code::FailedPrecondition, WAITING)
    );
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    let after = state_of(&service, true, false).await;
    assert_eq!(after.residency(), Residency::Idle);
}

#[tokio::test(start_paused = true)]
async fn a_call_waits_ten_seconds_for_a_load_and_is_told_to_come_again() {
    let (go, gate) = mpsc::channel();
    let service = served(Arc::default(), Some(gate));
    let started = tokio::time::Instant::now();
    let status = click(&service).await.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (Code::FailedPrecondition, "the model is not loaded yet")
    );
    assert_eq!(started.elapsed().as_secs(), 10);
    drop(go);
}
