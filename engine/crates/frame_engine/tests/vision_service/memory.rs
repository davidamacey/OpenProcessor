//! The card memory of the segmenter on the engine's ledger: the engine's own client of the segmenter of
//! [`crate::segmenter`], over a ledger on a fake card. No card and no model.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use frame_engine::engine::sidecar_lease::{SEGMENTER, SideCar, SideCarLease, no_room};
use frame_engine::front::vision::masks::{
    MaskAsk, MaskPrompt, MaskState, Masks, Polling, RemoteMasks,
};
use frame_engine::models::ModelMetrics;
use frame_engine::models::stub::StubFamilies;
use frame_engine::repository::{GiveBack, ModelRepository, NativeRepository, RepositoryError};
use gpu_frame::TurnClass;
use gpu_runtime::fake::{FakeDevice, FakeMemoryProbe, FakeProbe};
use gpu_runtime::{
    EvictingGovernor, ExternalLease, ModelId, ModelRegistry, NoSink, PinnedPool, RuntimeSettings,
    VramBudget, WeightStore,
};
use gpu_sched::SystemClock;
use op_segment_proto::v1::Residency;
use op_vision_proto::v1beta1 as pb;
use op_vision_server::refusal::Refusal;
use tonic::Code;

use crate::door_host::{LIMIT, within};
use crate::host::{Engine, Setup, app};
use crate::segmenter::{Answers, Card, Fake, Fault};

const MIB: u64 = 1 << 20;
const CARD: u64 = 100 * MIB;
const NEED: u64 = 40 * MIB;
const OURS: &str = "GPU-11111111-2222-3333-4444-555555555555";
const OTHER: &str = "GPU-99999999-2222-3333-4444-555555555555";

/// An engine's client of a segmenter on a fake card of 100 MiB, with a clock the test holds.
struct Rig {
    fake: Fake,
    governor: Arc<EvictingGovernor>,
    masks: Arc<RemoteMasks>,
    passed: Arc<Mutex<Duration>>,
}

/// The rig with a segmenter on the engine's card, `residency` there and what `change` says of it, once
/// the engine has heard it.
async fn rig(residency: Residency, change: impl FnOnce(&mut Card)) -> Rig {
    let fake = Fake::default();
    fake.residency(residency);
    fake.card(|card| {
        OURS.clone_into(&mut card.gpu_uuid);
        card.need_bytes = NEED;
        change(card);
    });
    let budget = VramBudget {
        budget_bytes: CARD,
        headroom_bytes: 0,
        reserved_external_bytes: 0,
    };
    let probe = Arc::new(FakeProbe::new(CARD, CARD));
    let governor = Arc::new(EvictingGovernor::new(budget, probe).expect("a budget"));
    let passed = Arc::new(Mutex::new(Duration::ZERO));
    let (start, held) = (Instant::now(), Arc::clone(&passed));
    let polling = Polling {
        every: Duration::from_millis(5),
        clock: Arc::new(move || start + *held.lock().unwrap_or_else(PoisonError::into_inner)),
        give_back_within: Duration::from_millis(500),
    };
    let address = fake.serve().await.to_string();
    let masks = Arc::new(RemoteMasks::connect(&address, polling).expect("an address"));
    masks.book(SideCarLease::new(Arc::clone(&governor), OURS.to_owned()));
    fake.heard().await;
    Rig {
        fake,
        governor,
        masks,
        passed,
    }
}

impl Rig {
    /// What the ledger holds for the segmenter.
    fn held(&self) -> u64 {
        self.governor.leased_to(&ModelId::new(SEGMENTER))
    }

    fn pass(&self, time: Duration) {
        *self.passed.lock().unwrap_or_else(PoisonError::into_inner) += time;
    }

    /// The frame pool as the engine leases it, none of it filled: the card still shows itself free.
    fn pool(&self, bytes: u64) -> ExternalLease {
        let pool = Arc::new(FakeMemoryProbe::new(0));
        let lease = self
            .governor
            .register_external(&ModelId::new("frame_pool"), bytes, pool);
        lease.expect("the pool fits")
    }

    async fn call(&self) -> Result<Vec<pb::PromptResult>, Refusal> {
        self.masks
            .shapes(MaskAsk {
                square: vec![0; 3_048_192].into(),
                display: (4, 4),
                prompts: vec![MaskPrompt::Words {
                    text: "a red bicycle".to_owned(),
                    most: 1,
                    score_min: 0.5,
                }],
                want_runs: true,
                want_outlines: false,
                within: LIMIT,
                class: TurnClass::Interactive,
            })
            .await
    }

    async fn give_back(&self) -> bool {
        let masks = Arc::clone(&self.masks);
        let asked = tokio::task::spawn_blocking(move || masks.give_back());
        asked.await.expect("it returns")
    }

    async fn holds(&self, bytes: u64) {
        let reached = within(LIMIT, || self.held() == bytes).await;
        assert!(reached, "{} held and not {bytes}", self.held());
    }
}

fn is_no_room(refused: &Refusal) {
    // the reason and the hint of 30 s
    assert_eq!(refused.item(), no_room().item());
    assert_eq!(refused.reason().as_str(), "MEMORY_BUDGET");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_for_masks_books_the_bytes_and_then_sends_the_load() {
    let rig = rig(Residency::Idle, |_| {}).await;
    assert_eq!(rig.held(), 0);
    rig.call().await.expect("an answer");
    assert_eq!(rig.fake.log(), ["load", "masks"]);
    rig.fake.heard().await;
    assert_eq!(rig.held(), NEED, "the model is loading");
    rig.fake.residency(Residency::Ready);
    rig.fake.heard().await;
    assert_eq!(rig.held(), NEED);
    // the books are said to be kept by every question once the card is known
    assert_eq!(rig.fake.said().last(), Some(&(true, false)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_the_ledger_has_no_room_for_is_told_so_and_nothing_is_loaded() {
    let rig = rig(Residency::Idle, |_| {}).await;
    let _pool = rig.pool(70 * MIB);
    is_no_room(&rig.call().await.expect_err("no room"));
    assert!(rig.fake.log().is_empty(), "{:?}", rig.fake.log());
    assert_eq!(rig.held(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_load_a_job_waits_for_is_refused_in_the_next_question_and_sent_once_there_is_room() {
    let rig = rig(Residency::Idle, |_| {}).await;
    let pool = rig.pool(70 * MIB);
    rig.fake.card(|card| card.load_wanted = true);
    let told = within(LIMIT, || rig.fake.said().contains(&(true, true))).await;
    assert!(told, "load_refused is not said");
    assert!(rig.fake.log().is_empty(), "{:?}", rig.fake.log());
    drop(pool);
    rig.holds(NEED).await;
    rig.fake.heard().await;
    assert_eq!(rig.fake.log(), ["load"]);
    assert_eq!(rig.held(), NEED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_load_the_segmenters_own_guard_sends_back_ends_the_waiting_call_and_the_lease() {
    let rig = rig(Residency::Idle, |card| card.fault = Fault::LoadSentBack).await;
    rig.fake.answers(Answers::Fails(Code::FailedPrecondition));
    is_no_room(&rig.call().await.expect_err("its guard refused"));
    assert_eq!(rig.fake.log(), ["load", "masks"]);
    assert_eq!(rig.held(), 0);
    // a model that is still on its way is not a card with no room
    rig.fake.card(|card| card.fault = Fault::None);
    let refused = rig.call().await.expect_err("not loaded yet");
    assert_eq!(refused.reason().as_str(), "MODEL_LOADING");
    assert_eq!(rig.held(), NEED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_segmenter_on_another_card_or_on_one_it_cannot_name_is_not_booked() {
    for uuid in [OTHER, ""] {
        let rig = rig(Residency::Idle, |card| {
            uuid.clone_into(&mut card.gpu_uuid);
            card.load_wanted = true;
        })
        .await;
        rig.fake.answers(Answers::Fails(Code::FailedPrecondition));
        let refused = rig.call().await.expect_err("not loaded yet");
        assert_eq!(refused.reason().as_str(), "MODEL_LOADING", "{uuid:?}");
        assert_eq!(rig.fake.log(), ["masks"], "{uuid:?}");
        rig.fake.residency(Residency::Ready);
        rig.fake.heard().await;
        assert_eq!(rig.held(), 0, "{uuid:?}");
        assert!(rig.fake.said().iter().all(|said| *said == (false, false)));
        assert!(!rig.give_back().await, "{uuid:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_segmenter_that_dies_gives_its_lease_back_after_ten_seconds_and_not_before() {
    let rig = rig(Residency::Ready, |_| {}).await;
    // found loaded, as by an engine that was started again
    assert_eq!(rig.held(), NEED);
    // the time passes once it is known dead: an answer still on its way would be heard at the later time
    rig.fake.dead(true);
    let gone = within(LIMIT, || rig.masks.state() == MaskState::Unreachable).await;
    assert!(gone, "{:?}", rig.masks.state());
    rig.pass(Duration::from_secs(9));
    rig.fake.heard().await;
    assert_eq!(rig.held(), NEED, "questions were missed, for 9 s");
    rig.pass(Duration::from_secs(1));
    rig.holds(0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn capabilities_answers_while_a_booked_segmenter_hangs() {
    let rig = rig(Residency::Ready, |_| {}).await;
    let engine = Engine::with(Setup {
        masks: Some(Arc::clone(&rig.masks) as Arc<dyn Masks>),
        ..Setup::default()
    })
    .await;
    rig.fake.silent(usize::MAX);
    let mut client = engine.client().await;
    for _ in 0..3 {
        let mut request = app(pb::CapabilitiesRequest {});
        request.set_timeout(Duration::from_millis(900));
        client.capabilities(request).await.expect("answered");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_model_that_is_loaded_on_demand_is_given_back_when_asked() {
    let rig = rig(Residency::Ready, |card| card.on_demand = Some(true)).await;
    assert_eq!(rig.held(), NEED);
    assert!(rig.give_back().await);
    assert_eq!(rig.fake.log(), ["unload"]);
    assert_eq!(rig.held(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_busy_model_one_loaded_at_the_start_and_one_on_its_way_are_left_alone() {
    let busy: fn(&mut Card) = |card| {
        card.on_demand = Some(true);
        card.busy = true;
    };
    let at_start: fn(&mut Card) = |card| card.on_demand = Some(false);
    let on_its_way: fn(&mut Card) = |card| card.on_demand = Some(true);
    for (residency, card) in [
        (Residency::Ready, busy),
        (Residency::Ready, at_start),
        (Residency::Loading, on_its_way),
    ] {
        let rig = rig(residency, card).await;
        assert!(!rig.give_back().await);
        assert!(rig.fake.log().is_empty(), "{:?}", rig.fake.log());
        assert_eq!(rig.held(), NEED);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_is_not_waited_for_past_its_time() {
    let rig = rig(Residency::Ready, |card| {
        card.on_demand = Some(true);
        card.fault = Fault::UnloadHangs;
    })
    .await;
    // well under the harness limit: the answer comes at the 500 ms of the rig
    let asked = tokio::time::timeout(Duration::from_secs(10), rig.give_back()).await;
    assert_eq!(asked, Ok(false));
    assert_eq!(rig.held(), NEED);
}

const OWN: &str = r#"
name: "own"
platform: "op_native"
max_batch_size: 1
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 8, 8 ] } ]
output [ { name: "output0" data_type: TYPE_FP32 dims: [ 2 ] } ]
instance_group [ { count: 1 kind: KIND_GPU } ]
"#;

/// The repository of one model, `own`, that leases 70 MiB of the rig's card, beside the segmenter.
fn repository(rig: &Rig, folder: &std::path::Path) -> NativeRepository<FakeDevice> {
    std::fs::create_dir_all(folder.join("own/1")).expect("a version");
    std::fs::write(folder.join("own/config.pbtxt"), OWN).expect("a config");
    let device = Arc::new(FakeDevice::new(CARD, CARD));
    let staging = Arc::new(PinnedPool::new(Arc::clone(&device), 64, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&device),
        Arc::clone(&rig.governor),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(1),
    ));
    let registry = ModelRegistry::new(
        device,
        Arc::clone(&rig.governor),
        weights,
        Arc::new(SystemClock),
        RuntimeSettings::default(),
    );
    let metrics = ModelMetrics::default();
    let families = StubFamilies::new(Arc::clone(&rig.governor), metrics.clone()).leasing(70 * MIB);
    let made = NativeRepository::new(
        folder.to_owned(),
        registry,
        Arc::new(families),
        metrics,
        Duration::from_secs(5),
    );
    made.beside(Arc::clone(&rig.masks) as Arc<dyn GiveBack>);
    made
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_of_the_engines_own_that_does_not_fit_has_the_idle_segmenter_make_room() {
    let rig = rig(Residency::Ready, |card| card.on_demand = Some(true)).await;
    let folder = tempfile::tempdir().expect("a folder");
    let repository = repository(&rig, folder.path());
    repository.load("own").await.expect("loads");
    assert_eq!(rig.fake.log(), ["unload"]);
    assert_eq!(rig.held(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_of_the_engines_own_leaves_a_busy_segmenter_its_memory() {
    let rig = rig(Residency::Ready, |card| {
        card.on_demand = Some(true);
        card.busy = true;
    })
    .await;
    let folder = tempfile::tempdir().expect("a folder");
    let repository = repository(&rig, folder.path());
    let refused = repository.load("own").await;
    assert!(
        matches!(refused, Err(RepositoryError::OverBudget(_))),
        "{refused:?}"
    );
    assert!(rig.fake.log().is_empty(), "{:?}", rig.fake.log());
    assert_eq!(rig.held(), NEED);
}
