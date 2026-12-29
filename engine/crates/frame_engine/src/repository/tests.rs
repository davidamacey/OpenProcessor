//! The repository on a fake card with the stub family: explicit load and unload, drain before
//! unload, a load beyond the budget, and the front's five calls over it.

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{
    EvictingGovernor, Lease, LoadContext, LoadError, ModelBuilder, ModelId, ModelRegistry, NoSink,
    PinnedPool, RuntimeSettings, VramBudget, WeightStore,
};
use gpu_sched::{Class, FairnessKey, ResidencyState, Submission, SystemClock};
use gpu_trt::Engine;
use gpu_trt::fake::FakeRows;
use tonic::{Code, Request};

use super::{
    Families, FamilyError, GiveBack, LoadRequest, ModelRepository, NativeRepository,
    RepositoryError,
};
use crate::engine::native::{StartError, stub_repository};
use crate::front::door::let_in;
use crate::front::{Front, FrontConfig};
use crate::metrics::Metrics;
use crate::models::job::{InferJob, InputSpan, ShapeKey};
use crate::models::stub::{StubFamilies, StubModel};
use crate::models::trt::range::tests::{self as range_tests, STREAM};
use crate::models::trt::range::{RangePlan, RangeProbe};
use crate::models::{ModelEvents, ModelMetrics};
use crate::pipeline::Pipeline;
use crate::proto::grpc_inference_service_server::GrpcInferenceService;
use crate::proto::model_infer_request::InferInputTensor;
use crate::proto::{
    ModelConfigRequest, ModelInferRequest, ModelReadyRequest, ModelStatisticsRequest,
    RepositoryIndexRequest, RepositoryModelLoadRequest, RepositoryModelUnloadRequest,
};
use crate::stub::StubPipeline;

const CONFIG: &str = r#"
name: "NAME"
platform: "op_native"
max_batch_size: 4
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 8, 8 ] } ]
output [ { name: "output0" data_type: TYPE_FP32 dims: [ 2 ] } ]
dynamic_batching { preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }
instance_group [ { count: 1 kind: KIND_GPU } ]
"#;

/// Serves every model named `stub*` with the stub family (a workspace of 4000 bytes); the
/// others are no native family's.
struct OnlyStubs(StubFamilies);

impl Families<FakeDevice> for OnlyStubs {
    fn load(
        &self,
        registry: &ModelRegistry<FakeDevice>,
        request: LoadRequest<'_>,
    ) -> Result<(), FamilyError> {
        if !request.name.starts_with("stub") {
            return Err(FamilyError::NotNative);
        }
        self.0.load(registry, request)
    }
}

struct Card {
    repo: NativeRepository<FakeDevice>,
    registry: ModelRegistry<FakeDevice>,
    governor: Arc<EvictingGovernor>,
    dir: tempfile::TempDir,
}

/// A repository with `models` (each a `config.pbtxt` and a version `1`) on a card of `budget` bytes.
fn card(budget: u64, models: &[&str]) -> Card {
    card_with(budget, models, |gov, metrics| {
        Arc::new(OnlyStubs(
            StubFamilies::new(Arc::clone(gov), metrics.clone()).leasing(4000),
        ))
    })
}

/// [`card`] serving the models through the families `of` makes from the card's ledger.
fn card_with(
    budget: u64,
    models: &[&str],
    of: impl FnOnce(&Arc<EvictingGovernor>, &ModelMetrics) -> Arc<dyn Families<FakeDevice>>,
) -> Card {
    let dir = tempfile::tempdir().expect("a repository directory");
    for name in models {
        let model = dir.path().join(name);
        std::fs::create_dir_all(model.join("1")).expect("version dir");
        std::fs::write(model.join("config.pbtxt"), CONFIG.replace("NAME", name)).expect("config");
    }
    let metrics = Metrics::new();
    let dev = Arc::new(FakeDevice::new(budget, budget));
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: budget,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(budget, budget)),
        )
        .expect("a budget")
        .with_events(Arc::new(ModelEvents(metrics.models.clone()))),
    );
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 64, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&dev),
        Arc::clone(&gov),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(1),
    ));
    let registry = ModelRegistry::new(
        dev,
        Arc::clone(&gov),
        weights,
        Arc::new(SystemClock),
        RuntimeSettings {
            setup_timeout: Duration::from_secs(5),
            shutdown_timeout: Duration::from_secs(5),
        },
    );
    let repo = NativeRepository::new(
        dir.path().to_path_buf(),
        registry.clone(),
        of(&gov, &metrics.models),
        metrics.models.clone(),
        Duration::from_secs(30),
    );
    Card {
        repo,
        registry,
        governor: gov,
        dir,
    }
}

fn row(index: &[super::IndexEntry], name: &str) -> (String, String, String) {
    let e = index.iter().find(|e| e.name == name).expect("a row");
    (e.version.clone(), e.state.to_owned(), e.reason.clone())
}

const MIB: u64 = 1 << 20;

#[tokio::test(flavor = "multi_thread")]
async fn a_model_is_on_the_card_only_after_an_explicit_load() {
    let c = card(8 * MIB, &["stub_a", "other"]);
    let index = c.repo.index(false).await.expect("index");
    assert_eq!(
        row(&index, "stub_a"),
        ("1".into(), "UNAVAILABLE".into(), "unloaded".into()),
        "the index lists a model never loaded UNAVAILABLE with the reason unloaded"
    );
    assert!(!c.repo.is_ready("stub_a"));

    c.repo.load("stub_a").await.expect("loads");
    assert!(c.repo.is_ready("stub_a"));
    assert_eq!(
        row(&c.repo.index(false).await.unwrap(), "stub_a").1,
        "READY"
    );
    assert_eq!(c.repo.index(true).await.unwrap().len(), 1, "ready only");

    let again = c.repo.load("stub_a").await.expect_err("loaded already");
    assert!(
        matches!(again, RepositoryError::FailedPrecondition(ref m) if m.contains("unload it first")),
        "{again}"
    );

    c.repo.unload("stub_a").await.expect("unloads");
    assert!(!c.repo.is_ready("stub_a"));
    assert_eq!(
        row(&c.repo.index(false).await.unwrap(), "stub_a"),
        ("1".into(), "UNAVAILABLE".into(), "unloaded".into())
    );
    c.repo.load("stub_a").await.expect("loads again");
    c.repo.unload("stub_a").await.expect("and unloads");
    c.repo
        .unload("stub_a")
        .await
        .expect("an unload of a model that is not loaded is accepted");
    c.repo
        .unload("other")
        .await
        .expect("so is one never loaded");
}

#[tokio::test(flavor = "multi_thread")]
async fn unloading_everything_ends_every_model_thread_and_returns_the_card_memory() {
    // A model's executor (a TensorRT engine and its contexts) is dropped on the model's own thread; a
    // repository dropped without an unload leaves that thread running while the process exits.
    let c = card(8 * MIB, &["stub_a", "stub_b"]);
    c.repo.load("stub_a").await.expect("loads");
    c.repo.load("stub_b").await.expect("loads");
    let held = c.governor.snapshot().leased_bytes();
    assert!(held > 0, "the models hold card memory");
    let repo = c.repo.clone();
    let failed = tokio::task::spawn_blocking(move || repo.unload_all())
        .await
        .expect("the unload ran");
    assert!(failed.is_empty(), "{failed:?}");
    for name in ["stub_a", "stub_b"] {
        assert!(!c.repo.is_ready(name), "{name}");
        assert_eq!(
            c.registry.state(&ModelId::new(name)),
            Some(ResidencyState::Unloaded),
            "{name}: its thread ended (the runner is joined before the state moves)"
        );
    }
    assert!(
        c.governor.snapshot().leased_bytes() < held,
        "the leases are back"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preload_that_fails_ends_the_threads_of_the_models_it_loaded() {
    // The start that refuses ends the process; a model thread still dropping its TensorRT engine
    // then races the library's exit teardown. A failed preload leaves nothing loaded.
    let c = card(8 * MIB, &["stub_a"]);
    let repo = c.repo.clone();
    let refused = tokio::task::spawn_blocking(move || {
        repo.preload(&["stub_a".to_owned(), "missing".to_owned()])
    })
    .await
    .expect("the preload ran")
    .expect_err("the second model is unknown");
    assert_eq!(refused.model, "missing");
    assert_eq!(
        c.registry.state(&ModelId::new("stub_a")),
        Some(ResidencyState::Unloaded),
        "the first model's thread ended before the refusal returned"
    );
    assert_eq!(
        c.governor.snapshot().leased_bytes(),
        0,
        "its memory is back"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_later_start_step_that_fails_ends_every_model_thread_and_a_good_start_keeps_them() {
    let c = card(8 * MIB, &["stub_a"]);
    let repo = c.repo.clone();
    tokio::task::spawn_blocking(move || {
        repo.preload(&["stub_a".to_owned()]).expect("loads");
        let kept: Result<u8, String> = repo.unload_on_error(Ok(7));
        assert_eq!(kept, Ok(7));
        assert!(
            repo.is_ready("stub_a"),
            "a good step leaves the models loaded"
        );
        let failed: Result<u8, String> = repo.unload_on_error(Err("frame pool".to_owned()));
        assert_eq!(failed, Err("frame pool".to_owned()));
    })
    .await
    .expect("ran");
    assert_eq!(
        c.registry.state(&ModelId::new("stub_a")),
        Some(ResidencyState::Unloaded)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_no_family_serves_is_refused_and_an_unknown_one_is_not_found() {
    let c = card(8 * MIB, &["other"]);
    assert!(matches!(
        c.repo.load("other").await,
        Err(RepositoryError::NotNative(_))
    ));
    assert!(matches!(
        c.repo.load("missing").await,
        Err(RepositoryError::NotFound(_))
    ));
    assert!(
        matches!(
            c.repo.load("../etc").await,
            Err(RepositoryError::NotFound(_))
        ),
        "a name is never a path"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unload_waits_for_the_calls_that_hold_the_model() {
    let c = card(8 * MIB, &["stub_a"]);
    c.repo.load("stub_a").await.expect("loads");
    let held = c
        .registry
        .acquire::<InferJob, ShapeKey>(&ModelId::new("stub_a"))
        .expect("a call holds the model");

    let repo = c.repo.clone();
    let unload = tokio::spawn(async move { repo.unload("stub_a").await });
    // the model turns to draining at once and stays there while the call holds it
    let mut state = String::new();
    for _ in 0..200 {
        state = row(&c.repo.index(false).await.unwrap(), "stub_a").1;
        if state == "UNLOADING" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(state, "UNLOADING");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!unload.is_finished(), "the unload waits for the call");
    assert!(
        c.registry
            .acquire::<InferJob, ShapeKey>(&ModelId::new("stub_a"))
            .is_err(),
        "no new call gets the model while it drains"
    );
    assert!(
        c.governor.snapshot().leased_bytes() > 0,
        "its memory is still held"
    );

    drop(held);
    unload
        .await
        .expect("joins")
        .expect("unloads once the call ended");
    assert_eq!(
        row(&c.repo.index(false).await.unwrap(), "stub_a").1,
        "UNAVAILABLE"
    );
    // the model's leases are gone with it
    assert_eq!(c.governor.snapshot().leased_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_beyond_the_budget_is_refused_with_the_arithmetic_and_the_index_says_why() {
    // a workspace of 4000 bytes does not fit 3000 bytes
    let c = card(3000, &["stub_a"]);
    let refused = c.repo.load("stub_a").await.expect_err("over budget");
    let RepositoryError::OverBudget(ref why) = refused else {
        panic!("expected an over-budget refusal, got {refused:?}");
    };
    assert!(why.contains("4000") && why.contains("3000"), "{why}");
    assert_eq!(
        c.governor.snapshot().leased_bytes(),
        0,
        "nothing stays leased"
    );
    let (_, state, reason) = row(&c.repo.index(false).await.unwrap(), "stub_a");
    assert_eq!(state, "UNAVAILABLE");
    assert!(reason.contains("4000"), "{reason}");
    assert_eq!(tonic::Status::from(refused).code(), Code::ResourceExhausted);
}

/// A family whose load makes the context a range engine's load makes first ([`RangeProbe`]), on
/// the fake `TensorRT`.
struct Probing(Engine, Arc<RangePlan>);

impl ModelBuilder<FakeDevice> for Probing {
    type Model = StubModel<FakeDevice>;

    fn build(&self, _ctx: &LoadContext<'_, FakeDevice>) -> Result<Self::Model, LoadError> {
        RangeProbe::new(&self.0, &self.1, STREAM)?;
        Err(LoadError::Failed("the context was made".to_owned()))
    }
}

impl Families<FakeDevice> for Probing {
    fn load(
        &self,
        registry: &ModelRegistry<FakeDevice>,
        request: LoadRequest<'_>,
    ) -> Result<(), FamilyError> {
        let builder = Self(self.0.clone(), Arc::clone(&self.1));
        registry
            .load(&ModelId::new(request.name), builder, request.batcher)
            .map_err(FamilyError::Registry)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_whose_engine_context_the_governor_refuses_is_resource_exhausted() {
    let record = range_tests::record(false, 16);
    let (fake, engine) = range_tests::fake_engine(&record, FakeRows::WidthOver(8));
    fake.context_memory(1 << 40);
    let families = Probing(engine, range_tests::rec_plan());
    let c = card_with(8 * MIB, &["stub_a"], |_, _| Arc::new(families));
    let refused = c.repo.load("stub_a").await.expect_err("no room");
    let RepositoryError::OverBudget(ref why) = refused else {
        panic!("expected an over-budget refusal, got {refused:?}");
    };
    assert!(why.contains("1099511627776"), "{why}");
    let (_, state, reason) = row(&c.repo.index(false).await.unwrap(), "stub_a");
    assert_eq!(state, "UNAVAILABLE");
    assert!(reason.contains("1099511627776"), "{reason}");
    assert_eq!(tonic::Status::from(refused).code(), Code::ResourceExhausted);
}

/// Milliseconds since the epoch, as `last_inference` counts them.
/// Holds card memory beside the repository: gives back what it holds when asked, after `before`.
#[derive(Default)]
struct Beside {
    held: Mutex<Option<Lease>>,
    asked: AtomicUsize,
    before: Mutex<Option<Receiver<()>>>,
}

impl Beside {
    fn holding(governor: &EvictingGovernor, bytes: u64) -> Arc<Self> {
        let lease = governor.lease_weights(&ModelId::new("segmenter"), bytes);
        Arc::new(Self {
            held: Mutex::new(Some(lease.expect("fits"))),
            ..Self::default()
        })
    }

    fn asked(&self) -> usize {
        self.asked.load(Ordering::SeqCst)
    }
}

impl GiveBack for Beside {
    fn give_back(&self) -> bool {
        self.asked.fetch_add(1, Ordering::SeqCst);
        let gate = self.before.lock().expect("the gate").take();
        if let Some(go) = gate {
            go.recv_timeout(Duration::from_secs(10)).expect("let go");
        }
        self.held.lock().expect("the lease").take().is_some()
    }
}

/// [`card`] that counts how often its families are asked to load.
fn counted(budget: u64, models: &[&str]) -> (Card, Arc<AtomicUsize>) {
    struct Counted(OnlyStubs, Arc<AtomicUsize>);
    impl Families<FakeDevice> for Counted {
        fn load(
            &self,
            registry: &ModelRegistry<FakeDevice>,
            request: LoadRequest<'_>,
        ) -> Result<(), FamilyError> {
            self.1.fetch_add(1, Ordering::SeqCst);
            self.0.load(registry, request)
        }
    }
    let loads = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&loads);
    let card = card_with(budget, models, move |gov, metrics| {
        let stubs = StubFamilies::new(Arc::clone(gov), metrics.clone()).leasing(4000);
        Arc::new(Counted(OnlyStubs(stubs), count))
    });
    (card, loads)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_the_ledger_refuses_asks_for_the_memory_beside_and_is_tried_once_more() {
    let (c, loads) = counted(8000, &["stub_a"]);
    let beside = Beside::holding(&c.governor, 6000);
    c.repo.beside(beside.clone());
    c.repo.load("stub_a").await.expect("loads");
    assert_eq!((beside.asked(), loads.load(Ordering::SeqCst)), (1, 2));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_that_still_does_not_fit_is_refused_after_one_more_try() {
    // the card is too small for the model however much comes back
    let (c, loads) = counted(3000, &["stub_a"]);
    let beside = Beside::holding(&c.governor, 2000);
    c.repo.beside(beside.clone());
    let refused = c.repo.load("stub_a").await;
    assert!(
        matches!(refused, Err(RepositoryError::OverBudget(_))),
        "{refused:?}"
    );
    assert_eq!((beside.asked(), loads.load(Ordering::SeqCst)), (1, 2));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_is_tried_once_where_nothing_comes_back_or_the_ledger_did_not_refuse_it() {
    let (c, loads) = counted(3000, &["stub_a", "other"]);
    let beside = Arc::new(Beside::default());
    c.repo.beside(beside.clone());
    let other = c.repo.load("other").await;
    assert!(
        matches!(other, Err(RepositoryError::NotNative(_))),
        "{other:?}"
    );
    assert_eq!(beside.asked(), 0);
    c.repo.load("stub_a").await.expect_err("no room");
    assert_eq!((beside.asked(), loads.load(Ordering::SeqCst)), (1, 2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn other_calls_go_on_while_a_load_waits_for_the_memory_beside() {
    let (c, _) = counted(8000, &["stub_a", "stub_b"]);
    c.repo.load("stub_b").await.expect("loads");
    let beside = Beside::holding(&c.governor, 2000);
    let (go, gate) = channel();
    *beside.before.lock().expect("the gate") = Some(gate);
    c.repo.beside(beside.clone());
    let waiting = tokio::spawn({
        let repo = c.repo.clone();
        async move { repo.load("stub_a").await }
    });
    while beside.asked() == 0 {
        tokio::task::yield_now().await;
    }
    let served = async {
        c.repo.index(false).await.expect("index");
        assert!(c.repo.is_ready("stub_b"));
        c.repo.tensor_model("stub_b").await.expect("a table");
        c.repo.unload("stub_b").await.expect("unloads");
        c.repo.load("stub_b").await.expect("loads again");
    };
    tokio::time::timeout(Duration::from_secs(5), served)
        .await
        .expect("nothing is held over the wait");
    go.send(()).expect("it waits");
    waiting.await.expect("ends").expect("loads");
}

fn now_ms() -> u64 {
    let since = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("after the epoch");
    u64::try_from(since.as_millis()).expect("fits")
}

/// One call of `name` through the registry's handle, as the in-process filling submits it, answered.
async fn answer_one_call(registry: &ModelRegistry<FakeDevice>, name: &str) {
    let handle = registry
        .acquire::<InferJob, ShapeKey>(&ModelId::new(name))
        .expect("loaded");
    let inputs = vec![InputSpan {
        name: "images".into(),
        datatype: "UINT8".into(),
        shape: vec![1, 3, 640, 640],
        addr: 0x1000,
        len: 3 * 640 * 640,
        host: None,
    }];
    let key = ShapeKey::of(&inputs);
    let (job, answer, _flight) = InferJob::new(1, inputs, Vec::new(), None);
    handle
        .submit(Submission {
            class: Class::Interactive,
            fairness: FairnessKey([1; 16]),
            key,
            rows: NonZeroU32::MIN,
            delay: Some(Duration::ZERO),
            deadline: None,
            item: job,
        })
        .expect("queued");
    answer.await.expect("answered").expect("no fault");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_statistics_say_when_a_model_last_answered_or_else_when_it_was_loaded() {
    let c = card(8 * MIB, &["stub_a"]);
    let last_use =
        || async { c.repo.statistics("stub_a").await.expect("statistics")[0].last_inference };
    assert_eq!(last_use().await, 0, "never loaded");

    let before_load = now_ms();
    c.repo.load("stub_a").await.expect("loads");
    let loaded = last_use().await;
    assert!(
        (before_load..=now_ms()).contains(&loaded),
        "loaded and never called: {loaded}, the load began at {before_load}"
    );

    tokio::time::sleep(Duration::from_millis(5)).await;
    let before_call = now_ms();
    answer_one_call(&c.registry, "stub_a").await;
    let answered = last_use().await;
    assert!(
        (before_call..=now_ms()).contains(&answered),
        "the call's time: {answered}, the call began at {before_call}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_config_outside_the_subset_or_under_the_wrong_name_refuses_the_load() {
    let c = card(8 * MIB, &["stub_a", "stub_b"]);
    let dir = c.dir.path();
    std::fs::write(
        dir.join("stub_a/config.pbtxt"),
        CONFIG.replace("NAME", "stub_a") + "model_warmup [ { name: \"w\" batch_size: 1 } ]\n",
    )
    .expect("write");
    let why = c.repo.load("stub_a").await.expect_err("outside the subset");
    assert!(
        matches!(why, RepositoryError::Invalid(ref m) if m.contains("model_warmup")),
        "{why}"
    );
    std::fs::write(
        dir.join("stub_b/config.pbtxt"),
        CONFIG.replace("NAME", "stub_c"),
    )
    .expect("write");
    assert!(matches!(
        c.repo.load("stub_b").await,
        Err(RepositoryError::Invalid(_))
    ));
}

fn front_over(c: &Card) -> Front<StubPipeline> {
    let config = FrontConfig {
        max_in_flight: 4,
        request_deadline_seconds: 30.0,
    };
    Front::with_repository(
        Arc::new(StubPipeline::new(None)),
        Metrics::new(),
        config,
        Arc::new(c.repo.clone()),
    )
    .0
}

#[tokio::test(flavor = "multi_thread")]
async fn the_front_answers_the_repository_calls_and_the_readiness_of_a_loaded_model() {
    let c = card(8 * MIB, &["stub_a"]);
    let front = front_over(&c);
    let ready = |name: &str| ModelReadyRequest {
        name: name.into(),
        version: String::new(),
    };
    assert!(
        !front
            .model_ready(Request::new(ready("stub_a")))
            .await
            .unwrap()
            .into_inner()
            .ready
    );

    front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: "stub_a".into(),
            ..Default::default()
        }))
        .await
        .expect("loads");
    assert!(
        front
            .model_ready(Request::new(ready("stub_a")))
            .await
            .unwrap()
            .into_inner()
            .ready
    );

    let index = front
        .repository_index(Request::new(RepositoryIndexRequest::default()))
        .await
        .expect("index")
        .into_inner();
    assert_eq!(
        (
            index.models[0].name.as_str(),
            index.models[0].state.as_str()
        ),
        ("stub_a", "READY")
    );

    let config = front
        .model_config(Request::new(ModelConfigRequest {
            name: "stub_a".into(),
            version: String::new(),
        }))
        .await
        .expect("config")
        .into_inner()
        .config
        .expect("a config");
    assert_eq!((config.name.as_str(), config.max_batch_size), ("stub_a", 4));

    let stats = front
        .model_statistics(Request::new(ModelStatisticsRequest {
            name: "stub_a".into(),
            version: String::new(),
        }))
        .await
        .expect("statistics")
        .into_inner();
    assert_eq!(stats.model_stats[0].name, "stub_a");

    front
        .repository_model_unload(Request::new(RepositoryModelUnloadRequest {
            model_name: "stub_a".into(),
            ..Default::default()
        }))
        .await
        .expect("unloads");
    assert!(
        !front
            .model_ready(Request::new(ready("stub_a")))
            .await
            .unwrap()
            .into_inner()
            .ready
    );

    let missing = front
        .model_config(Request::new(ModelConfigRequest {
            name: "nope".into(),
            version: String::new(),
        }))
        .await
        .expect_err("unknown");
    assert_eq!(missing.code(), Code::NotFound);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shipped_model_reports_the_batch_limit_its_calls_get_not_an_older_file() {
    let name = "arcface_w600k_r50_uint8";
    let c = card(8 * MIB, &[name]);
    let front = front_over(&c);
    // the file says 4 (an older install); the contract the calls are held to says 32
    let config = front
        .model_config(Request::new(ModelConfigRequest {
            name: name.into(),
            version: String::new(),
        }))
        .await
        .expect("config")
        .into_inner()
        .config
        .expect("a config");
    assert_eq!(config.max_batch_size, 32);
}

/// The front of a stub engine, built as `main` builds it: the repository is the stub pipeline's.
pub(super) fn stub_front(dir: &std::path::Path, preload: &[String]) -> Front<StubPipeline> {
    let metrics = Metrics::new();
    let repository = stub_repository(dir, preload, &metrics.models).expect("a stub repository");
    let pipeline = Arc::new(StubPipeline::new(None).with_repository(Arc::new(repository)));
    let repository = pipeline.repository().expect("the stub serves one");
    Front::with_repository(
        pipeline,
        metrics,
        FrontConfig {
            max_in_flight: 4,
            request_deadline_seconds: 30.0,
        },
        repository,
    )
    .0
}

#[tokio::test(flavor = "multi_thread")]
async fn the_stub_engine_serves_the_repository_calls_over_the_same_repository_as_the_real_one() {
    let c = card(8 * MIB, &["stub_a", "other"]);
    let front = stub_front(c.dir.path(), &[]);
    let ready = |name: &str| ModelReadyRequest {
        name: name.into(),
        version: String::new(),
    };
    let is_ready = |name: &'static str| {
        let front = &front;
        async move {
            front
                .model_ready(Request::new(ready(name)))
                .await
                .unwrap()
                .into_inner()
                .ready
        }
    };
    let index = front
        .repository_index(Request::new(RepositoryIndexRequest::default()))
        .await
        .expect("index")
        .into_inner();
    let listed: Vec<(&str, &str)> = index
        .models
        .iter()
        .map(|m| (m.name.as_str(), m.state.as_str()))
        .collect();
    assert_eq!(
        listed,
        [("other", "UNAVAILABLE"), ("stub_a", "UNAVAILABLE")],
        "nothing loaded yet"
    );
    assert!(!is_ready("stub_a").await);

    // any model of the repository loads: the stub family has no file to read
    for model in ["stub_a", "other"] {
        front
            .repository_model_load(Request::new(RepositoryModelLoadRequest {
                model_name: model.into(),
                ..Default::default()
            }))
            .await
            .expect("loads");
    }
    assert!(is_ready("stub_a").await && is_ready("other").await);
    let ready_only = front
        .repository_index(Request::new(RepositoryIndexRequest {
            ready: true,
            ..Default::default()
        }))
        .await
        .expect("index")
        .into_inner();
    assert_eq!(ready_only.models.len(), 2);
    let config = front
        .model_config(Request::new(ModelConfigRequest {
            name: "stub_a".into(),
            version: String::new(),
        }))
        .await
        .expect("config")
        .into_inner()
        .config
        .expect("a config");
    assert_eq!(config.name, "stub_a");

    let again = front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: "stub_a".into(),
            ..Default::default()
        }))
        .await
        .expect_err("loaded already");
    assert_eq!(again.code(), Code::FailedPrecondition);

    front
        .repository_model_unload(Request::new(RepositoryModelUnloadRequest {
            model_name: "stub_a".into(),
            ..Default::default()
        }))
        .await
        .expect("unloads");
    assert!(!is_ready("stub_a").await && is_ready("other").await);
    let missing = front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: "nope".into(),
            ..Default::default()
        }))
        .await
        .expect_err("unknown");
    assert_eq!(missing.code(), Code::NotFound);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_stub_engines_preload_list_is_loaded_before_it_serves_and_an_unknown_model_refuses_it()
{
    let c = card(8 * MIB, &["stub_a", "stub_b"]);
    let front = stub_front(c.dir.path(), &["stub_b".to_owned()]);
    let ready = |name: &str| ModelReadyRequest {
        name: name.into(),
        version: String::new(),
    };
    assert!(
        front
            .model_ready(Request::new(ready("stub_b")))
            .await
            .unwrap()
            .into_inner()
            .ready
    );
    assert!(
        !front
            .model_ready(Request::new(ready("stub_a")))
            .await
            .unwrap()
            .into_inner()
            .ready,
        "only the listed model"
    );
    let refused = stub_repository(
        c.dir.path(),
        &["missing".to_owned()],
        &Metrics::new().models,
    )
    .err()
    .expect("refused");
    assert!(
        matches!(&refused, StartError::Preload(p) if p.model == "missing"),
        "{refused}"
    );
    assert!(refused.to_string().contains("preload missing"), "{refused}");
}

#[tokio::test]
async fn a_front_without_a_repository_answers_unimplemented() {
    let front = Front::new(
        Arc::new(StubPipeline::new(None)),
        Metrics::new(),
        FrontConfig {
            max_in_flight: 1,
            request_deadline_seconds: 30.0,
        },
    )
    .0;
    let status = front
        .repository_index(Request::new(RepositoryIndexRequest::default()))
        .await
        .expect_err("no repository");
    assert_eq!(status.code(), Code::Unimplemented);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tensor_model_of_the_contract_answers_only_while_the_repository_has_it_loaded() {
    let name = "yolo26_small_trt";
    let c = card(8 * MIB, &[name]);
    let front = stub_front(c.dir.path(), &[]);
    let ready = || async {
        front
            .model_ready(Request::new(ModelReadyRequest {
                name: name.into(),
                version: String::new(),
            }))
            .await
            .unwrap()
            .into_inner()
            .ready
    };
    let call = || ModelInferRequest {
        model_name: name.into(),
        inputs: vec![InferInputTensor {
            name: "images".into(),
            datatype: "UINT8".into(),
            shape: vec![1, 3, 640, 640],
            ..Default::default()
        }],
        raw_input_contents: vec![bytes::Bytes::from(vec![7u8; 3 * 640 * 640])],
        ..Default::default()
    };
    assert!(!ready().await, "not loaded");
    let refused = front
        .model_infer(let_in(call()))
        .await
        .expect_err("not loaded");
    assert_eq!(refused.code(), Code::Unavailable);

    front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: name.into(),
            ..Default::default()
        }))
        .await
        .expect("loads");
    assert!(ready().await, "loaded");
    let answered = front
        .model_infer(let_in(call()))
        .await
        .expect("answers")
        .into_inner();
    assert_eq!(answered.outputs[0].shape, [1, 300, 6]);
}
