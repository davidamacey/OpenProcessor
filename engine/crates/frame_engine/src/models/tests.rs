//! The in-process filling on a fake card with the stub family (and a gated one, to hold a unit
//! open): the answers against the model server's, routing, overload, cancellation and the series.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant as StdInstant};

use gpu_frame::{CallError, InferCall, ModelCalls, OutputTensor};
use gpu_runtime::fake::{FakeDevice, FakeEvent, FakeProbe};
use gpu_runtime::{
    EvictingGovernor, Fault, JobError, LoadContext, LoadError, Model, ModelBuilder, ModelId,
    ModelRegistry, NoSink, PinnedPool, PlanError, RuntimeSettings, ScratchArena, ScratchSlot,
    VramBudget, WeightStore,
};
use gpu_sched::{Batch, BatcherConfig, Class, FairnessKey, SystemClock};
use tokio::time::Instant;

use super::clip::ClipBuilder;
use super::identity_text::{IdentityTextBuilder, IdentityTextError};
use super::in_process::{Queueing, job_refusal};
use super::job::{InferJob, InputSpan, Outputs, Ready, ShapeKey, rows};
use super::pe::{PeBuilder, PeError};
use super::stub::{StubBuilder, StubOutput, StubSpec, answer};
use super::{DeviceEvent, InProcess, Metered, ModelEvents, Residents, Routed};
use crate::metrics::Metrics;

const MIB: u64 = 1 << 20;

fn spec() -> StubSpec {
    StubSpec {
        outputs: vec![
            StubOutput {
                name: "output0".into(),
                datatype: "FP32".into(),
                trailing: vec![4, 2],
            },
            StubOutput {
                name: "mask".into(),
                datatype: "UINT8".into(),
                trailing: vec![3],
            },
        ],
        scratch_per_job: 1000,
    }
}

fn batcher(max_queue_size: usize) -> BatcherConfig {
    BatcherConfig {
        preferred_batch_sizes: vec![],
        max_batch: 4,
        max_queue_delay: Duration::from_millis(2),
        max_queue_size,
    }
}

struct Card {
    registry: ModelRegistry<FakeDevice>,
    process: Arc<InProcess<FakeDevice>>,
    metrics: Arc<Metrics>,
    dev: Arc<FakeDevice>,
    governor: Arc<EvictingGovernor>,
}

fn card() -> Card {
    let dev = Arc::new(FakeDevice::new(8 * MIB, 8 * MIB));
    let metrics = Metrics::new();
    let budget = VramBudget {
        budget_bytes: 8 * MIB,
        headroom_bytes: 0,
        reserved_external_bytes: 0,
    };
    let gov = Arc::new(
        EvictingGovernor::new(budget, Arc::new(FakeProbe::new(8 * MIB, 8 * MIB)))
            .expect("a budget")
            .with_events(Arc::new(ModelEvents(metrics.models.clone()))),
    );
    let governor = Arc::clone(&gov);
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 64, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&dev),
        Arc::clone(&gov),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(1),
    ));
    let arena = ScratchArena::new(Arc::clone(&dev), Arc::clone(&gov), 1).expect("arena");
    let registry = ModelRegistry::new(
        Arc::clone(&dev),
        Arc::clone(&gov),
        Arc::clone(&weights),
        arena.clone(),
        Arc::new(SystemClock),
        RuntimeSettings {
            slot_wait: Duration::from_secs(10),
            resize_wait: Duration::from_millis(500),
            setup_timeout: Duration::from_secs(5),
            shutdown_timeout: Duration::from_secs(5),
        },
    );
    let process = Arc::new(InProcess::new(
        registry.clone(),
        Residents {
            governor: gov,
            weights,
            arena,
        },
        Duration::from_secs(10),
        Queueing::default(),
    ));
    Card {
        registry,
        process,
        metrics,
        dev,
        governor,
    }
}

fn load_stub(c: &Card, name: &str) {
    c.registry
        .load(
            &ModelId::new(name),
            Metered::new(StubBuilder::new(spec()), name, c.metrics.models.clone()),
            batcher(8),
        )
        .expect("the stub loads");
}

fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(30)
}

/// The call of `model` for `outputs`, with no input (the stub reads none).
async fn infer<C: ModelCalls>(
    c: &C,
    model: &str,
    outputs: &[&str],
) -> Result<Vec<OutputTensor>, CallError> {
    c.infer(InferCall {
        model,
        inputs: &[],
        outputs,
        deadline: deadline(),
    })
    .await
}

/// The in-process filling shared with the test, as the engine holds it beside the server.
struct Shared(Arc<InProcess<FakeDevice>>);

impl ModelCalls for Shared {
    fn infer<'a>(
        &'a self,
        call: InferCall<'a>,
    ) -> impl std::future::Future<Output = Result<Vec<OutputTensor>, CallError>> + Send + 'a {
        self.0.infer(call)
    }
}

/// The model server's filling as the stub stands in for it: the same numbers, counted calls.
struct Server {
    spec: StubSpec,
    calls: AtomicUsize,
}

impl ModelCalls for Server {
    async fn infer<'a>(&'a self, call: InferCall<'a>) -> Result<Vec<OutputTensor>, CallError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let wanted: Vec<String> = call.outputs.iter().map(|o| (*o).to_owned()).collect();
        let rows = call
            .inputs
            .first()
            .and_then(|i| i.shape.first().copied())
            .unwrap_or(1);
        answer(&self.spec, rows, &wanted).map_err(|e| CallError::Model {
            code: "Internal".into(),
            message: e.to_string(),
        })
    }
}

fn server() -> Server {
    Server {
        spec: spec(),
        calls: AtomicUsize::new(0),
    }
}

#[tokio::test]
async fn the_in_process_answer_is_the_model_servers_for_the_same_call() {
    let c = card();
    load_stub(&c, "det");
    let old = server();
    for outputs in [&["output0"][..], &["mask", "output0"]] {
        let native = infer(&*c.process, "det", outputs)
            .await
            .expect("in process");
        assert_eq!(native, infer(&old, "det", outputs).await.expect("server"));
    }
}

#[tokio::test]
async fn routed_sends_each_model_to_its_filling_and_both_answer_alike() {
    let c = card();
    load_stub(&c, "det");
    let routed = Routed::new(Shared(Arc::clone(&c.process)), server(), ["det".to_owned()]);
    assert!(routed.is_native("det") && !routed.is_native("pe"));
    let through_routed = infer(&routed, "det", &["output0", "mask"])
        .await
        .expect("native");
    assert_eq!(
        routed.server().calls.load(Ordering::SeqCst),
        0,
        "det stayed in process"
    );
    let from_server = infer(routed.server(), "det", &["output0", "mask"])
        .await
        .expect("server");
    assert_eq!(
        through_routed, from_server,
        "the same answer through either filling"
    );
    // a model off the list goes to the server, which the in-process runtime does not even load
    let other = infer(&routed, "pe", &["output0"])
        .await
        .expect("server model");
    assert_eq!(other.len(), 1);
    assert_eq!(routed.server().calls.load(Ordering::SeqCst), 2);
    let asked = infer(&*c.process, "pe", &["output0"])
        .await
        .expect_err("not loaded here");
    assert!(
        matches!(&asked, CallError::Model { code, .. } if code == "NotFound"),
        "{asked:?}"
    );
}

#[tokio::test]
async fn a_batch_of_rows_is_answered_by_rows() {
    let c = card();
    load_stub(&c, "det");
    let input = |rows: i64| InputSpan {
        name: "images".into(),
        datatype: "UINT8".into(),
        shape: vec![rows, 3, 2, 2],
        addr: 0x1000,
        len: usize::try_from(rows).expect("rows") * 12,
    };
    let got = c
        .process
        .call(
            "det",
            vec![input(3)],
            vec!["output0".into()],
            deadline(),
            Queueing::default(),
            None,
        )
        .await
        .expect("answers");
    let want = answer(&spec(), 3, &["output0".to_owned()]).expect("reference");
    assert_eq!(got, want);
    assert_eq!(got[0].shape, [3, 4, 2]);
    // bytes that do not fill the shape are the model's refusal, not a read past the slot
    let mut short = input(3);
    short.len -= 1;
    let refused = c
        .process
        .call(
            "det",
            vec![short],
            vec!["output0".into()],
            deadline(),
            Queueing::default(),
            None,
        )
        .await
        .expect_err("short input");
    assert!(
        matches!(&refused, CallError::Model { code, message } if code == "Internal" && message.contains("input")),
        "{refused:?}"
    );
}

#[tokio::test]
async fn a_call_with_nothing_left_of_its_deadline_is_not_queued() {
    let c = card();
    load_stub(&c, "det");
    let late = c
        .process
        .infer(InferCall {
            model: "det",
            inputs: &[],
            outputs: &["output0"],
            deadline: Instant::now(),
        })
        .await;
    assert_eq!(late, Err(CallError::Deadline));
    let text = c.metrics.render();
    assert!(
        !text.contains("model_inference_count_total{"),
        "nothing ran: {text}"
    );
}

/// A model that holds each unit until the test lets it go.
struct Gate {
    entered: Mutex<Sender<()>>,
    open: Arc<(Mutex<bool>, Condvar)>,
    finished: Arc<AtomicUsize>,
}

struct GateModel(Gate);

impl Model<FakeDevice> for GateModel {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(
        &mut self,
        _scratch: &mut ScratchSlot<FakeDevice>,
        batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Vec<Outputs>, Fault> {
        let _ = self
            .0
            .entered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .send(());
        let (lock, cv) = &*self.0.open;
        let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        let (opened, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(10), |open| !*open)
            .unwrap_or_else(PoisonError::into_inner);
        if !*opened {
            return Err(Fault::Failed("the test never opened the gate".into()));
        }
        self.0
            .finished
            .fetch_add(batch.items.len(), Ordering::SeqCst);
        batch
            .items
            .iter()
            .map(|i| {
                answer(&spec(), rows(&i.item.inputs), &i.item.outputs)
                    .map_err(|e| Fault::Failed(e.to_string()))
            })
            .collect()
    }
}

struct GateBuilder {
    entered: Sender<()>,
    open: Arc<(Mutex<bool>, Condvar)>,
    finished: Arc<AtomicUsize>,
}

impl ModelBuilder<FakeDevice> for GateBuilder {
    type Model = GateModel;

    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        Ok(1000 * u64::from(batch_size))
    }

    fn build(&self, _ctx: &LoadContext<'_, FakeDevice>) -> Result<GateModel, LoadError> {
        Ok(GateModel(Gate {
            entered: Mutex::new(self.entered.clone()),
            open: Arc::clone(&self.open),
            finished: Arc::clone(&self.finished),
        }))
    }
}

struct Held {
    entered: Receiver<()>,
    open: Arc<(Mutex<bool>, Condvar)>,
    finished: Arc<AtomicUsize>,
}

impl Held {
    fn open(&self) {
        let (lock, cv) = &*self.open;
        *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
        cv.notify_all();
    }
}

/// `held` loaded as a gated model with a queue of `queue` calls per class and one unit per call.
fn load_gated(c: &Card, name: &str, queue: usize) -> Held {
    let (entered_tx, entered) = mpsc::channel();
    let open = Arc::new((Mutex::new(false), Condvar::new()));
    let finished = Arc::new(AtomicUsize::new(0));
    let mut cfg = batcher(queue);
    cfg.max_batch = 1;
    c.registry
        .load(
            &ModelId::new(name),
            GateBuilder {
                entered: entered_tx,
                open: Arc::clone(&open),
                finished: Arc::clone(&finished),
            },
            cfg,
        )
        .expect("the gated model loads");
    Held {
        entered,
        open,
        finished,
    }
}

fn spawn_call(
    c: &Card,
    model: &'static str,
) -> tokio::task::JoinHandle<Result<Vec<OutputTensor>, CallError>> {
    let process = Arc::clone(&c.process);
    tokio::spawn(async move { infer(&*process, model, &["output0"]).await })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_queue_answers_overload_with_a_retry_hint_and_the_rest_still_answer() {
    let c = card();
    let held = load_gated(&c, "gate", 1);
    let running = spawn_call(&c, "gate");
    held.entered
        .recv_timeout(Duration::from_secs(5))
        .expect("the first unit runs");
    let queued = spawn_call(&c, "gate");
    // the second call takes the class's only place; the probe comes after it
    tokio::time::sleep(Duration::from_millis(100)).await;
    let probe = tokio::time::timeout(
        Duration::from_secs(2),
        infer(&*c.process, "gate", &["output0"]),
    )
    .await
    .expect("a full queue answers at once, it does not wait");
    let busy = probe.expect_err("the queue is full");
    assert!(matches!(busy, CallError::Overload { .. }), "{busy:?}");
    let CallError::Overload {
        retry_after,
        detail,
    } = &busy
    else {
        unreachable!("matched above")
    };
    assert!(!retry_after.is_zero(), "a hint to retry after");
    assert!(detail.contains("gate"), "{detail}");
    held.open();
    assert!(running.await.expect("joined").is_ok());
    assert!(queued.await.expect("joined").is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_dropped_in_the_queue_leaves_it() {
    let c = card();
    let held = load_gated(&c, "gate", 4);
    let running = spawn_call(&c, "gate");
    held.entered
        .recv_timeout(Duration::from_secs(5))
        .expect("the first unit runs");
    let queued = spawn_call(&c, "gate");
    tokio::time::sleep(Duration::from_millis(50)).await;
    queued.abort();
    let _ = queued.await;
    held.open();
    assert!(running.await.expect("joined").is_ok());
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        held.finished.load(Ordering::SeqCst),
        1,
        "the cancelled call never ran"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_dropped_while_its_unit_runs_waits_for_the_unit_before_it_lets_go() {
    let c = card();
    let held = load_gated(&c, "gate", 4);
    let opener = {
        let open = Arc::clone(&held.open);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(250));
            let (lock, cv) = &*open;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            cv.notify_all();
        })
    };
    let started = StdInstant::now();
    // the caller gives up after 40 ms; the unit has the input until 250 ms
    let gave_up = tokio::time::timeout(
        Duration::from_millis(40),
        infer(&*c.process, "gate", &["output0"]),
    )
    .await;
    assert!(gave_up.is_err(), "the unit was still held");
    assert!(
        started.elapsed() >= Duration::from_millis(200),
        "the drop waited for the unit: {:?}",
        started.elapsed()
    );
    assert_eq!(
        held.finished.load(Ordering::SeqCst),
        1,
        "the unit was over when the call let go"
    );
    opener.join().expect("opener");
}

#[test]
fn a_failed_unit_is_told_to_the_caller_by_what_it_means() {
    let retry = |e: JobError| match job_refusal("m", &e) {
        CallError::Overload { retry_after, .. } => !retry_after.is_zero(),
        _ => false,
    };
    assert!(retry(JobError::OutOfMemory), "no room on the card: retry");
    assert!(retry(JobError::ScratchBusy), "every slot busy: retry");
    assert_eq!(job_refusal("m", &JobError::Expired), CallError::Deadline);
    for e in [JobError::Failed("boom".into()), JobError::Panicked] {
        let refused = job_refusal("m", &e);
        assert!(
            matches!(&refused, CallError::Model { code, message } if code == "Internal" && message.starts_with("m: ")),
            "{refused:?}"
        );
    }
}

struct Counting(AtomicUsize);

impl Ready for Counting {
    fn wait(&self) -> Result<(), String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct Sticky;

impl Ready for Sticky {
    fn wait(&self) -> Result<(), String> {
        Err("sticky error 700".into())
    }
}

#[tokio::test]
async fn the_model_waits_for_the_writers_event_before_it_reads() {
    let c = card();
    load_stub(&c, "det");
    let call = || InferCall {
        model: "det",
        inputs: &[],
        outputs: &["output0"],
        deadline: deadline(),
    };
    let writer = Arc::new(Counting(AtomicUsize::new(0)));
    let ready: Arc<dyn Ready> = writer.clone();
    c.process
        .infer_with(call(), Queueing::default(), Some(ready))
        .await
        .expect("answers once the writer is done");
    assert_eq!(writer.0.load(Ordering::SeqCst), 1, "one wait per call");
    let refused = c
        .process
        .infer_with(call(), Queueing::default(), Some(Arc::new(Sticky)))
        .await
        .expect_err("a failed wait fails the call");
    assert!(
        matches!(&refused, CallError::Model { message, .. } if message.contains("sticky")),
        "{refused:?}"
    );
    // the backend's own events work as writers too
    let event: Arc<dyn Ready> = Arc::new(DeviceEvent::new(Arc::clone(&c.dev), FakeEvent(7)));
    c.process
        .infer_with(call(), Queueing::default(), Some(event))
        .await
        .expect("a device event");
}

#[tokio::test]
async fn the_class_and_the_fairness_key_of_a_call_reach_the_batcher() {
    let c = card();
    load_stub(&c, "det");
    let mine = Queueing {
        class: Class::Interactive,
        fairness: FairnessKey([7; 16]),
    };
    c.process
        .infer_with(
            InferCall {
                model: "det",
                inputs: &[],
                outputs: &["mask"],
                deadline: deadline(),
            },
            mine,
            None,
        )
        .await
        .expect("answers");
}

#[tokio::test]
async fn every_series_counts_what_the_models_did() {
    let c = card();
    load_stub(&c, "det");
    for _ in 0..3 {
        infer(&*c.process, "det", &["output0"])
            .await
            .expect("answers");
    }
    let models = ["det".to_owned()];
    c.process.sample(&c.metrics.models, &models);
    let text = c.metrics.render();
    for want in [
        "op_frame_engine_model_inference_count_total{model=\"det\"} 3",
        "op_frame_engine_model_loads_total{model=\"det\"} 1",
        "op_frame_engine_scratch_slots_busy 0",
        "op_frame_engine_weight_store_bytes 0",
    ] {
        assert!(text.contains(want), "{want} missing:\n{text}");
    }
    let execs = line_value(
        &text,
        "op_frame_engine_model_exec_count_total{model=\"det\"}",
    );
    assert!((1.0..=3.0).contains(&execs), "batches ran: {execs}");
    assert!(
        line_value(
            &text,
            "op_frame_engine_model_compute_seconds_total{model=\"det\"}"
        ) > 0.0
    );
    assert!(
        line_value(
            &text,
            "op_frame_engine_model_load_seconds_total{model=\"det\"}"
        ) >= 0.0
    );
    // the stub holds no weights, and the scratch arena's bytes are the arena's, not a model's
    assert_eq!(
        line_value(&text, "op_frame_engine_model_device_bytes{model=\"det\"}"),
        0.0
    );
    let _weights = c
        .governor
        .lease_weights(&ModelId::new("det"), 4096)
        .expect("a lease");
    c.process.sample(&c.metrics.models, &models);
    let text = c.metrics.render();
    assert_eq!(
        line_value(&text, "op_frame_engine_model_device_bytes{model=\"det\"}"),
        4096.0,
        "the weights leased to the model"
    );
    c.registry
        .unload(&ModelId::new("det"), Duration::from_secs(5))
        .expect("unloads");
    c.process.sample(&c.metrics.models, &models);
    let text = c.metrics.render();
    assert!(
        text.contains("op_frame_engine_model_unloads_total{model=\"det\"} 1"),
        "{text}"
    );
}

fn line_value(text: &str, series: &str) -> f64 {
    text.lines()
        .find_map(|l| l.strip_prefix(series))
        .and_then(|rest| rest.trim().parse().ok())
        .unwrap_or_else(|| panic!("{series} missing:\n{text}"))
}

// ---------------------------------------------------------------------------------------------
// The PE image encoder family (card P3.1): wiring only, so the tests are the memory plan it
// reports and the refusal it gives.

/// A PE manifest: the real model's attributes, or a small tower with the same structure when the
/// fake card's 8 MiB must hold its scratch.
fn pe_manifest(real: bool) -> vit_rs::manifest::Manifest {
    let (width, layers, heads, patch, pretrain, pool_heads, buckets) = if real {
        (1024, 24, 16, 14, 336, 8, [336, 224])
    } else {
        (64, 2, 1, 14, 28, 2, [28, 14])
    };
    vit_rs::manifest::Manifest::parse(
        &serde_json::json!({
            "name": "pe",
            "architecture": "pe",
            "scale": "core-l14-336",
            "input_shape": [3, pretrain, pretrain],
            "file": {"name": "model.safetensors", "sha256": "0".repeat(64)},
            "tensors": {},
            "verification": {"passed": true},
            "spec": {
                "family": "pe", "width": width, "layers": layers, "heads": heads, "mlp_ratio": 4.0,
                "patch_size": patch, "pretrain_image_size": pretrain, "output_dim": width,
                "pool_heads": pool_heads, "pool_mlp_ratio": 4.0, "ln_eps": 1e-5,
                "rope_theta": 10000.0, "use_cls_token": true, "use_abs_posemb": true,
                "use_rope2d": true, "pool_type": "attn", "ls_init_value": null,
                "buckets": buckets,
            },
        })
        .to_string(),
    )
    .expect("a PE manifest")
}

#[test]
fn the_pe_builder_reports_the_scratch_of_the_plan_of_its_bucket() {
    let manifest = pe_manifest(true);
    let scratch = |size: usize, batch: u32| {
        let builder = PeBuilder::new(&manifest, size).expect("a bucket");
        ModelBuilder::<FakeDevice>::scratch_bytes(&builder, batch).expect("a plan")
    };
    assert!(scratch(336, 1) > 0);
    assert!(
        scratch(336, 8) > scratch(336, 1),
        "a batch needs more than one image"
    );
    assert!(
        scratch(336, 4) > scratch(224, 4),
        "the 336 bucket has more tokens"
    );
}

#[test]
fn a_size_that_is_not_a_bucket_of_the_manifest_is_refused_at_construction() {
    let error = PeBuilder::new(&pe_manifest(true), 280).expect_err("not a bucket");
    assert!(matches!(
        error,
        PeError::Spec(vit_rs::SpecError::UnsupportedBucket { size: 280, .. })
    ));
}

#[test]
fn loading_a_pe_model_is_refused_until_the_device_session_is_wired() {
    let c = card();
    let builder = PeBuilder::new(&pe_manifest(false), 14).expect("a bucket");
    let error = c
        .registry
        .load(&ModelId::new("pe_crop_encoder"), builder, batcher(8))
        .expect_err("no wired device session");
    let text = error.to_string();
    assert!(
        text.contains("device session is not wired") && text.contains("model server"),
        "{text}"
    );
}

#[test]
fn loading_a_clip_tower_is_refused_until_the_device_session_is_wired() {
    let c = card();
    for (folder, model) in [
        ("tiny_mci", "mobileclip2_s2_image_encoder"),
        ("tiny_mc_text", "mobileclip2_s2_text_encoder"),
        ("tiny_pe_text", "pe_text_encoder"),
    ] {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures")
            .join(folder);
        let manifest = vit_rs::manifest::Manifest::read(&dir).expect("the fixture's model.json");
        let builder = ClipBuilder::new(&manifest).expect("a tower");
        let error = c
            .registry
            .load(&ModelId::new(model), builder, batcher(8))
            .expect_err("no wired device session");
        let text = error.to_string();
        assert!(
            text.contains("device session is not wired") && text.contains("model server"),
            "{folder}: {text}"
        );
    }
}

fn reader_manifest(architecture: &str) -> vit_rs::manifest::Manifest {
    let alphabet: Vec<String> = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
        .chars()
        .map(String::from)
        .collect();
    vit_rs::manifest::Manifest::parse(
        &serde_json::json!({
            "name": "identity_text_reader",
            "architecture": architecture,
            "scale": "cct-s-v2-global",
            "input_shape": [3, 64, 128],
            "class_names": alphabet,
            "file": {"name": "model.safetensors", "sha256": "0".repeat(64)},
            "tensors": {},
            "verification": {"passed": true},
            "spec": {
                "family": "cct", "input_channels": 3, "input_height": 64, "input_width": 128,
                "stem_channels": [48, 80, 96, 112], "patch": 2, "grid_height": 16,
                "grid_width": 32, "tokens": 512, "width": 112, "heads": 2, "mlp_ratio": 1.0,
                "layers": 5, "post_layers": 3, "reducer_heads": 4, "slots": 10, "classes": 37,
                "pad_char": "_",
            },
        })
        .to_string(),
    )
    .expect("a reader manifest")
}

#[test]
fn the_identity_text_builder_reports_the_scratch_of_its_plan_and_a_batch_needs_more() {
    let builder = IdentityTextBuilder::new(&reader_manifest("cct")).expect("a reader");
    let scratch =
        |batch: u32| ModelBuilder::<FakeDevice>::scratch_bytes(&builder, batch).expect("a plan");
    assert!(scratch(1) > 0);
    assert!(scratch(8) > scratch(1), "a batch needs more than one crop");
}

#[test]
fn a_manifest_that_is_not_the_reader_is_refused_at_construction() {
    let error = IdentityTextBuilder::new(&reader_manifest("pe")).expect_err("not a reader");
    assert!(matches!(
        error,
        IdentityTextError::Spec(vit_rs::SpecError::UnknownArchitecture(_))
    ));
}

#[test]
fn loading_the_reader_is_refused_until_the_device_session_is_wired() {
    let c = card();
    let builder = IdentityTextBuilder::new(&reader_manifest("cct")).expect("a reader");
    let error = c
        .registry
        .load(&ModelId::new("identity_text_reader"), builder, batcher(8))
        .expect_err("no wired device session");
    let text = error.to_string();
    assert!(
        text.contains("device session is not wired") && text.contains("model server"),
        "{text}"
    );
}
