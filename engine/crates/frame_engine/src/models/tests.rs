//! The in-process filling on a fake card with the stub family (and a gated one, to hold a unit
//! open): the answers against the model server's, routing, overload, cancellation and the series.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant as StdInstant};

use gpu_frame::{CallError, InferCall, ModelCalls, OutputTensor};
use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{
    EvictingGovernor, Fault, JobError, LoadContext, LoadError, Model, ModelBuilder, ModelId,
    ModelRegistry, NoSink, PinnedPool, RuntimeSettings, VramBudget, WeightStore,
};
use gpu_sched::{Batch, BatcherConfig, Class, FairnessKey, SystemClock};
use tokio::time::Instant;

use super::in_process::{Queueing, job_refusal};
use super::job::{EventHandle, Handoff, InferJob, InputSpan, Outputs, ShapeKey, rows};
use super::stub::{StubBuilder, StubOutput, StubSpec, answer};
use super::wired::{Forward, SessionPlan, WiredBuilder, Wiring, first_inputs, fp32};
use super::{InProcess, Metered, ModelEvents, Residents, Routed};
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
        workspace_bytes: 0,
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
    governor: Arc<EvictingGovernor>,
}

fn card() -> Card {
    card_of(8 * MIB)
}

/// A fake card with `bytes` of memory and a ledger over all of it.
fn card_of(bytes: u64) -> Card {
    let dev = Arc::new(FakeDevice::new(bytes, bytes));
    let metrics = Metrics::new();
    let budget = VramBudget {
        budget_bytes: bytes,
        headroom_bytes: 0,
        reserved_external_bytes: 0,
    };
    let gov = Arc::new(
        EvictingGovernor::new(budget, Arc::new(FakeProbe::new(bytes, bytes)))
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
    let registry = ModelRegistry::new(
        Arc::clone(&dev),
        Arc::clone(&gov),
        Arc::clone(&weights),
        Arc::new(SystemClock),
        RuntimeSettings {
            setup_timeout: Duration::from_secs(5),
            shutdown_timeout: Duration::from_secs(5),
        },
    );
    let process = Arc::new(InProcess::new(
        registry.clone(),
        Residents {
            governor: gov,
            weights,
        },
        Duration::from_secs(10),
        Queueing::default(),
    ));
    Card {
        registry,
        process,
        metrics,
        governor,
    }
}

fn load_stub(c: &Card, name: &str) {
    c.registry
        .load(
            &ModelId::new(name),
            Metered::new(
                StubBuilder::new(spec(), Arc::clone(&c.governor)),
                name,
                c.metrics.models.clone(),
            ),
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

impl super::Holds for Shared {
    fn holds(&self, model: &str) -> bool {
        self.0.holds(model)
    }
}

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

#[test]
fn routed_serves_in_process_a_model_loaded_after_it_was_built() {
    let c = card();
    let routed = Routed::new(Shared(Arc::clone(&c.process)), server(), ["det".to_owned()]);
    assert!(!routed.is_native("promoted"), "not loaded: the server's");
    load_stub(&c, "promoted");
    assert!(
        routed.is_native("promoted"),
        "a promoted model is held by the runtime"
    );
    assert!(!routed.is_native("pe"));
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
        host: None,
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

    fn run(&mut self, batch: &Batch<InferJob, ShapeKey>) -> Result<Vec<Outputs>, Fault> {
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
    assert_eq!(job_refusal("m", &JobError::Expired), CallError::Deadline);
    for e in [JobError::Failed("boom".into()), JobError::Panicked] {
        let refused = job_refusal("m", &e);
        assert!(
            matches!(&refused, CallError::Model { code, message } if code == "Internal" && message.starts_with("m: ")),
            "{refused:?}"
        );
    }
}

/// The device's answer to "is the model's read of the slot done", set by hand.
struct Read(std::sync::atomic::AtomicBool);

impl gpu_nn::net::cuda::Completion for Read {
    fn is_complete(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// A session as the engine's streams see it: it logs what it asks of the card, in order. The real
/// one makes its stream wait for each part's event, copies the part into its input, records the
/// event of that read and replays its graph.
struct LoggedSession {
    log: Arc<Mutex<Vec<String>>>,
    read: Arc<Read>,
}

impl Forward for LoggedSession {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let (parts, _) = first_inputs(jobs)?;
        let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        for part in &parts {
            if let Some(ready) = part.ready {
                log.push(format!("stream_wait {}", ready.raw()));
            }
        }
        log.push("copy".into());
        for part in &parts {
            if let Some(consumed) = &part.consumed {
                consumed.queued(self.read.clone());
            }
        }
        log.push("run".into());
        Ok(jobs
            .iter()
            .map(|_| vec![fp32("out", vec![1, 1], &[0.0])])
            .collect())
    }
}

struct SmallArena;

impl SessionPlan for SmallArena {
    fn arena_bytes(&self, _max_batch: u32) -> Result<u64, String> {
        Ok(256)
    }
}

/// `det` loaded as a [`LoggedSession`]; the log and the read it will report.
fn load_logged(c: &Card) -> (Arc<Mutex<Vec<String>>>, Arc<Read>) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let read = Arc::new(Read(std::sync::atomic::AtomicBool::new(false)));
    let (l, r) = (Arc::clone(&log), Arc::clone(&read));
    let wiring = Wiring {
        governor: Arc::clone(&c.governor),
        max_batch: 4,
        open: Arc::new(move |_| {
            Ok(Box::new(LoggedSession {
                log: Arc::clone(&l),
                read: Arc::clone(&r),
            }) as Box<dyn Forward>)
        }),
    };
    c.registry
        .load(
            &ModelId::new("det"),
            WiredBuilder::with_plan(SmallArena, wiring),
            batcher(8),
        )
        .expect("the session loads");
    (log, read)
}

/// The writer's event, a number to the session double.
struct Writer(usize);

impl EventHandle for Writer {
    fn raw_handle(&self) -> usize {
        self.0
    }

    fn wait_host(&self) -> Result<(), String> {
        Err("the in-process models never wait on the host".into())
    }
}

fn image_input() -> InputSpan {
    InputSpan {
        name: "images".into(),
        datatype: "UINT8".into(),
        shape: vec![1, 3, 2, 2],
        addr: 0x1000,
        len: 12,
        host: None,
    }
}

#[tokio::test]
async fn the_model_orders_its_stream_after_the_writers_event_and_the_host_waits_for_neither() {
    let c = card();
    let (log, read) = load_logged(&c);
    // the writer records its event after the fills; the call goes out at once, with no host wait
    log.lock().expect("lock").push("record 7".into());
    let handoff = Handoff::of(Arc::new(Writer(7)));
    c.process
        .call(
            "det",
            vec![image_input()],
            vec!["out".into()],
            deadline(),
            Queueing::default(),
            Some(Arc::clone(&handoff)),
        )
        .await
        .expect("answers");
    assert_eq!(
        *log.lock().expect("lock"),
        ["record 7", "stream_wait 7", "copy", "run"],
        "the wait on the device comes after the writer's record and before the read"
    );
    // the session queued its read of the slot: the slot is the writer's again only when it is done
    let gate = handoff.slot_gate().expect("the read was queued");
    assert!(!gate.is_complete());
    read.0.store(true, Ordering::SeqCst);
    assert!(gate.is_complete());
}

#[tokio::test]
async fn a_call_with_no_writer_pending_waits_for_nothing_and_leaves_no_read_to_gate_on() {
    let c = card();
    let (log, _read) = load_logged(&c);
    c.process
        .call(
            "det",
            vec![image_input()],
            vec!["out".into()],
            deadline(),
            Queueing::default(),
            None,
        )
        .await
        .expect("answers");
    assert_eq!(*log.lock().expect("lock"), ["copy", "run"]);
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
    // the stub holds no weights, so its leased bytes are the workspace it leases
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

pub(crate) mod family;
