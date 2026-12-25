//! The in-process filling on a fake card with the stub family (and a gated one, to hold a unit
//! open): the answers against the model server's, routing, overload, cancellation and the series.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant as StdInstant};

use gpu_frame::{CallError, CallSuppression, CallTurn, InferCall, ModelCalls, OutputTensor};
use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{
    EvictingGovernor, Fault, JobError, LoadContext, LoadError, Model, ModelBuilder, ModelId,
    ModelRegistry, NoSink, PinnedPool, RuntimeSettings, VramBudget, WeightStore,
};
use gpu_sched::{Batch, BatcherConfig, Class, FairnessKey, SystemClock};
use tokio::time::Instant;

use super::in_process::{CallBody, Queueing, job_refusal};
use super::job::{EventHandle, Handoff, InferJob, InputSpan, Outputs, ShapeKey, rows};
use super::stub::{StubBuilder, StubOutput, StubSpec, answer};
use super::wired::{Forward, SessionPlan, WiredBuilder, Wiring, first_inputs, fp32};
use super::{InProcess, Metered, ModelEvents, Residents};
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
    card_with(bytes, Duration::from_secs(10))
}

/// [`card_of`] whose calls may run for `per_call`.
fn card_with(bytes: u64, per_call: Duration) -> Card {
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
        per_call,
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
        turn: CallTurn::default(),
        suppression: CallSuppression::NONE,
    })
    .await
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
            CallBody::of(vec![input(3)], vec!["output0".into()], None),
            deadline(),
            Queueing::default(),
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
            CallBody::of(vec![short], vec!["output0".into()], None),
            deadline(),
            Queueing::default(),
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
            turn: CallTurn::default(),
            suppression: CallSuppression::NONE,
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
    /// The first output each job asked for, in the order the jobs ran.
    order: Arc<Mutex<Vec<String>>>,
}

struct GateModel(Gate);

impl Model<FakeDevice> for GateModel {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(&mut self, batch: &Batch<InferJob, ShapeKey>) -> Result<Vec<Outputs>, Fault> {
        for call in &batch.items {
            call.item.start();
        }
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
            .order
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(
                batch
                    .items
                    .iter()
                    .filter_map(|i| i.item.outputs.first().cloned()),
            );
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
    order: Arc<Mutex<Vec<String>>>,
}

impl ModelBuilder<FakeDevice> for GateBuilder {
    type Model = GateModel;

    fn build(&self, _ctx: &LoadContext<'_, FakeDevice>) -> Result<GateModel, LoadError> {
        Ok(GateModel(Gate {
            entered: Mutex::new(self.entered.clone()),
            open: Arc::clone(&self.open),
            finished: Arc::clone(&self.finished),
            order: Arc::clone(&self.order),
        }))
    }
}

struct Held {
    entered: Receiver<()>,
    open: Arc<(Mutex<bool>, Condvar)>,
    finished: Arc<AtomicUsize>,
    order: Arc<Mutex<Vec<String>>>,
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
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut cfg = batcher(queue);
    cfg.max_batch = 1;
    c.registry
        .load(
            &ModelId::new(name),
            GateBuilder {
                entered: entered_tx,
                open: Arc::clone(&open),
                finished: Arc::clone(&finished),
                order: Arc::clone(&order),
            },
            cfg,
        )
        .expect("the gated model loads");
    Held {
        entered,
        open,
        finished,
        order,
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_handed_off_call_dropped_while_its_unit_runs_lets_go_at_once_and_its_slot_waits() {
    let c = card();
    let held = load_gated(&c, "gate", 4);
    let writer = Writer::pending(9);
    let handoff = Handoff::of(Arc::clone(&writer));
    let started = StdInstant::now();
    let gave_up = tokio::time::timeout(
        Duration::from_millis(40),
        c.process.call(
            "gate",
            CallBody::of(
                vec![image_input()],
                vec!["output0".into()],
                Some(Arc::clone(&handoff)),
            ),
            deadline(),
            Queueing::default(),
        ),
    )
    .await;
    assert!(gave_up.is_err(), "the unit was still held");
    assert!(
        started.elapsed() < Duration::from_millis(200),
        "the drop held the caller's thread for the unit: {:?}",
        started.elapsed()
    );
    writer.complete();
    let gate = handoff.slot_gate();
    assert!(
        !gate.is_complete(),
        "the slot stays out of the arena while the unit may still read it"
    );
    held.open();
    let over = StdInstant::now();
    while !gate.is_complete() {
        assert!(
            over.elapsed() < Duration::from_secs(5),
            "the slot never came back"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(held.finished.load(Ordering::SeqCst), 1);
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

/// The writer's event: a number to the session double, and a flag the test sets when the writer's
/// kernels are done on the card.
struct Writer {
    raw: usize,
    done: std::sync::atomic::AtomicBool,
}

impl Writer {
    fn pending(raw: usize) -> Arc<Self> {
        Arc::new(Self {
            raw,
            done: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn complete(&self) {
        self.done.store(true, Ordering::SeqCst);
    }
}

impl EventHandle for Writer {
    fn raw_handle(&self) -> usize {
        self.raw
    }

    fn is_complete(&self) -> bool {
        self.done.load(Ordering::SeqCst)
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
    let writer = Writer::pending(7);
    let handoff = Handoff::of(Arc::clone(&writer));
    c.process
        .call(
            "det",
            CallBody::of(
                vec![image_input()],
                vec!["out".into()],
                Some(Arc::clone(&handoff)),
            ),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect("answers");
    assert_eq!(
        *log.lock().expect("lock"),
        ["record 7", "stream_wait 7", "copy", "run"],
        "the wait on the device comes after the writer's record and before the read"
    );
    // the session queued its read of the slot: the slot is free only when the writer and the read
    // are both done
    let gate = handoff.slot_gate();
    assert!(!gate.is_complete());
    writer.complete();
    assert!(!gate.is_complete(), "the read is still queued");
    read.0.store(true, Ordering::SeqCst);
    // the worker drops its job just after the answer is sent, so the job count that the gate also
    // reads settles a moment after the call returns; bounded, so a gate that never opens still fails
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !gate.is_complete() && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    assert!(gate.is_complete());
}

#[tokio::test]
async fn a_call_with_no_writer_pending_waits_for_nothing_and_leaves_no_read_to_gate_on() {
    let c = card();
    let (log, _read) = load_logged(&c);
    c.process
        .call(
            "det",
            CallBody::of(vec![image_input()], vec!["out".into()], None),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect("answers");
    assert_eq!(*log.lock().expect("lock"), ["copy", "run"]);
}

#[test]
fn a_calls_turn_names_its_owner_and_its_delay_over_the_fillings_default() {
    let base = Queueing {
        class: Class::Interactive,
        fairness: FairnessKey([1; 16]),
        delay: Some(Duration::from_millis(3)),
    };
    assert_eq!(
        base.with_turn(&CallTurn::default()),
        base,
        "no turn: as it was"
    );
    let video = base.with_turn(&CallTurn {
        owner: Some([7; 16]),
        delay: Some(Duration::ZERO),
    });
    assert_eq!(video.fairness, FairnessKey([7; 16]));
    assert_eq!(video.delay, Some(Duration::ZERO));
    assert_eq!(
        video.class,
        Class::Interactive,
        "a turn never changes the class"
    );
}

/// The stub loaded with `delay` as the model's queue delay.
fn load_stub_delayed(c: &Card, name: &str, delay: Duration) {
    let mut cfg = batcher(8);
    cfg.max_queue_delay = delay;
    c.registry
        .load(
            &ModelId::new(name),
            Metered::new(
                StubBuilder::new(spec(), Arc::clone(&c.governor)),
                name,
                c.metrics.models.clone(),
            ),
            cfg,
        )
        .expect("the stub loads");
}

fn call_with(turn: CallTurn, outputs: &'static [&'static str]) -> InferCall<'static> {
    InferCall {
        model: "det",
        inputs: &[],
        outputs,
        deadline: deadline(),
        turn,
        suppression: CallSuppression::NONE,
    }
}

#[tokio::test]
async fn a_call_with_its_own_delay_does_not_wait_for_the_models() {
    let c = card();
    load_stub_delayed(&c, "det", Duration::from_secs(5));
    let waits = tokio::time::timeout(
        Duration::from_millis(300),
        c.process.infer(call_with(CallTurn::default(), &["mask"])),
    )
    .await;
    assert!(waits.is_err(), "a photo waits for its batch to fill");
    let video = CallTurn {
        owner: Some([9; 16]),
        delay: Some(Duration::ZERO),
    };
    tokio::time::timeout(
        Duration::from_secs(2),
        c.process.infer(call_with(video, &["mask"])),
    )
    .await
    .expect("a zero-delay call leaves at once")
    .expect("answers");
    let text = c.metrics.render();
    assert!(
        line_value(
            &text,
            "op_frame_engine_model_queue_wait_seconds_count{model=\"det\"}"
        ) >= 1.0,
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_owners_in_one_class_take_turns_in_a_models_queue() {
    let c = card();
    let held = load_gated(&c, "gate", 16);
    let call_as = |owner: u8, output: &'static str| {
        let process = Arc::clone(&c.process);
        tokio::spawn(async move {
            process
                .infer(InferCall {
                    model: "gate",
                    inputs: &[],
                    outputs: &[output],
                    deadline: deadline(),
                    turn: CallTurn {
                        owner: Some([owner; 16]),
                        delay: None,
                    },
                    suppression: CallSuppression::NONE,
                })
                .await
        })
    };
    let first = call_as(9, "output0");
    held.entered
        .recv_timeout(Duration::from_secs(5))
        .expect("the first unit runs");
    // three calls of owner 1 ("output0"), then three of owner 2 ("mask"), queued in that order
    let mut rest = Vec::new();
    for (owner, output) in [
        (1, "output0"),
        (1, "output0"),
        (1, "output0"),
        (2, "mask"),
        (2, "mask"),
        (2, "mask"),
    ] {
        rest.push(call_as(owner, output));
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    held.open();
    first.await.expect("joined").expect("answers");
    for call in rest {
        call.await.expect("joined").expect("answers");
    }
    let order = held.order.lock().expect("lock").clone();
    assert_eq!(
        order[1..],
        ["output0", "mask", "output0", "mask", "output0", "mask"],
        "one call per owner in turn, not three of the first owner's first: {order:?}"
    );
}

#[tokio::test]
async fn a_call_with_more_rows_than_a_batch_holds_is_refused_and_one_that_fits_runs() {
    let c = card();
    load_stub(&c, "det");
    let rows_of = |rows: i64| InputSpan {
        host: None,
        name: "images".into(),
        datatype: "UINT8".into(),
        shape: vec![rows, 3, 2, 2],
        addr: 0x1000,
        len: usize::try_from(rows).expect("rows") * 12,
    };
    let call = |rows: i64| {
        c.process.call(
            "det",
            CallBody::of(vec![rows_of(rows)], vec!["output0".into()], None),
            deadline(),
            Queueing::default(),
        )
    };
    let refused = call(5)
        .await
        .expect_err("five rows do not fit a batch of four");
    assert!(
        matches!(&refused, CallError::Model { code, message } if code == "InvalidArgument" && message.contains("5 rows")),
        "{refused:?}"
    );
    assert_eq!(call(4).await.expect("answers")[0].shape, [4, 4, 2]);
    let none = call(0).await.expect_err("a call of no rows");
    assert!(
        matches!(&none, CallError::Model { code, .. } if code == "InvalidArgument"),
        "{none:?}"
    );
}

#[tokio::test]
async fn the_batch_histogram_counts_rows_not_calls() {
    let c = card();
    load_stub(&c, "det");
    c.process
        .call(
            "det",
            CallBody::of(
                vec![InputSpan {
                    host: None,
                    name: "images".into(),
                    datatype: "UINT8".into(),
                    shape: vec![3, 3, 2, 2],
                    addr: 0x1000,
                    len: 3 * 12,
                }],
                vec!["output0".into()],
                None,
            ),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect("answers");
    let text = c.metrics.render();
    let series = |name: &str| {
        line_value(
            &text,
            &format!("op_frame_engine_model_{name}{{model=\"det\"}}"),
        )
    };
    assert_eq!(series("inference_count_total"), 1.0, "one call");
    assert_eq!(series("batch_rows_count"), 1.0, "one batch");
    assert_eq!(series("batch_rows_sum"), 3.0, "of three rows");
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
        "op_frame_engine_model_queue_wait_seconds_count{model=\"det\"} 3",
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

mod call_limit;
mod engine_parity;
pub(crate) mod family;
mod reid;
mod slot_release;
