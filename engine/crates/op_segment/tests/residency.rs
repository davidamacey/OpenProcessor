//! A model loaded on demand on the model thread: when it is loaded, when it is given back, and what
//! becomes of the jobs meanwhile. The clock and the card are the test's.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use op_segment::{
    Card, Clock, DecodedImage, Engine, Job, JobResult, KEEP_FREE_BYTES, LoadError, MaskJob,
    MasksResult, OnDemand, PromptSpec, Reply, SegmentError, SegmentModel, Segmenter, Status,
};
use tokio::sync::oneshot;

const PATIENCE: Duration = Duration::from_secs(20);
/// Long enough for the model thread to have looked at the clock again (it naps 250 ms at most).
const SETTLE: Duration = Duration::from_millis(700);
const NEED: u64 = 3096 << 20;

fn job() -> Job {
    Job {
        image: DecodedImage {
            width: 1,
            height: 1,
            rgb: vec![0; 3],
        },
        prompts: vec![PromptSpec::new("a car")],
        return_masks: false,
    }
}

/// What the test sees of the loads and the models.
#[derive(Default)]
struct Seen {
    loads: AtomicUsize,
    drops: AtomicUsize,
    ran: AtomicUsize,
    free: AtomicU64,
}

/// A step that waits for the test: it says it has started, then waits for a token.
#[derive(Clone)]
struct Gate {
    started: mpsc::Sender<()>,
    go: Arc<Mutex<mpsc::Receiver<()>>>,
}

impl Gate {
    fn new() -> (Self, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (started, seen) = mpsc::channel();
        let (go, waits) = mpsc::channel();
        let gate = Self {
            started,
            go: Arc::new(Mutex::new(waits)),
        };
        (gate, seen, go)
    }

    fn pass(&self) {
        let _ = self.started.send(());
        let _ = self.go.lock().unwrap().recv_timeout(PATIENCE);
    }
}

#[derive(Default, Clone)]
struct Gates {
    load: Option<Gate>,
    job: Option<Gate>,
    drop: Option<Gate>,
}

struct Model {
    seen: Arc<Seen>,
    gates: Gates,
}

impl Engine for Model {
    fn run(&mut self, job: Job) -> JobResult {
        if let Some(gate) = &self.gates.job {
            gate.pass();
        }
        self.seen.ran.fetch_add(1, Ordering::SeqCst);
        Ok(job.prompts.iter().map(|_| Ok(Vec::new())).collect())
    }

    fn masks(&mut self, _: MaskJob) -> MasksResult {
        Ok(Vec::new())
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        if let Some(gate) = &self.gates.drop {
            gate.pass();
        }
        self.seen.drops.fetch_add(1, Ordering::SeqCst);
    }
}

struct TestCard(Arc<Seen>);

impl Card for TestCard {
    fn free_bytes(&self) -> Result<u64, String> {
        Ok(self.0.free.load(Ordering::SeqCst))
    }
}

struct Bench {
    model: SegmentModel,
    seen: Arc<Seen>,
    passed: Arc<Mutex<Duration>>,
}

/// The faults the next loads end with, first first; then they succeed.
type Faults = Vec<LoadError>;

fn bench(idle_unload: Option<u64>, gates: Gates, faults: Faults) -> Bench {
    let seen = Arc::new(Seen::default());
    seen.free.store(NEED + KEEP_FREE_BYTES, Ordering::SeqCst);
    let passed = Arc::new(Mutex::new(Duration::ZERO));
    let start = Instant::now();
    let read = Arc::clone(&passed);
    let clock: Clock = Arc::new(move || start + *read.lock().unwrap());
    let rules = OnDemand {
        card: Arc::new(TestCard(Arc::clone(&seen))),
        fault: None,
        need_bytes: NEED,
        idle_unload: idle_unload.map(Duration::from_secs),
        clock,
    };
    let loaded = Arc::clone(&seen);
    let mut faults = faults.into_iter();
    let model = SegmentModel::start_on_demand("cuda:0", 4, rules, move || {
        if let Some(gate) = &gates.load {
            gate.pass();
        }
        loaded.loads.fetch_add(1, Ordering::SeqCst);
        match faults.next() {
            Some(fault) => Err(fault),
            None => Ok(Model {
                seen: Arc::clone(&loaded),
                gates: gates.clone(),
            }),
        }
    })
    .unwrap();
    Bench {
        model,
        seen,
        passed,
    }
}

impl Bench {
    fn pass(&self, seconds: u64) {
        *self.passed.lock().unwrap() += Duration::from_secs(seconds);
    }

    fn submit(&self) -> Reply {
        self.model.submit(job()).unwrap()
    }

    fn loads(&self) -> usize {
        self.seen.loads.load(Ordering::SeqCst)
    }

    fn drops(&self) -> usize {
        self.seen.drops.load(Ordering::SeqCst)
    }

    fn until(&self, what: &str, holds: impl Fn() -> bool) {
        let ends = Instant::now() + PATIENCE;
        while !holds() {
            assert!(
                Instant::now() < ends,
                "never {what}: {:?}",
                self.model.status()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// The answer of a job or a call, within [`PATIENCE`]: one that never comes fails the test.
fn answered<T>(mut reply: oneshot::Receiver<T>) -> T {
    let ends = Instant::now() + PATIENCE;
    loop {
        match reply.try_recv() {
            Ok(answer) => return answer,
            Err(oneshot::error::TryRecvError::Empty) => {
                assert!(Instant::now() < ends, "no answer in time");
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(closed) => panic!("{closed}"),
        }
    }
}

fn waits_for_memory(reply: Reply) {
    let answer = answered(reply);
    assert!(
        matches!(answer, Err(SegmentError::WaitingForMemory)),
        "{answer:?}"
    );
}

#[test]
fn nothing_is_loaded_until_a_job_waits_and_one_load_answers_them_all() {
    let (load, loading, go) = Gate::new();
    let bench = bench(
        None,
        Gates {
            load: Some(load),
            ..Gates::default()
        },
        Vec::new(),
    );
    std::thread::sleep(SETTLE);
    assert_eq!(bench.model.status(), Status::Idle);
    assert_eq!(bench.loads(), 0);
    let first = bench.submit();
    loading.recv_timeout(PATIENCE).unwrap();
    assert_eq!(bench.model.status(), Status::Loading);
    let second = bench.submit();
    go.send(()).unwrap();
    assert!(answered(first).is_ok());
    assert!(answered(second).is_ok());
    assert_eq!(bench.loads(), 1);
    assert_eq!(bench.model.status(), Status::Ready);
}

#[test]
fn an_idle_model_is_given_back_after_its_time_since_the_last_job() {
    let bench = bench(Some(300), Gates::default(), Vec::new());
    assert!(answered(bench.submit()).is_ok());
    bench.pass(200);
    assert!(answered(bench.submit()).is_ok());
    // 400 s after the load, 200 s after the last job
    bench.pass(200);
    std::thread::sleep(SETTLE);
    assert_eq!(bench.drops(), 0);
    bench.pass(100);
    bench.until("given back", || bench.drops() == 1);
    assert_eq!(bench.model.status(), Status::Idle);
    assert!(answered(bench.submit()).is_ok());
    assert_eq!(bench.loads(), 2);
}

#[test]
fn a_model_is_never_given_back_during_a_job_or_with_one_waiting() {
    let (running, started, go) = Gate::new();
    let bench = bench(
        Some(300),
        Gates {
            job: Some(running),
            ..Gates::default()
        },
        Vec::new(),
    );
    let first = bench.submit();
    started.recv_timeout(PATIENCE).unwrap();
    let second = bench.submit();
    bench.pass(10_000);
    assert!(!answered(bench.model.unload()), "a job runs");
    go.send(()).unwrap();
    started.recv_timeout(PATIENCE).unwrap();
    assert_eq!(bench.drops(), 0);
    go.send(()).unwrap();
    assert!(answered(first).is_ok());
    assert!(answered(second).is_ok());
    assert_eq!(bench.loads(), 1);
}

#[test]
fn a_job_that_comes_while_the_model_is_given_back_gets_a_new_load() {
    let (dropping, started, go) = Gate::new();
    let bench = bench(
        None,
        Gates {
            drop: Some(dropping),
            ..Gates::default()
        },
        Vec::new(),
    );
    assert!(answered(bench.submit()).is_ok());
    let unloaded = bench.model.unload();
    started.recv_timeout(PATIENCE).unwrap();
    let meanwhile = bench.submit();
    go.send(()).unwrap();
    assert!(answered(unloaded), "given back");
    assert!(answered(meanwhile).is_ok());
    assert_eq!((bench.loads(), bench.drops()), (2, 1));
    // the model of the last load passes the gate when the bench ends
    go.send(()).unwrap();
}

#[test]
fn a_booking_caller_decides_when_the_model_is_loaded() {
    let bench = bench(None, Gates::default(), Vec::new());
    bench.model.polled(true, false);
    assert!(!bench.model.load_wanted());
    let reply = bench.submit();
    assert!(bench.model.load_wanted());
    std::thread::sleep(SETTLE);
    assert_eq!(bench.loads(), 0);
    bench.model.load();
    assert!(answered(reply).is_ok());
    assert_eq!(bench.loads(), 1);
    assert!(!bench.model.load_wanted());
}

#[test]
fn ten_seconds_after_its_last_question_the_own_guard_decides() {
    let bench = bench(None, Gates::default(), Vec::new());
    bench.model.polled(true, false);
    let reply = bench.submit();
    bench.pass(9);
    std::thread::sleep(SETTLE);
    assert_eq!(bench.loads(), 0);
    bench.pass(1);
    assert!(answered(reply).is_ok());
    assert_eq!(bench.loads(), 1);
}

#[test]
fn a_question_of_a_caller_that_books_nothing_does_not_hold_the_load() {
    let bench = bench(None, Gates::default(), Vec::new());
    bench.model.polled(false, false);
    assert!(answered(bench.submit()).is_ok());
}

#[test]
fn a_booking_caller_that_has_no_room_ends_the_waiting_jobs() {
    let bench = bench(None, Gates::default(), Vec::new());
    bench.model.polled(true, false);
    let first = bench.submit();
    let second = bench.submit();
    bench.model.polled(true, true);
    waits_for_memory(first);
    waits_for_memory(second);
    assert_eq!(bench.model.status(), Status::WaitingForMemory);
    assert_eq!(bench.loads(), 0);
    // the next job asks again
    let next = bench.submit();
    assert!(bench.model.load_wanted());
    bench.model.load();
    assert!(answered(next).is_ok());
}

#[test]
fn too_little_free_memory_is_refused_before_the_load_and_asked_again() {
    let bench = bench(None, Gates::default(), Vec::new());
    bench
        .seen
        .free
        .store(NEED + KEEP_FREE_BYTES - 1, Ordering::SeqCst);
    waits_for_memory(bench.submit());
    assert_eq!(bench.loads(), 0);
    assert_eq!(bench.model.status(), Status::WaitingForMemory);
    bench
        .seen
        .free
        .store(NEED + KEEP_FREE_BYTES, Ordering::SeqCst);
    assert!(answered(bench.submit()).is_ok());
    assert_eq!(bench.loads(), 1);
}

#[test]
fn a_load_the_card_had_no_room_for_is_asked_again_and_a_broken_one_is_final() {
    let bench = bench(
        None,
        Gates::default(),
        vec![
            LoadError::Memory("CUDA_ERROR_OUT_OF_MEMORY".into()),
            LoadError::Broken("no weights".into()),
        ],
    );
    waits_for_memory(bench.submit());
    assert_eq!(bench.model.status(), Status::WaitingForMemory);
    let answer = answered(bench.submit());
    assert!(
        matches!(&answer, Err(SegmentError::NotReady(reason)) if reason == "no weights"),
        "{answer:?}"
    );
    assert_eq!(bench.model.status(), Status::NotReady("no weights".into()));
    assert!(matches!(
        bench.model.submit(job()),
        Err(SegmentError::NotReady(_))
    ));
    assert_eq!(bench.loads(), 2);
    assert!(!*bench.model.panicked().borrow());
}

#[test]
fn a_model_with_a_fault_known_at_its_start_never_loads() {
    let rules = OnDemand {
        card: Arc::new(TestCard(Arc::default())),
        fault: Some("no card".into()),
        need_bytes: NEED,
        idle_unload: None,
        clock: Arc::new(Instant::now),
    };
    let model =
        SegmentModel::start_on_demand::<Model, _>("cuda:0", 1, rules, || panic!("never asked for"))
            .unwrap();
    assert_eq!(model.status(), Status::NotReady("no card".into()));
    assert!(matches!(
        model.submit(job()),
        Err(SegmentError::NotReady(_))
    ));
}

#[test]
fn a_model_that_is_not_loaded_holds_nothing_and_stops_without_a_load() {
    let bench = bench(None, Gates::default(), Vec::new());
    bench.model.polled(true, false);
    assert!(answered(bench.model.unload()), "nothing to give back");
    let waiting = bench.submit();
    assert!(!answered(bench.model.unload()), "a job waits");
    let Bench { model, seen, .. } = bench;
    drop(model);
    assert!(matches!(answered(waiting), Err(SegmentError::Stopped)));
    assert_eq!(seen.loads.load(Ordering::SeqCst), 0);
}

#[test]
fn a_model_loaded_at_its_start_is_never_given_back() {
    let seen = Arc::new(Seen::default());
    let loaded = Arc::clone(&seen);
    let model = SegmentModel::start("cuda:0", 1, move || {
        Ok(Model {
            seen: loaded,
            gates: Gates::default(),
        })
    })
    .unwrap();
    let ends = Instant::now() + PATIENCE;
    while model.status() != Status::Ready {
        assert!(Instant::now() < ends, "never ready");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!model.on_demand());
    model.polled(true, true);
    model.load();
    assert!(!answered(model.unload()));
    assert!(!model.load_wanted());
    assert_eq!(model.status(), Status::Ready);
    assert_eq!(seen.drops.load(Ordering::SeqCst), 0);
}
