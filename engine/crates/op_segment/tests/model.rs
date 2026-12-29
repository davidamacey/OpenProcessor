//! The model thread: readiness, its two queues, which job is next and what happens to it.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::sync::mpsc;
use std::time::Duration;

use op_segment::{
    DecodedImage, Engine, Job, JobResult, MaskJob, MasksReply, MasksResult, Priority, PromptSpec,
    Reply, SegmentError, SegmentModel, Segmenter, Status,
};

const PATIENCE: Duration = Duration::from_secs(20);
/// The engine panics on the click of this number.
const BOOM: u32 = 13;

/// A job of words, named by them.
fn words(name: &str) -> Job {
    Job {
        image: DecodedImage {
            width: 1,
            height: 1,
            rgb: vec![0; 3],
        },
        prompts: vec![PromptSpec::new(name)],
        return_masks: false,
    }
}

fn job() -> Job {
    words("a car")
}

/// A mask job, named `click <number>`.
fn click(number: u32) -> MaskJob {
    MaskJob {
        square: Vec::new(),
        display: (number, 1),
        prompts: Vec::new(),
        want_runs: false,
        want_outline: false,
    }
}

/// An engine that says which job it starts and waits for a token before it ends it.
struct Gated {
    started: mpsc::Sender<String>,
    go: mpsc::Receiver<()>,
}

impl Engine for Gated {
    fn run(&mut self, job: Job) -> JobResult {
        let _ = self.started.send(job.prompts[0].text.clone());
        self.go.recv_timeout(PATIENCE).unwrap();
        Ok(job.prompts.iter().map(|_| Ok(Vec::new())).collect())
    }

    fn masks(&mut self, job: MaskJob) -> MasksResult {
        let number = job.display.0;
        let _ = self.started.send(format!("click {number}"));
        self.go.recv_timeout(PATIENCE).unwrap();
        assert!(number != BOOM, "a CUDA error");
        Ok((0..3).map(|_| Ok(Vec::new())).collect())
    }
}

/// A ready model over [`Gated`], with `places` in each queue.
struct Bench {
    model: SegmentModel,
    started: mpsc::Receiver<String>,
    go: mpsc::Sender<()>,
}

impl Bench {
    fn new(places: usize) -> Self {
        let (started_tx, started) = mpsc::channel();
        let (go, go_rx) = mpsc::channel();
        let model = SegmentModel::start("cuda:0", places, move || {
            Ok(Gated {
                started: started_tx,
                go: go_rx,
            })
        })
        .unwrap();
        wait_ready(&model);
        Self { model, started, go }
    }

    /// The name of the next job the thread starts.
    fn next(&self) -> String {
        self.started.recv_timeout(PATIENCE).unwrap()
    }

    /// Submits click `number` and waits until the thread holds it.
    fn hold(&self, number: u32) -> MasksReply {
        let running = self.first(number);
        assert_eq!(self.next(), format!("click {number}"));
        running
    }

    fn first(&self, number: u32) -> MasksReply {
        self.model
            .submit_masks(click(number), Priority::First)
            .unwrap()
    }

    fn second(&self, name: &str) -> Reply {
        self.model.submit(words(name)).unwrap()
    }

    /// Ends the job that is held and `more` after it, and names those in the order they started.
    fn order(&self, more: usize) -> Vec<String> {
        for _ in 0..=more {
            self.go.send(()).unwrap();
        }
        (0..more).map(|_| self.next()).collect()
    }
}

/// The answer of a job, within [`PATIENCE`]: one that never comes fails the test.
async fn answered<T>(reply: tokio::sync::oneshot::Receiver<T>) -> T {
    let reply = tokio::time::timeout(PATIENCE, reply).await;
    reply.expect("no answer in time").unwrap()
}

fn clicks(numbers: &[u32]) -> Vec<String> {
    numbers.iter().map(|n| format!("click {n}")).collect()
}

fn wait_ready(model: &SegmentModel) {
    for _ in 0..2000 {
        if model.status() == Status::Ready {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("the model never became ready: {:?}", model.status());
}

#[tokio::test]
async fn a_job_runs_and_its_result_comes_back() {
    let model = SegmentModel::start("cuda:0", 4, || {
        Ok(Gated {
            started: mpsc::channel().0,
            go: {
                let (tx, rx) = mpsc::channel();
                tx.send(()).unwrap();
                rx
            },
        })
    })
    .unwrap();
    wait_ready(&model);
    let reply = model.submit(job()).unwrap();
    let outcomes = reply.await.unwrap().unwrap();
    assert_eq!(outcomes.len(), 1);
    assert_eq!(model.device(), "cuda:0");
}

#[test]
fn a_full_queue_refuses_at_once() {
    let (started_tx, started) = mpsc::channel();
    let (go_tx, go) = mpsc::channel();
    let model = SegmentModel::start("cuda:0", 1, move || {
        Ok(Gated {
            started: started_tx,
            go,
        })
    })
    .unwrap();
    wait_ready(&model);
    let running = model.submit(job()).unwrap();
    started.recv_timeout(Duration::from_secs(20)).unwrap();
    let queued = model.submit(job()).unwrap();
    let refused = model.submit(job()).unwrap_err();
    assert!(matches!(refused, SegmentError::QueueFull), "{refused}");
    go_tx.send(()).unwrap();
    go_tx.send(()).unwrap();
    assert!(running.blocking_recv().unwrap().is_ok());
    assert!(queued.blocking_recv().unwrap().is_ok());
}

#[test]
fn a_model_that_is_still_loading_is_not_ready() {
    let (release, wait) = mpsc::channel::<()>();
    let model = SegmentModel::start("cuda:0", 1, move || {
        wait.recv_timeout(Duration::from_secs(20)).unwrap();
        Ok(Gated {
            started: mpsc::channel().0,
            go: mpsc::channel().1,
        })
    })
    .unwrap();
    assert_eq!(model.status(), Status::Loading);
    match model.submit(job()).unwrap_err() {
        SegmentError::NotReady(reason) => assert_eq!(reason, "model still loading"),
        other => panic!("{other}"),
    }
    release.send(()).unwrap();
    wait_ready(&model);
}

struct Never;
impl Engine for Never {
    fn run(&mut self, _job: Job) -> JobResult {
        unreachable!()
    }

    fn masks(&mut self, _job: MaskJob) -> MasksResult {
        unreachable!()
    }
}

#[test]
fn a_model_that_fails_to_load_says_why() {
    let model =
        SegmentModel::start::<Never, _>("cuda:0", 1, || Err("no weights in /models/sam3".into()))
            .unwrap();
    for _ in 0..2000 {
        if matches!(model.status(), Status::NotReady(_)) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    match model.submit(job()).unwrap_err() {
        SegmentError::NotReady(reason) => assert_eq!(reason, "no weights in /models/sam3"),
        other => panic!("{other}"),
    }
    assert!(!*model.panicked().borrow());
}

struct Panics;
impl Engine for Panics {
    fn run(&mut self, _job: Job) -> JobResult {
        panic!("a CUDA error");
    }

    fn masks(&mut self, _job: MaskJob) -> MasksResult {
        panic!("a CUDA error");
    }
}

#[test]
fn a_panic_in_the_engine_answers_the_job_and_stops_the_model() {
    let model = SegmentModel::start("cuda:0", 2, || Ok(Panics)).unwrap();
    wait_ready(&model);
    let reply = model.submit(job()).unwrap();
    assert!(matches!(
        reply.blocking_recv().unwrap(),
        Err(SegmentError::Model(_))
    ));
    assert!(matches!(model.status(), Status::NotReady(_)));
    assert!(matches!(
        model.submit(job()),
        Err(SegmentError::NotReady(_))
    ));
}

#[test]
fn a_job_whose_caller_gave_up_is_not_run() {
    let (started_tx, started) = mpsc::channel();
    let (go_tx, go) = mpsc::channel();
    let model = SegmentModel::start("cuda:0", 2, move || {
        Ok(Gated {
            started: started_tx,
            go,
        })
    })
    .unwrap();
    wait_ready(&model);
    let running = model.submit(job()).unwrap();
    started.recv_timeout(Duration::from_secs(20)).unwrap();
    drop(model.submit(job()).unwrap());
    go_tx.send(()).unwrap();
    assert!(running.blocking_recv().unwrap().is_ok());
    // the abandoned job never reaches the engine
    assert!(started.recv_timeout(Duration::from_millis(300)).is_err());
}

#[test]
fn a_job_of_the_first_queue_passes_the_waiting_ones_of_the_second() {
    let bench = Bench::new(16);
    let _running = bench.hold(0);
    let names: Vec<String> = (0..7).map(|n| format!("words {n}")).collect();
    let _words: Vec<Reply> = names.iter().map(|name| bench.second(name)).collect();
    // a bulk call for masks waits with them
    let _bulk = bench
        .model
        .submit_masks(click(1), Priority::Second)
        .unwrap();
    let _person = bench.first(100);
    let mut expected = clicks(&[100]);
    expected.extend(names);
    expected.extend(clicks(&[1]));
    assert_eq!(bench.order(9), expected);
}

#[test]
fn the_second_queue_gets_a_turn_after_eight_jobs_of_the_first() {
    let bench = Bench::new(16);
    let _running = bench.hold(0);
    let _bulk = [bench.second("bulk 1"), bench.second("bulk 2")];
    let _people: Vec<MasksReply> = (1..=10).map(|n| bench.first(n)).collect();
    let mut expected = clicks(&[1, 2, 3, 4, 5, 6, 7, 8]);
    expected.push("bulk 1".to_owned());
    expected.extend(clicks(&[9, 10]));
    expected.push("bulk 2".to_owned());
    assert_eq!(bench.order(12), expected);
}

#[test]
fn jobs_that_pass_an_empty_second_queue_are_not_counted_against_it() {
    let bench = Bench::new(16);
    let _running = bench.hold(0);
    let _people: Vec<MasksReply> = (1..=9).map(|n| bench.first(n)).collect();
    // end all but the ninth, which the thread then holds
    assert_eq!(bench.order(8), clicks(&[1, 2, 3, 4, 5, 6, 7, 8]));
    assert_eq!(bench.next(), "click 9");
    let _bulk = bench.second("bulk");
    let _person = bench.first(10);
    let mut expected = clicks(&[10]);
    expected.push("bulk".to_owned());
    assert_eq!(bench.order(2), expected);
}

#[test]
fn each_queue_has_its_own_places() {
    let bench = Bench::new(1);
    let _running = bench.hold(0);
    let _person = bench.first(1);
    let _bulk = bench.second("bulk");
    let refused = [
        bench
            .model
            .submit_masks(click(2), Priority::First)
            .unwrap_err(),
        bench
            .model
            .submit_masks(click(3), Priority::Second)
            .unwrap_err(),
        bench.model.submit(words("more bulk")).unwrap_err(),
    ];
    for error in refused {
        assert!(matches!(error, SegmentError::QueueFull), "{error}");
    }
    let mut expected = clicks(&[1]);
    expected.push("bulk".to_owned());
    assert_eq!(bench.order(2), expected);
}

#[test]
fn a_caller_that_leaves_frees_its_place() {
    let bench = Bench::new(1);
    let _running = bench.hold(0);
    let person = bench.first(1);
    let bulk = bench.second("gone");
    drop((person, bulk));
    let _person = bench.first(2);
    let _bulk = bench.second("bulk");
    let mut expected = clicks(&[2]);
    expected.push("bulk".to_owned());
    assert_eq!(bench.order(2), expected);
    // and nothing else was run
    assert!(
        bench
            .started
            .recv_timeout(Duration::from_millis(300))
            .is_err()
    );
}

#[test]
fn a_model_is_busy_while_a_job_runs_or_waits() {
    let bench = Bench::new(4);
    assert!(!bench.model.busy());
    let running = bench.hold(1);
    assert!(bench.model.busy());
    drop(bench.second("gone"));
    let waiting = bench.first(2);
    bench.go.send(()).unwrap();
    assert!(running.blocking_recv().unwrap().is_ok());
    assert_eq!(bench.next(), "click 2");
    assert!(bench.model.busy());
    bench.go.send(()).unwrap();
    assert!(waiting.blocking_recv().unwrap().is_ok());
    // said before the answer goes out
    assert!(!bench.model.busy());
}

#[tokio::test]
async fn a_panic_answers_the_running_and_the_waiting_jobs_and_is_told() {
    let bench = Bench::new(4);
    let panicked = bench.model.panicked();
    let running = bench.hold(BOOM);
    let person = bench.first(1);
    let bulk = bench.second("bulk");
    assert!(!*panicked.borrow());
    bench.go.send(()).unwrap();
    assert!(matches!(
        answered(running).await,
        Err(SegmentError::Model(_))
    ));
    // told before any answer goes out
    assert!(*panicked.borrow());
    assert!(matches!(answered(person).await, Err(SegmentError::Stopped)));
    assert!(matches!(answered(bulk).await, Err(SegmentError::Stopped)));
    assert!(!bench.model.busy());
    assert!(matches!(bench.model.status(), Status::NotReady(_)));
    assert!(matches!(
        bench.model.submit(job()),
        Err(SegmentError::NotReady(_))
    ));
}

#[tokio::test]
async fn a_panic_while_loading_is_told_too() {
    let model =
        SegmentModel::start::<Never, _>("cuda:0", 1, || panic!("a CUDA error at load")).unwrap();
    let mut panicked = model.panicked();
    tokio::time::timeout(PATIENCE, panicked.wait_for(|&panicked| panicked))
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(model.status(), Status::NotReady(_)));
}

#[test]
fn a_panic_on_a_mask_job_answers_it_and_stops_the_model() {
    let model = SegmentModel::start("cuda:0", 2, || Ok(Panics)).unwrap();
    wait_ready(&model);
    let reply = model.submit_masks(click(1), Priority::First).unwrap();
    assert!(matches!(
        reply.blocking_recv().unwrap(),
        Err(SegmentError::Model(_))
    ));
    assert!(matches!(
        model.submit_masks(click(1), Priority::First),
        Err(SegmentError::NotReady(_))
    ));
}
