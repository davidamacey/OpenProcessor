//! The model thread: readiness, the bounded queue and what happens to a job.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::sync::mpsc;
use std::time::Duration;

use op_segment::{
    DecodedImage, Engine, Job, JobResult, MaskJob, MasksResult, PromptSpec, SegmentError,
    SegmentModel, Segmenter, Status,
};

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

fn mask_job() -> MaskJob {
    MaskJob {
        square: Vec::new(),
        display: (1, 1),
        prompts: Vec::new(),
        want_runs: false,
        want_outline: false,
    }
}

/// An engine that waits for a token before each job and says when it starts one.
struct Gated {
    started: mpsc::Sender<()>,
    go: mpsc::Receiver<()>,
}

impl Engine for Gated {
    fn run(&mut self, job: Job) -> JobResult {
        let _ = self.started.send(());
        self.go.recv_timeout(Duration::from_secs(20)).unwrap();
        Ok(job.prompts.iter().map(|_| Ok(Vec::new())).collect())
    }

    fn masks(&mut self, _job: MaskJob) -> MasksResult {
        let _ = self.started.send(());
        self.go.recv_timeout(Duration::from_secs(20)).unwrap();
        Ok((0..3).map(|_| Ok(Vec::new())).collect())
    }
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
fn mask_jobs_share_the_queue_and_the_ones_nobody_waits_for_are_not_run() {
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
    let running = model.submit_masks(mask_job()).unwrap();
    started.recv_timeout(Duration::from_secs(20)).unwrap();
    drop(model.submit_masks(mask_job()).unwrap());
    let words = model.submit(job()).unwrap();
    let refused = model.submit_masks(mask_job()).unwrap_err();
    assert!(matches!(refused, SegmentError::QueueFull), "{refused}");
    go_tx.send(()).unwrap();
    go_tx.send(()).unwrap();
    assert_eq!(running.blocking_recv().unwrap().unwrap().len(), 3);
    assert_eq!(words.blocking_recv().unwrap().unwrap().len(), 1);
    // only the words started after the first job
    started.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(started.recv_timeout(Duration::from_millis(300)).is_err());
}

#[test]
fn a_panic_on_a_mask_job_answers_it_and_stops_the_model() {
    let model = SegmentModel::start("cuda:0", 2, || Ok(Panics)).unwrap();
    wait_ready(&model);
    let reply = model.submit_masks(mask_job()).unwrap();
    assert!(matches!(
        reply.blocking_recv().unwrap(),
        Err(SegmentError::Model(_))
    ));
    assert!(matches!(
        model.submit_masks(mask_job()),
        Err(SegmentError::NotReady(_))
    ));
}
