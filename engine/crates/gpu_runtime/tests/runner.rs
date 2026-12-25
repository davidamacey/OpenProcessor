//! The runner thread alone: a graceful shutdown that runs what is queued, bounded waits, setup errors.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpu_runtime::{
    Executor, JobError, LoadError, MAX_IN_FLIGHT, ModelId, ModelRunner, RunnerError, RunnerHandle,
    SubmitError,
};
use gpu_sched::{Batch, BatcherConfig, BatcherCore, SystemClock};

#[expect(dead_code, reason = "each test binary uses part of the fixtures")]
mod common;
use common::{Hold, TestJob, hold, job, recv, sized_submission, submission};

#[path = "runner/idle.rs"]
mod idle;
#[cfg(target_os = "linux")]
#[path = "runner/thread_names.rs"]
mod thread_names;

fn core(delay: Duration) -> BatcherCore<TestJob, u32> {
    BatcherCore::new(BatcherConfig {
        preferred_batch_sizes: vec![],
        max_batch: 4,
        max_queue_delay: delay,
        max_queue_size: 16,
    })
    .unwrap()
}

fn echo(seen: Arc<Mutex<Vec<usize>>>) -> impl FnMut(Batch<TestJob, u32>) + Send + 'static {
    move |batch| {
        seen.lock().unwrap().push(batch.items.len());
        for item in batch.items {
            let v = item.item.value;
            item.item.finish(Ok(v + 1));
        }
    }
}

use gpu_runtime::Job as _;

#[test]
fn shutdown_runs_everything_queued_before_it_stops_and_refuses_new_work() {
    // A delay far longer than the test, behind a batch in flight: only the shutdown can launch
    // these before that batch is waited for.
    let HeldRunner {
        runner,
        seen,
        behind,
        release,
    } = kept_busy(Duration::from_secs(600));
    let handle = runner.handle();
    // Three jobs: below the maximum batch, so nothing leaves before the delay or the shutdown.
    let rxs: Vec<_> = (0..3)
        .map(|v| {
            let (j, rx) = job(v);
            handle.submit(submission(j)).unwrap();
            rx
        })
        .collect();
    assert_eq!(handle.queued(), 3);
    let releaser = release_once_closed(runner.handle(), release);
    runner.shutdown(Duration::from_secs(5)).unwrap();
    releaser.join().unwrap();
    assert!(
        behind.load(Ordering::SeqCst),
        "launched behind the batch in flight, which only a drain does"
    );
    let got: Vec<u32> = rxs.iter().map(|r| recv(r).unwrap()).collect();
    assert_eq!(got, vec![1, 2, 3]);
    assert_eq!(
        *seen.lock().unwrap(),
        vec![3],
        "drained as one batch, the delay ignored"
    );
    let (late, _rx) = job(9);
    assert!(matches!(
        handle.submit(submission(late)),
        Err(SubmitError::Closed(_))
    ));
}

/// Says when it is freed, as a model's sessions are when its runner ends.
struct Freed(mpsc::Sender<()>);

impl Drop for Freed {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

#[test]
fn an_unloaded_model_is_freed_only_after_a_stream_capture_of_another_load() {
    let (freed_tx, freed) = mpsc::channel();
    let model = Freed(freed_tx);
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(Duration::from_millis(1)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        move || {
            Ok(move |_: Batch<TestJob, u32>| {
                let _ = &model;
            })
        },
    )
    .unwrap();
    let early = gpu_ctx_gate::capture(|| {
        drop(runner); // the thread ends on its own
        freed.recv_timeout(Duration::from_millis(100))
    });
    assert_eq!(
        early,
        Err(mpsc::RecvTimeoutError::Timeout),
        "the model was freed beside a stream capture"
    );
    freed.recv_timeout(Duration::from_secs(5)).unwrap();
}

#[test]
fn a_setup_that_fails_is_reported_and_no_thread_is_left_serving() {
    let result = ModelRunner::<TestJob, u32>::spawn(
        ModelId::new("m"),
        core(Duration::from_millis(1)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        || -> Result<fn(Batch<TestJob, u32>), LoadError> {
            Err(LoadError::Failed("no weights".to_owned()))
        },
    );
    assert!(matches!(
        result,
        Err(RunnerError::Setup { source, .. }) if matches!(*source, LoadError::Failed(_))
    ));
}

#[test]
fn a_setup_that_panics_is_a_setup_error_not_a_crash() {
    let result = ModelRunner::<TestJob, u32>::spawn(
        ModelId::new("m"),
        core(Duration::from_millis(1)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        || -> Result<fn(Batch<TestJob, u32>), LoadError> { panic!("planted") },
    );
    assert!(matches!(result, Err(RunnerError::Setup { .. })));
}

#[test]
fn a_setup_that_takes_too_long_is_given_up_on_and_the_thread_ends_when_it_returns() {
    let result = ModelRunner::<TestJob, u32>::spawn(
        ModelId::new("m"),
        core(Duration::from_millis(1)),
        Arc::new(SystemClock),
        Duration::from_millis(20),
        || -> Result<fn(Batch<TestJob, u32>), LoadError> {
            std::thread::sleep(Duration::from_millis(100));
            Ok(|_| {})
        },
    );
    assert!(matches!(result, Err(RunnerError::SetupTimeout { .. })));
}

#[test]
fn a_shutdown_that_the_batch_outlasts_is_reported_with_what_is_queued() {
    let runner = ModelRunner::spawn(
        ModelId::new("slow"),
        core(Duration::from_millis(1)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        || {
            Ok(|batch: Batch<TestJob, u32>| {
                std::thread::sleep(Duration::from_millis(300));
                for item in batch.items {
                    item.item.finish(Err(JobError::Failed("slow".to_owned())));
                }
            })
        },
    )
    .unwrap();
    let handle = runner.handle();
    let (j, rx) = job(1);
    handle.submit(submission(j)).unwrap();
    std::thread::sleep(Duration::from_millis(30));
    assert!(matches!(
        runner.shutdown(Duration::from_millis(20)),
        Err(RunnerError::ShutdownTimeout { .. })
    ));
    assert!(recv(&rx).is_err(), "the batch still finishes on its own");
}

#[test]
fn a_job_with_more_rows_than_a_batch_holds_is_refused_at_submit_and_handed_back() {
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(Duration::from_secs(600)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        || Ok(echo(Arc::default())),
    )
    .unwrap();
    let handle = runner.handle();
    let (big, _rx) = job(7);
    let Err(SubmitError::TooManyRows(refused)) = handle.submit(sized_submission(big, 5, None))
    else {
        panic!("a job of 5 rows does not fit a batch of 4");
    };
    assert_eq!(
        (refused.rows, refused.max_batch, refused.item.value),
        (5, 4, 7)
    );
    assert_eq!(handle.queued(), 0);
    runner.shutdown(Duration::from_secs(5)).unwrap();
}

#[test]
fn a_zero_delay_job_runs_at_once_with_the_job_queued_before_it() {
    // A config delay far longer than the test, behind a batch in flight: only the job's own zero
    // delay can launch them before that batch is waited for.
    let HeldRunner {
        runner,
        seen,
        behind,
        release,
    } = kept_busy(Duration::from_secs(600));
    let handle = runner.handle();
    let (waiting, waiting_rx) = job(1);
    handle.submit(submission(waiting)).unwrap();
    let (now, now_rx) = job(2);
    handle
        .submit(sized_submission(now, 1, Some(Duration::ZERO)))
        .unwrap();
    release.send(()).unwrap();
    assert_eq!(recv(&now_rx).unwrap(), 3);
    assert_eq!(recv(&waiting_rx).unwrap(), 2, "it left in the same batch");
    assert_eq!(*seen.lock().unwrap(), vec![2]);
    assert!(
        behind.load(Ordering::SeqCst),
        "launched behind the batch in flight, not after it"
    );
    runner.shutdown(Duration::from_secs(5)).unwrap();
}

/// What a [`FakeStream`] saw, in the order it saw it.
#[derive(Default)]
struct Trace {
    /// `launch n` and `wait n`, numbering batches by launch.
    events: Vec<String>,
    /// The values of the jobs, in the order they were answered.
    answered: Vec<u32>,
    /// The most batches in flight at once.
    peak: usize,
    /// Batches still in flight when the executor was dropped.
    left: usize,
}

/// An executor over a fake stream: a launch queues the batch, a wait answers it. Its first launch
/// does not return until the test has queued the work it wants due behind it; that batch is not
/// part of the trace and is never in flight.
struct FakeStream {
    trace: Arc<Mutex<Trace>>,
    flying: VecDeque<(usize, Batch<TestJob, u32>)>,
    launched: usize,
    hold_first: Option<Hold>,
}

impl Drop for FakeStream {
    fn drop(&mut self) {
        self.trace.lock().unwrap().left = self.flying.len();
    }
}

impl Executor<TestJob, u32> for FakeStream {
    fn launch(&mut self, batch: Batch<TestJob, u32>) {
        if let Some(hold) = self.hold_first.take() {
            hold.wait();
            return;
        }
        let n = self.launched;
        self.launched += 1;
        self.flying.push_back((n, batch));
        let mut trace = self.trace.lock().unwrap();
        trace.events.push(format!("launch {n}"));
        trace.peak = trace.peak.max(self.flying.len());
    }

    fn complete_oldest(&mut self) {
        let Some((n, batch)) = self.flying.pop_front() else {
            return;
        };
        let mut trace = self.trace.lock().unwrap();
        trace.events.push(format!("wait {n}"));
        for item in batch.items {
            let v = item.item.value;
            trace.answered.push(v);
            item.item.finish(Ok(v + 1));
        }
    }

    fn in_flight(&self) -> usize {
        self.flying.len()
    }
}

/// A runner over a [`FakeStream`] held inside its first launch until the returned sender says so:
/// what a test queues meanwhile is cut into the same batches every time.
fn fake_stream_runner() -> (
    ModelRunner<TestJob, u32>,
    Arc<Mutex<Trace>>,
    mpsc::Sender<()>,
) {
    let trace = Arc::new(Mutex::new(Trace::default()));
    let (hold_first, entered, release) = hold();
    let exec = FakeStream {
        trace: Arc::clone(&trace),
        flying: VecDeque::new(),
        launched: 0,
        hold_first: Some(hold_first),
    };
    // A delay far longer than the test: behind a batch in flight a batch leaves when it is full
    // (4 jobs) or at shutdown.
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(Duration::from_secs(600)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        move || Ok(exec),
    )
    .unwrap();
    drop(queue(&runner, 0..1));
    entered.recv_timeout(Duration::from_secs(5)).unwrap();
    (runner, trace, release)
}

/// Queue `values` as jobs, and give back their replies.
fn queue(
    runner: &ModelRunner<TestJob, u32>,
    values: std::ops::Range<u32>,
) -> Vec<Receiver<Result<u32, JobError>>> {
    let handle = runner.handle();
    values
        .map(|v| {
            let (j, rx) = job(v);
            handle.submit(submission(j)).unwrap();
            rx
        })
        .collect()
}

#[test]
fn the_next_batch_is_launched_before_the_current_one_is_waited_for() {
    let (runner, trace, release) = fake_stream_runner();
    let mut replies = queue(&runner, 0..4);
    // The first batch is launching; two more full batches are due behind it.
    replies.extend(queue(&runner, 4..8));
    release.send(()).unwrap();
    let got: Vec<u32> = replies.iter().map(|r| recv(r).unwrap()).collect();
    assert_eq!(got, (1..=8).collect::<Vec<u32>>());
    runner.shutdown(Duration::from_secs(5)).unwrap();
    assert_eq!(
        trace.lock().unwrap().events,
        ["launch 0", "launch 1", "wait 0", "wait 1"],
        "batch 1 was launched while batch 0 was in flight, and batch 0 was waited for first"
    );
}

#[test]
fn no_more_than_two_batches_are_in_flight_and_answers_come_in_launch_order() {
    assert_eq!(MAX_IN_FLIGHT, 2, "the bound the card asked for");
    let (runner, trace, release) = fake_stream_runner();
    let mut replies = queue(&runner, 0..4);
    replies.extend(queue(&runner, 4..12));
    release.send(()).unwrap();
    for reply in &replies {
        recv(reply).unwrap();
    }
    runner.shutdown(Duration::from_secs(5)).unwrap();
    let trace = trace.lock().unwrap();
    assert_eq!(trace.peak, MAX_IN_FLIGHT);
    assert_eq!(
        trace.events,
        [
            "launch 0", "launch 1", "wait 0", "launch 2", "wait 1", "wait 2"
        ]
    );
    assert_eq!(trace.answered, (0..12).collect::<Vec<u32>>());
}

#[test]
fn a_batch_alone_is_waited_for_at_once_not_held_for_a_next_one() {
    let (runner, trace, release) = fake_stream_runner();
    let replies = queue(&runner, 0..4);
    release.send(()).unwrap();
    // Nothing else is due: the answer comes without another submission or the shutdown.
    for reply in &replies {
        recv(reply).unwrap();
    }
    assert_eq!(trace.lock().unwrap().events, ["launch 0", "wait 0"]);
    runner.shutdown(Duration::from_secs(5)).unwrap();
}

#[test]
fn shutdown_completes_every_batch_in_flight_and_runs_what_was_queued() {
    let (runner, trace, release) = fake_stream_runner();
    // Two full batches and a partial one that only the shutdown releases.
    let mut replies = queue(&runner, 0..4);
    replies.extend(queue(&runner, 4..10));
    let releaser = release_once_closed(runner.handle(), release);
    runner.shutdown(Duration::from_secs(5)).unwrap();
    releaser.join().unwrap();
    for reply in &replies {
        recv(reply).unwrap();
    }
    let trace = trace.lock().unwrap();
    assert_eq!(trace.answered, (0..10).collect::<Vec<u32>>());
    assert_eq!(
        trace.left, 0,
        "nothing was left in flight when the thread ended"
    );
    assert_eq!(
        trace
            .events
            .iter()
            .filter(|e| e.starts_with("wait"))
            .count(),
        3
    );
    assert_eq!(
        trace.events,
        [
            "launch 0", "launch 1", "wait 0", "launch 2", "wait 1", "wait 2"
        ],
        "the partial batch went behind a batch in flight, which only the shutdown does"
    );
}

/// Releases a held batch once `handle`'s runner is shutting down, so that the runner decides about
/// what is queued behind it with the shutdown already asked for. A job of more rows than a batch
/// holds is never queued, and is answered `Closed` once the runner takes no more work.
fn release_once_closed(
    handle: RunnerHandle<TestJob, u32>,
    release: mpsc::Sender<()>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let (mut probe, _reply) = job(0);
        let asked = Instant::now();
        loop {
            match handle.submit(sized_submission(probe, 5, None)) {
                Err(SubmitError::TooManyRows(refused)) => probe = refused.item,
                Err(SubmitError::Closed(_)) => break,
                other => panic!("a job of 5 rows was not refused: {other:?}"),
            }
            assert!(
                asked.elapsed() < Duration::from_secs(5),
                "the runner was never shut down"
            );
            std::thread::yield_now();
        }
        release.send(()).unwrap();
    })
}

/// Runs each batch to its answers inside the launch, but for the first, which it holds and then
/// keeps in flight until it is waited for: the runner decides about what is queued behind it as it
/// does while the card works.
struct KeptBusy<F> {
    run: F,
    hold_first: Option<Hold>,
    flying: bool,
    /// Set when a batch is launched while the first is still in flight.
    behind: Arc<AtomicBool>,
}

impl<F: FnMut(Batch<TestJob, u32>) + Send + 'static> Executor<TestJob, u32> for KeptBusy<F> {
    fn launch(&mut self, batch: Batch<TestJob, u32>) {
        if let Some(hold) = self.hold_first.take() {
            hold.wait();
            self.flying = true;
            return;
        }
        if self.flying {
            self.behind.store(true, Ordering::SeqCst);
        }
        (self.run)(batch);
    }

    fn complete_oldest(&mut self) {
        self.flying = false;
    }

    fn in_flight(&self) -> usize {
        usize::from(self.flying)
    }
}

/// A runner over a [`KeptBusy`] that echoes, held inside its first launch.
struct HeldRunner {
    runner: ModelRunner<TestJob, u32>,
    /// The jobs of each batch run after the held one.
    seen: Arc<Mutex<Vec<usize>>>,
    /// Whether one of them was launched while the held one was still in flight.
    behind: Arc<AtomicBool>,
    release: mpsc::Sender<()>,
}

fn kept_busy(delay: Duration) -> HeldRunner {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let behind = Arc::new(AtomicBool::new(false));
    let (hold_first, entered, release) = hold();
    let exec = KeptBusy {
        run: echo(Arc::clone(&seen)),
        hold_first: Some(hold_first),
        flying: false,
        behind: Arc::clone(&behind),
    };
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(delay),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        move || Ok(exec),
    )
    .unwrap();
    drop(queue(&runner, 0..1));
    entered.recv_timeout(Duration::from_secs(5)).unwrap();
    HeldRunner {
        runner,
        seen,
        behind,
        release,
    }
}
