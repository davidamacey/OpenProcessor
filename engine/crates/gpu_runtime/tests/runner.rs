//! The runner thread alone: a graceful shutdown that runs what is queued, bounded waits, setup errors.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpu_runtime::{JobError, LoadError, ModelId, ModelRunner, RunnerError, SubmitError};
use gpu_sched::{Batch, BatcherConfig, BatcherCore, SystemClock};

#[expect(dead_code, reason = "each test binary uses part of the fixtures")]
mod common;
use common::{TestJob, job, recv, sized_submission, submission};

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
    let seen = Arc::new(Mutex::new(Vec::new()));
    let exec = echo(Arc::clone(&seen));
    // A delay far longer than the test: only the shutdown can release these.
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(Duration::from_secs(600)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        move || Ok(exec),
    )
    .unwrap();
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
    runner.shutdown(Duration::from_secs(5)).unwrap();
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
    let seen = Arc::new(Mutex::new(Vec::new()));
    let exec = echo(Arc::clone(&seen));
    // A config delay far longer than the test: only the job's own zero delay can release them.
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(Duration::from_secs(600)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        move || Ok(exec),
    )
    .unwrap();
    let handle = runner.handle();
    let (waiting, waiting_rx) = job(1);
    handle.submit(submission(waiting)).unwrap();
    let (now, now_rx) = job(2);
    handle
        .submit(sized_submission(now, 1, Some(Duration::ZERO)))
        .unwrap();
    assert_eq!(recv(&now_rx).unwrap(), 3);
    assert_eq!(recv(&waiting_rx).unwrap(), 2, "it left in the same batch");
    assert_eq!(*seen.lock().unwrap(), vec![2]);
    runner.shutdown(Duration::from_secs(5)).unwrap();
}
