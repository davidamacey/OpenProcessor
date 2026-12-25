//! The time a call may take: its place in the queue is bounded by the request's deadline, its run by
//! the per-call timeout, which starts with its batch.

use std::num::NonZeroU32;

use gpu_runtime::Job;
use gpu_sched::Submission;

use super::super::in_process::answer_within;
use super::*;

const LIMIT: Duration = Duration::from_secs(15);

const fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

/// A job that starts after `queued`, runs for `runs` and is answered, on the test's own clock; what
/// its caller gets with `request` left, and when.
async fn call_that(
    queued: Duration,
    runs: Duration,
    request: Duration,
) -> (Option<Result<Outputs, JobError>>, Duration) {
    let (job, answer, flight) = InferJob::new(1, vec![], vec![], None);
    let began = Instant::now();
    let runner = tokio::spawn(async move {
        tokio::time::sleep(queued).await;
        job.start();
        tokio::time::sleep(runs).await;
        // a unit split after an out-of-memory error starts its pieces again
        job.start();
        job.finish(Ok(vec![]));
    });
    let reply = answer_within(answer, &flight, LIMIT, began + request).await;
    let took = began.elapsed();
    runner.await.expect("the runner ends");
    assert!(flight.is_over());
    assert_eq!(Arc::strong_count(&flight), 1, "nothing else holds the call");
    (reply.map(|r| r.expect("the job was answered")), took)
}

#[tokio::test(start_paused = true)]
async fn a_call_queued_for_longer_than_the_limit_is_answered_when_its_run_is_short() {
    let (reply, took) = call_that(secs(20), secs(1), secs(60)).await;
    assert!(matches!(reply, Some(Ok(_))), "{reply:?}");
    assert!((secs(21)..secs(22)).contains(&took), "{took:?}");
}

#[tokio::test(start_paused = true)]
async fn a_call_that_runs_for_longer_than_the_limit_is_given_up_on_wherever_it_waited() {
    for queued in [secs(0), secs(20)] {
        let (reply, took) = call_that(queued, secs(16), secs(60)).await;
        assert!(reply.is_none(), "{reply:?}");
        let limit = queued + LIMIT;
        assert!((limit..limit + secs(1)).contains(&took), "{took:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn no_call_outlives_the_deadline_of_its_request() {
    // still queued at the deadline, then running at it
    for (queued, runs) in [(secs(40), secs(1)), (secs(25), secs(10))] {
        let (reply, took) = call_that(queued, runs, secs(30)).await;
        assert!(reply.is_none(), "{reply:?}");
        assert!((secs(30)..secs(31)).contains(&took), "{took:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_job_dropped_in_the_queue_ends_the_wait_at_once() {
    let (job, answer, flight) = InferJob::new(1, vec![], vec![], None);
    drop(job);
    let began = Instant::now();
    let reply = answer_within(answer, &flight, LIMIT, began + secs(60)).await;
    assert!(matches!(reply, Some(Err(_))), "{reply:?}");
    assert!(began.elapsed() < secs(1));
}

/// The same rule through the registry's queue and its runner. The unit in front belongs to no call,
/// so nothing but the call behind it is timed. The clock is moved by hand: a task that is always
/// ready keeps it still, however long the runner's thread takes on a busy host.
#[tokio::test(start_paused = true)]
async fn a_call_behind_a_slow_unit_is_answered_after_the_limit_has_passed_in_the_queue() {
    let c = card_with(8 * MIB, LIMIT);
    let held = load_gated(&c, "gate", 4);
    let (job, _answer, _flight) = InferJob::new(0, vec![], vec!["output0".into()], None);
    c.registry
        .acquire::<InferJob, ShapeKey>(&ModelId::new("gate"))
        .expect("the gated model is loaded")
        .submit(Submission {
            class: Class::Interactive,
            fairness: FairnessKey([0; 16]),
            key: ShapeKey::of(&[]),
            rows: NonZeroU32::MIN,
            delay: None,
            deadline: None,
            item: job,
        })
        .expect("the queue is empty");
    held.entered.recv().expect("the unit in front runs");
    let behind = spawn_call(&c, "gate");
    tokio::task::yield_now().await;
    tokio::time::advance(LIMIT + secs(1)).await;
    tokio::task::yield_now().await;
    assert!(!behind.is_finished(), "given up on while it was queued");
    held.open();
    while !behind.is_finished() {
        tokio::task::yield_now().await;
    }
    behind
        .await
        .expect("joined")
        .expect("its wait in the queue is not its run");
}
