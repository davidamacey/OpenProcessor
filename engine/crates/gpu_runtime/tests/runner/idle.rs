//! An idle runner launches what waits; a busy one gathers it (plan 34, opportunistic batching).

use super::{
    Arc, Batch, Duration, HeldRunner, ModelId, ModelRunner, Mutex, Ordering, SystemClock, TestJob,
    core, echo, hold, kept_busy, queue, recv,
};

#[test]
fn a_call_on_an_idle_runner_leaves_at_once_whatever_the_delay() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let exec = echo(Arc::clone(&seen));
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(Duration::from_secs(600)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        move || Ok(exec),
    )
    .unwrap();
    let replies = queue(&runner, 0..1);
    assert_eq!(recv(&replies[0]).unwrap(), 1);
    assert_eq!(*seen.lock().unwrap(), vec![1]);
    runner.shutdown(Duration::from_secs(5)).unwrap();
}

#[test]
fn calls_behind_a_batch_in_flight_leave_as_one_batch_once_it_is_waited_for() {
    let HeldRunner {
        runner,
        seen,
        behind,
        release,
    } = kept_busy(Duration::from_secs(600));
    let replies = queue(&runner, 0..3);
    release.send(()).unwrap();
    for reply in &replies {
        recv(reply).unwrap();
    }
    assert_eq!(*seen.lock().unwrap(), vec![3]);
    assert!(
        !behind.load(Ordering::SeqCst),
        "neither due nor full, so not launched behind the batch in flight"
    );
    runner.shutdown(Duration::from_secs(5)).unwrap();
}

#[test]
fn calls_that_arrive_while_a_batch_runs_inside_its_launch_leave_as_one_batch_after_it() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut run = echo(Arc::clone(&seen));
    let (hold_first, entered, release) = hold();
    let mut hold_first = Some(hold_first);
    // nothing is ever in flight, as with a launch that runs a batch to its end
    let exec = move |batch: Batch<TestJob, u32>| {
        if let Some(hold) = hold_first.take() {
            hold.wait();
        }
        run(batch);
    };
    let runner = ModelRunner::spawn(
        ModelId::new("m"),
        core(Duration::from_secs(600)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        move || Ok(exec),
    )
    .unwrap();
    let mut replies = queue(&runner, 0..1);
    entered.recv_timeout(Duration::from_secs(5)).unwrap();
    replies.extend(queue(&runner, 1..4));
    release.send(()).unwrap();
    for reply in &replies {
        recv(reply).unwrap();
    }
    assert_eq!(*seen.lock().unwrap(), vec![1, 3]);
    runner.shutdown(Duration::from_secs(5)).unwrap();
}
