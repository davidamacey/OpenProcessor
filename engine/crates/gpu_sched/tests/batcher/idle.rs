//! The idle model: nothing of it is in flight, so nothing is worth waiting for.

use gpu_sched::{Class, Clock, ManualClock, Poll};

use super::{Duration, MS, batcher, cfg, ids, item, ready, with_deadline};

#[test]
fn one_call_on_an_idle_model_leaves_at_once_whatever_the_delay() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[4, 8], 8, 5 * MS, 64));
    b.submit(item(Class::Ingest, 1, (), 0), t0).unwrap();
    let batch = ready(b.poll(t0, true)).unwrap();
    assert_eq!(ids(&batch), [0]);
    assert_eq!(batch.items[0].queued, Duration::ZERO);
    assert!(matches!(b.poll(t0, true).next, Poll::Empty));
}

#[test]
fn with_a_batch_in_flight_the_same_call_waits_for_its_due_time_or_a_preferred_size() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[4, 8], 8, 5 * MS, 64));
    b.submit(item(Class::Ingest, 1, (), 0), t0).unwrap();
    assert!(matches!(b.poll(t0, false).next, Poll::WaitUntil(at) if at == t0 + 5 * MS));
    assert_eq!(ids(&ready(b.poll(t0 + 5 * MS, false)).unwrap()), [0]);
    for i in 1..5 {
        b.submit(item(Class::Ingest, 1, (), i), t0 + 5 * MS)
            .unwrap();
    }
    assert_eq!(
        ids(&ready(b.poll(t0 + 5 * MS, false)).unwrap()),
        [1, 2, 3, 4]
    );
}

#[test]
fn calls_gathered_while_the_model_was_busy_leave_as_one_batch_when_it_is_idle() {
    let clock = ManualClock::default();
    let mut b = batcher(cfg(&[8], 8, 5 * MS, 64));
    for i in 0..3 {
        b.submit(item(Class::Ingest, 1, (), i), clock.now())
            .unwrap();
        assert!(matches!(
            b.poll(clock.now(), false).next,
            Poll::WaitUntil(_)
        ));
        clock.advance(MS);
    }
    let batch = ready(b.poll(clock.now(), true)).unwrap();
    assert_eq!(ids(&batch), [0, 1, 2]);
}

#[test]
fn an_idle_model_takes_every_shape_in_queue_order_and_no_more_than_the_cap() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 2, 600 * MS, 64));
    for i in 0..3 {
        b.submit(item(Class::Ingest, 1, "a", i), t0).unwrap();
    }
    b.submit(item(Class::Interactive, 2, "b", 10), t0).unwrap();
    let mut batches = Vec::new();
    loop {
        match b.poll(t0, true).next {
            Poll::Ready(batch) => batches.push((batch.key, ids(&batch))),
            Poll::Empty => break,
            Poll::WaitUntil(at) => panic!("an idle model was told to wait until {at:?}"),
        }
    }
    assert_eq!(
        batches,
        [("b", vec![10]), ("a", vec![0, 1]), ("a", vec![2])]
    );
}

#[test]
fn an_idle_model_still_drops_an_expired_call_instead_of_running_it() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 4, 5 * MS, 64));
    b.submit(with_deadline(item(Class::Ingest, 1, (), 0), t0), t0)
        .unwrap();
    let polled = b.poll(t0, true);
    assert_eq!(polled.expired, [0]);
    assert!(matches!(polled.next, Poll::Empty));
}
