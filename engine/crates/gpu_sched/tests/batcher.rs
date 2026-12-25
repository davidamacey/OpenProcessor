//! The per-model dynamic batcher on a manual clock (plan 6.2).

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers and property bodies panic on a broken fixture"
)]

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

use gpu_sched::{
    Batch, BatcherConfig, BatcherConfigError, BatcherCore, Class, Clock, FairnessKey, ManualClock,
    Poll, Polled, Refused, Submission,
};
use proptest::prelude::*;

#[path = "batcher/idle.rs"]
mod idle;

const MS: Duration = Duration::from_millis(1);

fn cfg(preferred: &[u32], max_batch: u32, delay: Duration, queue: usize) -> BatcherConfig {
    BatcherConfig {
        preferred_batch_sizes: preferred.to_vec(),
        max_batch,
        max_queue_delay: delay,
        max_queue_size: queue,
    }
}

fn batcher<K: Clone + Eq + std::hash::Hash>(c: BatcherConfig) -> BatcherCore<u32, K> {
    BatcherCore::new(c).unwrap()
}

fn owner(n: u8) -> FairnessKey {
    FairnessKey([n; 16])
}

fn item<K>(class: Class, who: u8, key: K, item: u32) -> Submission<u32, K> {
    Submission {
        class,
        fairness: owner(who),
        key,
        rows: NonZeroU32::MIN,
        delay: None,
        deadline: None,
        item,
    }
}

/// The error a full class gives.
fn expect_busy<T: std::fmt::Debug>(refused: Refused<T>) -> gpu_sched::Busy<T> {
    match refused {
        Refused::Busy(busy) => busy,
        other @ Refused::TooManyRows(_) => panic!("expected Busy, got {other:?}"),
    }
}

fn with_deadline<K>(mut s: Submission<u32, K>, at: Instant) -> Submission<u32, K> {
    s.deadline = Some(at);
    s
}

fn with_rows<K>(mut s: Submission<u32, K>, rows: u32) -> Submission<u32, K> {
    s.rows = NonZeroU32::new(rows).unwrap();
    s
}

/// The batch, or `None` when the batcher waits or is empty.
fn ready<K>(p: Polled<u32, K>) -> Option<Batch<u32, K>> {
    match p.next {
        Poll::Ready(b) => Some(b),
        Poll::WaitUntil(_) | Poll::Empty => None,
    }
}

fn ids<K>(b: &Batch<u32, K>) -> Vec<u32> {
    b.items.iter().map(|i| i.item).collect()
}

/// A poll while a batch of the model is in flight: the preferred sizes and the delays hold.
fn poll_busy<K: Clone + Eq + std::hash::Hash>(
    b: &mut BatcherCore<u32, K>,
    now: Instant,
) -> Polled<u32, K> {
    b.poll(now, false)
}

#[test]
fn sends_at_the_largest_preferred_size_immediately() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[4, 8], 8, 10 * MS, 64));
    for i in 0..3 {
        b.submit(item(Class::Ingest, 1, (), i), t0).unwrap();
    }
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 10 * MS));
    b.submit(item(Class::Ingest, 1, (), 3), t0).unwrap();
    assert_eq!(ids(&ready(poll_busy(&mut b, t0)).unwrap()), [0, 1, 2, 3]);
    // Nine queued: eight is the largest preferred size and the cap, it goes at once; the ninth
    // waits for its delay.
    for i in 10..19 {
        b.submit(item(Class::Ingest, 1, (), i), t0).unwrap();
    }
    assert_eq!(ready(poll_busy(&mut b, t0)).unwrap().items.len(), 8);
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(_)));
}

#[test]
fn a_batch_that_leaves_between_two_preferred_sizes_takes_everything_queued() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[2, 4], 8, 10 * MS, 64));
    for i in 0..7 {
        b.submit(item(Class::Ingest, 1, (), i), t0).unwrap();
    }
    // 7 queued, cap 8: the preferred sizes let the batch leave now, the cap says how much it takes.
    assert_eq!(
        ids(&ready(poll_busy(&mut b, t0)).unwrap()),
        [0, 1, 2, 3, 4, 5, 6]
    );
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::Empty));
}

#[test]
fn two_calls_of_several_rows_share_a_batch() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[4, 8, 16, 32], 32, 10 * MS, 64));
    b.submit(with_rows(item(Class::Ingest, 1, (), 0), 5), t0)
        .unwrap();
    b.submit(with_rows(item(Class::Ingest, 2, (), 1), 5), t0)
        .unwrap();
    let batch = ready(poll_busy(&mut b, t0)).unwrap();
    assert_eq!((ids(&batch), batch.rows()), (vec![0, 1], 10));
    assert!(b.is_empty());
}

#[test]
fn a_batch_is_filled_with_whole_calls_and_the_one_that_does_not_fit_leads_the_next() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[4], 8, 10 * MS, 64));
    for (id, rows) in [(0, 5), (1, 2), (2, 5)] {
        b.submit(with_rows(item(Class::Ingest, 1, (), id), rows), t0)
            .unwrap();
    }
    // Twelve rows for a cap of eight: five and two fit, the last five are not split.
    let first = ready(poll_busy(&mut b, t0)).unwrap();
    assert_eq!((ids(&first), first.rows()), (vec![0, 1], 7));
    assert_eq!(ids(&ready(poll_busy(&mut b, t0)).unwrap()), [2]);
}

#[test]
fn a_batch_filled_past_its_preferred_size_keeps_the_queue_order() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[2], 8, 10 * MS, 64));
    for i in 0..3 {
        b.submit(item(Class::Ingest, 1, (), i), t0).unwrap();
    }
    b.submit(item(Class::Ingest, 2, (), 50), t0).unwrap();
    b.submit(item(Class::Interactive, 9, (), 200), t0).unwrap();
    // The higher class first, then the owners in turn, each owner's items in order.
    assert_eq!(
        ids(&ready(poll_busy(&mut b, t0)).unwrap()),
        [200, 0, 50, 1, 2]
    );
}

#[test]
fn without_preferred_sizes_only_the_cap_or_the_delay_sends() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 4, 10 * MS, 64));
    for i in 0..3 {
        b.submit(item(Class::Ingest, 1, (), i), t0).unwrap();
    }
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(_)));
    b.submit(item(Class::Ingest, 1, (), 3), t0).unwrap();
    assert_eq!(ready(poll_busy(&mut b, t0)).unwrap().items.len(), 4);
}

#[test]
fn sends_a_partial_batch_at_max_queue_delay() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = batcher(cfg(&[4, 8], 8, 10 * MS, 64));
    b.submit(item(Class::Ingest, 1, (), 0), t0).unwrap();
    clock.advance(4 * MS);
    b.submit(item(Class::Ingest, 1, (), 1), clock.now())
        .unwrap();
    clock.advance(5 * MS);
    assert!(
        matches!(poll_busy(&mut b, clock.now()).next, Poll::WaitUntil(at) if at == t0 + 10 * MS)
    );
    clock.advance(MS);
    let batch = ready(poll_busy(&mut b, clock.now())).unwrap();
    assert_eq!(ids(&batch), [0, 1]);
    assert_eq!(batch.items[0].queued, 10 * MS);
    assert_eq!(batch.items[1].queued, 6 * MS);
    assert!(matches!(poll_busy(&mut b, clock.now()).next, Poll::Empty));
}

#[test]
fn the_delay_timer_is_never_extended_by_later_arrivals() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = batcher(cfg(&[], 64, 10 * MS, 64));
    b.submit(item(Class::Ingest, 1, (), 0), t0).unwrap();
    // A steady trickle never pushes the oldest item's deadline out.
    for i in 1..10 {
        clock.advance(MS);
        b.submit(item(Class::Ingest, 1, (), i), clock.now())
            .unwrap();
        assert!(
            matches!(poll_busy(&mut b, clock.now()).next, Poll::WaitUntil(at) if at == t0 + 10 * MS)
        );
    }
    clock.advance(MS);
    assert_eq!(clock.now(), t0 + 10 * MS);
    assert_eq!(
        ready(poll_busy(&mut b, clock.now())).unwrap().items.len(),
        10
    );
}

#[test]
fn the_timer_after_a_full_batch_belongs_to_the_oldest_item_left() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = batcher(cfg(&[2], 2, 10 * MS, 64));
    b.submit(item(Class::Ingest, 1, (), 0), t0).unwrap();
    clock.advance(6 * MS);
    for i in 1..3 {
        b.submit(item(Class::Ingest, 1, (), i), clock.now())
            .unwrap();
    }
    assert_eq!(ids(&ready(poll_busy(&mut b, clock.now())).unwrap()), [0, 1]);
    // Item 2 arrived at t0+6ms: it waits until t0+16ms, not from the time of the last dispatch.
    assert!(
        matches!(poll_busy(&mut b, clock.now()).next, Poll::WaitUntil(at) if at == t0 + 16 * MS)
    );
}

#[test]
fn incompatible_keys_never_share_a_batch() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 8, Duration::ZERO, 64));
    let shape_of = |i: u32| {
        if i.is_multiple_of(3) {
            "336x336"
        } else {
            "224x224"
        }
    };
    for i in 0..12 {
        b.submit(
            item(Class::Ingest, u8::try_from(i % 2).unwrap(), shape_of(i), i),
            t0,
        )
        .unwrap();
    }
    let mut seen = Vec::new();
    while let Poll::Ready(batch) = poll_busy(&mut b, t0).next {
        for i in &batch.items {
            assert_eq!(shape_of(i.item), batch.key);
        }
        seen.extend(ids(&batch));
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..12).collect::<Vec<_>>());
}

#[test]
fn a_full_class_refuses_with_a_retry_hint() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 4, 2 * MS, 2));
    b.submit(item(Class::Ingest, 1, (), 0), t0).unwrap();
    b.submit(item(Class::Ingest, 1, (), 1), t0).unwrap();
    let busy = expect_busy(b.submit(item(Class::Ingest, 1, (), 2), t0).unwrap_err());
    assert_eq!(busy.item, 2);
    assert_eq!(busy.retry_after, 2 * MS);
    b.record_exec(50 * MS);
    let busy = expect_busy(b.submit(item(Class::Ingest, 1, (), 3), t0).unwrap_err());
    assert_eq!(busy.retry_after, 50 * MS);
    assert_eq!(b.len(), 2, "a refused item is not queued");
    // The bound is per class.
    b.submit(item(Class::Interactive, 1, (), 4), t0).unwrap();
}

#[test]
fn dispatch_is_strict_priority_then_fifo_inside_a_class() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 1, Duration::ZERO, 64));
    b.submit(item(Class::Ingest, 9, (), 100), t0).unwrap();
    b.submit(item(Class::Interactive, 9, (), 200), t0).unwrap();
    for i in 0..4 {
        b.submit(item(Class::Background, 1, (), i), t0).unwrap();
    }
    b.submit(item(Class::Interactive, 9, (), 201), t0).unwrap();
    let mut order = Vec::new();
    while let Poll::Ready(batch) = poll_busy(&mut b, t0).next {
        order.extend(ids(&batch));
    }
    assert_eq!(order, [200, 201, 100, 0, 1, 2, 3]);
}

#[test]
fn a_higher_class_leads_a_mixed_batch() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[3], 3, 10 * MS, 64));
    b.submit(item(Class::Background, 1, (), 1), t0).unwrap();
    b.submit(item(Class::Background, 1, (), 2), t0).unwrap();
    b.submit(item(Class::Interactive, 1, (), 3), t0).unwrap();
    let batch = ready(poll_busy(&mut b, t0)).unwrap();
    assert_eq!(ids(&batch), [3, 1, 2]);
    assert_eq!(batch.items[0].class, Class::Interactive);
}

#[test]
fn round_robin_between_owners_inside_a_class() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 1, Duration::ZERO, 64));
    for i in 0..4 {
        b.submit(item(Class::Ingest, 1, (), i), t0).unwrap();
    }
    b.submit(item(Class::Ingest, 2, (), 50), t0).unwrap();
    let mut order = Vec::new();
    while let Poll::Ready(batch) = poll_busy(&mut b, t0).next {
        order.extend(ids(&batch));
    }
    assert_eq!(order, [0, 50, 1, 2, 3]);
}

#[test]
fn an_expired_deadline_is_dropped_before_dispatch() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = batcher(cfg(&[], 4, 5 * MS, 64));
    b.submit(
        with_deadline(item(Class::Ingest, 1, (), 0), t0 + 3 * MS),
        t0,
    )
    .unwrap();
    b.submit(item(Class::Ingest, 1, (), 1), t0).unwrap();
    // Before the deadline the wake-up is the earlier of the deadline and the delay.
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 3 * MS));
    clock.advance(5 * MS);
    let polled = poll_busy(&mut b, clock.now());
    assert_eq!(polled.expired, [0], "the expired item is handed back");
    let batch = ready(Polled {
        expired: Vec::new(),
        next: polled.next,
    })
    .unwrap();
    assert_eq!(ids(&batch), [1], "and never shares a batch");
    assert!(b.is_empty());
}

#[test]
fn a_deadline_exactly_now_is_expired_and_a_future_one_is_not() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = batcher(cfg(&[], 1, Duration::ZERO, 64));
    b.submit(with_deadline(item(Class::Ingest, 1, (), 0), t0), t0)
        .unwrap();
    b.submit(
        with_deadline(item(Class::Ingest, 2, (), 1), t0 + 100 * MS),
        t0,
    )
    .unwrap();
    let polled = poll_busy(&mut b, t0);
    assert_eq!(polled.expired, [0]);
    assert_eq!(
        ids(&ready(Polled {
            expired: Vec::new(),
            next: polled.next
        })
        .unwrap()),
        [1]
    );
}

#[test]
fn flush_also_drops_the_expired_and_sends_the_rest_ignoring_the_delay() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[4], 4, 10 * MS, 64));
    b.submit(with_deadline(item(Class::Ingest, 1, (), 0), t0), t0)
        .unwrap();
    b.submit(item(Class::Ingest, 1, (), 1), t0).unwrap();
    let flushed = b.flush(t0);
    assert_eq!(flushed.expired, [0]);
    assert_eq!(
        ids(&ready(Polled {
            expired: Vec::new(),
            next: flushed.next
        })
        .unwrap()),
        [1]
    );
    assert!(matches!(b.flush(t0).next, Poll::Empty));
}

#[test]
fn cancelled_items_leave_the_queue_and_their_group_before_dispatch() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[4], 8, 10 * MS, 64));
    for i in 0..4 {
        b.submit(
            with_deadline(item(Class::Ingest, 1, (), i), t0 + 50 * MS),
            t0,
        )
        .unwrap();
    }
    let mut gone = b.cancel_where(|i| i % 2 == 0);
    gone.sort_unstable();
    assert_eq!(gone, [0, 2]);
    // Two left: no preferred batch, so it waits for the delay instead of sending 4.
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(_)));
    assert_eq!(
        ids(&ready(poll_busy(&mut b, t0 + 10 * MS)).unwrap()),
        [1, 3]
    );
    assert!(
        b.cancel_where(|_| true).is_empty(),
        "nothing left to cancel"
    );
}

#[test]
fn a_panicking_cancel_predicate_leaves_the_batcher_consistent() {
    let t0 = ManualClock::default().now();
    let mut b = batcher(cfg(&[], 8, Duration::ZERO, 64));
    for i in 0..4 {
        b.submit(
            with_deadline(item(Class::Ingest, 1, (), i), t0 + 50 * MS),
            t0,
        )
        .unwrap();
    }
    let hit = catch_unwind(AssertUnwindSafe(|| {
        b.cancel_where(|i| {
            assert!(*i != 2, "a bad predicate");
            *i == 0
        })
    }));
    assert!(hit.is_err());
    // Item 0 left before the panic and the books agree with the queue: the other three still go.
    assert_eq!(b.len(), 3);
    let batch = ready(poll_busy(&mut b, t0)).unwrap();
    assert_eq!(ids(&batch), [1, 2, 3]);
    assert!(b.is_empty());
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::Empty));
    // New work is accepted afterwards.
    b.submit(item(Class::Interactive, 1, (), 9), t0).unwrap();
    assert_eq!(ids(&ready(poll_busy(&mut b, t0)).unwrap()), [9]);
}

#[test]
fn an_invalid_configuration_is_refused_with_its_rule() {
    let new = |c: BatcherConfig| BatcherCore::<u32, ()>::new(c).unwrap_err();
    assert_eq!(new(cfg(&[], 0, MS, 4)), BatcherConfigError::ZeroMaxBatch);
    assert_eq!(new(cfg(&[], 4, MS, 0)), BatcherConfigError::ZeroQueueSize);
    for sizes in [vec![8, 4], vec![4, 4], vec![0, 2], vec![2, 9]] {
        assert_eq!(
            new(cfg(&sizes, 8, MS, 4)),
            BatcherConfigError::BadPreferredSizes {
                sizes: sizes.clone(),
                max: 8
            },
            "{sizes:?}"
        );
    }
    assert!(BatcherCore::<u32, ()>::new(cfg(&[1, 8], 8, MS, 4)).is_ok());
}

#[derive(Debug, Clone)]
enum Op {
    Submit(u8, bool),
    Advance(u8),
    Poll,
    Cancel(u8),
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (0u8..4, any::<bool>()).prop_map(|(j, d)| Op::Submit(j, d)),
        1 => (0u8..20).prop_map(Op::Advance),
        3 => Just(Op::Poll),
        1 => (0u8..4).prop_map(Op::Cancel),
    ]
}

proptest! {
    /// Every accepted item ends in exactly one place (dispatched, expired or cancelled), every
    /// batch is within the cap and of one key, nothing dispatched was already expired, and a
    /// job's items come out in order.
    #[test]
    fn items_are_neither_lost_nor_duplicated(ops in proptest::collection::vec(op(), 1..200)) {
        let clock = ManualClock::default();
        let mut b = batcher(cfg(&[2, 4], 4, 5 * MS, 8));
        let mut next: HashMap<u8, u32> = HashMap::new();
        let mut accepted = Vec::new();
        let (mut out, mut dropped) = (Vec::new(), Vec::new());
        for op in ops {
            match op {
                Op::Submit(job, with_deadline) => {
                    let idx = next.entry(job).or_default();
                    let id = u32::from(job) * 1000 + *idx;
                    let s = Submission {
                        class: Class::ALL[usize::from(job % 3)],
                        fairness: owner(job),
                        key: job % 2,
                        rows: NonZeroU32::MIN,
                        delay: None,
                        deadline: with_deadline.then(|| clock.now() + 7 * MS),
                        item: id,
                    };
                    if b.submit(s, clock.now()).is_ok() {
                        accepted.push(id);
                        *idx += 1;
                    }
                }
                Op::Advance(ms) => clock.advance(MS * u32::from(ms)),
                Op::Poll => {
                    let polled = poll_busy(&mut b, clock.now());
                    dropped.extend(polled.expired);
                    if let Poll::Ready(batch) = polled.next {
                        prop_assert!(!batch.items.is_empty() && batch.items.len() <= 4);
                        for i in &batch.items {
                            prop_assert_eq!(u8::try_from(i.item / 1000).unwrap() % 2, batch.key);
                        }
                        out.extend(ids(&batch));
                    }
                }
                Op::Cancel(job) => {
                    dropped.extend(b.cancel_where(|i| i / 1000 == u32::from(job)));
                }
            }
        }
        loop {
            let flushed = b.flush(clock.now());
            dropped.extend(flushed.expired);
            let Poll::Ready(batch) = flushed.next else { break };
            out.extend(ids(&batch));
        }
        prop_assert!(b.is_empty());
        let mut all: Vec<u32> = out.iter().chain(&dropped).copied().collect();
        all.sort_unstable();
        accepted.sort_unstable();
        prop_assert_eq!(all, accepted);
        for job in 0..4u32 {
            let seq: Vec<u32> = out.iter().copied().filter(|i| i / 1000 == job).collect();
            prop_assert!(seq.windows(2).all(|w| w[0] < w[1]), "job {} out of order: {:?}", job, seq);
        }
    }

    /// The batcher never waits forever: with one key, once the oldest queued item has waited
    /// the delay (or its deadline passed) a poll makes progress, and `WaitUntil` always names a
    /// time after now at which a poll does.
    #[test]
    fn a_poll_at_the_wake_time_makes_progress(
        arrivals in proptest::collection::vec((0u8..6, proptest::option::of(1u8..12)), 1..40),
    ) {
        let clock = ManualClock::default();
        let mut b = batcher(cfg(&[3], 5, 9 * MS, 64));
        for (n, (gap, deadline_in)) in arrivals.iter().enumerate() {
            clock.advance(MS * u32::from(*gap));
            let s = Submission {
                class: Class::Ingest,
                fairness: owner(0),
                key: (),
                rows: NonZeroU32::MIN,
                delay: None,
                deadline: deadline_in.map(|d| clock.now() + MS * u32::from(d)),
                item: u32::try_from(n).unwrap(),
            };
            b.submit(s, clock.now()).unwrap();
        }
        let mut steps = 0;
        while !b.is_empty() {
            steps += 1;
            prop_assert!(steps < 200, "no progress");
            let polled = poll_busy(&mut b, clock.now());
            match polled.next {
                Poll::Ready(_) => {}
                Poll::WaitUntil(at) => {
                    prop_assert!(at > clock.now(), "wake time not in the future");
                    clock.advance(at - clock.now());
                }
                Poll::Empty => prop_assert!(b.is_empty()),
            }
        }
    }
}
