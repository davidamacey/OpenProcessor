//! Rows-aware batching and the per-call delay (plan 06 L1, plan 05 L-a):
//! a request's batch dimension counts toward the batch, and the delay timer starts at the oldest
//! request.
//!
//! The fairness cases at the end are the starvation proof: photos and videos share the ingest class
//! and take turns by fairness key whichever of them floods the model.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use gpu_sched::{
    Batch, BatcherConfig, BatcherCore, Class, Clock, FairnessKey, ManualClock, Poll, Polled,
    Refused, Submission,
};

const MS: Duration = Duration::from_millis(1);

fn cfg(preferred: &[u32], max_batch: u32, delay: Duration) -> BatcherConfig {
    BatcherConfig {
        preferred_batch_sizes: preferred.to_vec(),
        max_batch,
        max_queue_delay: delay,
        max_queue_size: 256,
    }
}

fn owner(n: u8) -> FairnessKey {
    FairnessKey([n; 16])
}

/// An ingest item of `rows` rows, from `who`, with its own `delay`.
fn call(who: u8, key: u8, rows: u32, delay: Option<Duration>, id: u32) -> Submission<u32, u8> {
    Submission {
        class: Class::Ingest,
        fairness: owner(who),
        key,
        rows: NonZeroU32::new(rows).unwrap(),
        delay,
        deadline: None,
        item: id,
    }
}

fn batch<K>(next: Poll<u32, K>) -> Option<Batch<u32, K>> {
    match next {
        Poll::Ready(b) => Some(b),
        Poll::WaitUntil(_) | Poll::Empty => None,
    }
}

fn ids<K>(b: &Batch<u32, K>) -> Vec<u32> {
    b.items.iter().map(|i| i.item).collect()
}

fn core(c: BatcherConfig) -> BatcherCore<u32, u8> {
    BatcherCore::new(c).unwrap()
}

fn t0() -> Instant {
    ManualClock::default().now()
}

/// A poll while a batch of the model is in flight: the preferred sizes and the delays hold.
fn poll_busy(b: &mut BatcherCore<u32, u8>, now: Instant) -> Polled<u32, u8> {
    b.poll(now, false)
}

#[test]
fn a_call_whose_rows_reach_a_preferred_size_goes_at_once() {
    let t0 = t0();
    let mut b = core(cfg(&[4, 8], 8, 10 * MS));
    b.submit(call(1, 0, 4, None, 0), t0).unwrap();
    let got = batch(poll_busy(&mut b, t0).next).expect("four rows are a preferred size");
    assert_eq!((ids(&got), got.rows()), (vec![0], 4));
}

#[test]
fn rows_not_calls_fill_the_batch_and_the_cap() {
    let t0 = t0();
    let mut b = core(cfg(&[], 8, 10 * MS));
    // Three calls of three rows: nine rows reach the cap of eight; two fit, the third waits.
    for id in 0..3 {
        b.submit(call(1, 0, 3, None, id), t0).unwrap();
    }
    let first = batch(poll_busy(&mut b, t0).next).expect("nine rows reach the cap");
    assert_eq!((ids(&first), first.rows()), (vec![0, 1], 6));
    assert!(
        matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 10 * MS),
        "three rows of eight wait for the delay"
    );
}

#[test]
fn a_batch_never_holds_more_rows_than_the_cap() {
    let t0 = t0();
    let mut b = core(cfg(&[], 5, Duration::ZERO));
    for (id, rows) in [4, 3, 1, 2, 5].into_iter().enumerate() {
        b.submit(call(1, 0, rows, None, u32::try_from(id).unwrap()), t0)
            .unwrap();
    }
    let mut seen = Vec::new();
    while let Some(got) = batch(poll_busy(&mut b, t0).next) {
        assert!(got.rows() <= 5, "{} rows", got.rows());
        seen.extend(ids(&got));
    }
    seen.sort_unstable();
    assert_eq!(seen, [0, 1, 2, 3, 4], "every call ran exactly once");
}

#[test]
fn a_call_with_more_rows_than_the_cap_is_refused_and_handed_back() {
    let t0 = t0();
    let mut b = core(cfg(&[], 4, 10 * MS));
    let Refused::TooManyRows(refused) = b.submit(call(1, 0, 5, None, 7), t0).unwrap_err() else {
        panic!("expected TooManyRows");
    };
    assert_eq!((refused.rows, refused.max_batch, refused.item), (5, 4, 7));
    assert!(b.is_empty(), "a refused call is not queued");
    b.submit(call(1, 0, 4, None, 8), t0).unwrap();
}

#[test]
fn fifo_inside_a_key_holds_when_a_big_call_does_not_fit() {
    let t0 = t0();
    let mut b = core(cfg(&[], 6, Duration::ZERO));
    // The same owner: 4 rows, then 4 rows, then 1 row. The second 4 does not fit beside the first,
    // and the 1 must not jump over it.
    b.submit(call(1, 0, 4, None, 0), t0).unwrap();
    b.submit(call(1, 0, 4, None, 1), t0).unwrap();
    b.submit(call(1, 0, 1, None, 2), t0).unwrap();
    assert_eq!(ids(&batch(poll_busy(&mut b, t0).next).unwrap()), [0]);
    assert_eq!(ids(&batch(poll_busy(&mut b, t0).next).unwrap()), [1, 2]);
}

#[test]
fn a_zero_delay_call_leaves_at_once_with_everything_queued_for_its_key() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = core(cfg(&[8], 8, 10 * MS));
    b.submit(call(1, 0, 1, None, 0), t0).unwrap();
    assert!(
        matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(_)),
        "a photo waits"
    );
    clock.advance(2 * MS);
    b.submit(call(2, 0, 1, Some(Duration::ZERO), 1), clock.now())
        .unwrap();
    let got = batch(poll_busy(&mut b, clock.now()).next).expect("the zero-delay call is due");
    assert_eq!(ids(&got), [0, 1], "the waiting photo leaves in its batch");
    assert_eq!(got.items[0].queued, 2 * MS);
}

#[test]
fn a_photo_alone_still_waits_its_delay() {
    let t0 = t0();
    let mut b = core(cfg(&[8], 8, 5 * MS));
    b.submit(call(1, 0, 1, None, 0), t0).unwrap();
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 5 * MS));
}

#[test]
fn a_zero_delay_call_does_not_release_a_group_of_another_key() {
    let t0 = t0();
    let mut b = core(cfg(&[8], 8, 5 * MS));
    b.submit(call(1, 1, 1, None, 0), t0).unwrap();
    b.submit(call(2, 0, 1, Some(Duration::ZERO), 1), t0)
        .unwrap();
    assert_eq!(ids(&batch(poll_busy(&mut b, t0).next).unwrap()), [1]);
    assert!(
        matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 5 * MS),
        "the other shape keeps its timer"
    );
}

#[test]
fn a_delay_longer_than_the_config_is_honoured_and_never_extends_the_timer_of_others() {
    let t0 = t0();
    let mut b = core(cfg(&[8], 8, 5 * MS));
    b.submit(call(1, 0, 1, Some(20 * MS), 0), t0).unwrap();
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 20 * MS));
    b.submit(call(2, 0, 1, None, 1), t0).unwrap();
    assert!(
        matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 5 * MS),
        "the group is due when its earliest item is"
    );
}

#[test]
fn the_timer_of_the_oldest_item_is_unchanged_by_a_later_one_with_the_same_delay() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = core(cfg(&[8], 8, 5 * MS));
    b.submit(call(1, 0, 1, None, 0), t0).unwrap();
    clock.advance(3 * MS);
    b.submit(call(2, 0, 1, None, 1), clock.now()).unwrap();
    assert!(
        matches!(poll_busy(&mut b, clock.now()).next, Poll::WaitUntil(at) if at == t0 + 5 * MS)
    );
}

/// The ids of the first `n` single-row dispatches (cap one row), in order.
fn dispatch_order(b: &mut BatcherCore<u32, u8>, now: Instant, n: usize) -> Vec<u32> {
    (0..n)
        .map_while(|_| batch(poll_busy(b, now).next))
        .flat_map(|got| ids(&got))
        .collect()
}

#[test]
fn photos_keep_their_turns_while_sixteen_videos_submit_zero_delay_calls() {
    let t0 = t0();
    // One row per batch makes the dispatch order the order of turns.
    let mut b = core(cfg(&[], 1, 5 * MS));
    // 16 videos each have four zero-delay calls queued; one photo owner has three calls.
    for v in 0..16_u8 {
        for k in 0..4_u32 {
            b.submit(
                call(
                    10 + v,
                    0,
                    1,
                    Some(Duration::ZERO),
                    100 + u32::from(v) * 10 + k,
                ),
                t0,
            )
            .unwrap();
        }
    }
    for p in 0..3_u32 {
        b.submit(call(1, 0, 1, None, p), t0).unwrap();
    }
    // The photo owner queued last, so it is last in the rotation: one call per round of 17
    // owners, never behind more than the 16 video calls of its round. Its calls share the
    // detector's key with the videos', so they are swept out with them and do not wait their delay.
    for round in 0..3 {
        let order = dispatch_order(&mut b, t0, 17);
        let photos: Vec<usize> = (0..order.len()).filter(|at| order[*at] < 100).collect();
        assert_eq!(photos, [16], "round {round}: {order:?}");
    }
}

/// Eight photo owners flood with six calls each, sixteen videos have one zero-delay call each;
/// the photos are of `photo_key`, the videos of key 0.
fn flooded(photo_key: u8, max_batch: u32, t0: Instant) -> BatcherCore<u32, u8> {
    let mut b = core(cfg(&[], max_batch, 5 * MS));
    for p in 0..8_u8 {
        for k in 0..6_u32 {
            b.submit(call(p + 1, photo_key, 1, None, u32::from(p) * 10 + k), t0)
                .unwrap();
        }
    }
    for v in 0..16_u8 {
        b.submit(
            call(100 + v, 0, 1, Some(Duration::ZERO), 1000 + u32::from(v)),
            t0,
        )
        .unwrap();
    }
    b
}

#[test]
fn videos_keep_their_turns_while_photos_of_the_same_shape_flood_the_model() {
    let t0 = t0();
    let mut b = flooded(0, 1, t0);
    // One key: the zero-delay calls make the whole group due, and the owners alternate. Every
    // video call is out within the first round of 24 owners, and no photo owner has two.
    let round = dispatch_order(&mut b, t0, 24);
    assert_eq!(
        round.iter().filter(|id| **id >= 1000).count(),
        16,
        "{round:?}"
    );
    for p in 0..8_u32 {
        assert_eq!(
            round.iter().filter(|id| **id / 10 == p).count(),
            1,
            "{round:?}"
        );
    }
}

#[test]
fn videos_do_not_wait_for_photos_of_another_shape_and_photos_still_run() {
    let clock = ManualClock::default();
    let t0 = clock.now();
    let mut b = flooded(1, 64, t0);
    // Another key: the photos' group is not due, so the sixteen video calls leave at once, as one
    // batch, and the photos keep the timer they were given.
    let first = batch(poll_busy(&mut b, t0).next).expect("the videos' group is due");
    assert_eq!(first.rows(), 16);
    assert!(first.items.iter().all(|i| i.item >= 1000));
    assert!(matches!(poll_busy(&mut b, t0).next, Poll::WaitUntil(at) if at == t0 + 5 * MS));
    clock.advance(5 * MS);
    let rest = batch(poll_busy(&mut b, clock.now()).next).expect("the photos are due");
    assert_eq!(rest.rows(), 48, "every photo call runs");
    let mut per_owner = [0_u32; 8];
    for i in &rest.items {
        per_owner[usize::try_from(i.item / 10).unwrap()] += 1;
    }
    assert_eq!(per_owner, [6; 8]);
}

#[test]
fn photos_and_videos_interleave_when_both_are_due() {
    let t0 = t0();
    let mut b = core(cfg(&[], 1, Duration::ZERO));
    for k in 0..8_u32 {
        b.submit(call(1, 0, 1, None, k), t0).unwrap();
        b.submit(call(2, 0, 1, Some(Duration::ZERO), 100 + k), t0)
            .unwrap();
    }
    let order = dispatch_order(&mut b, t0, 16);
    for pair in order.chunks(2) {
        assert!(
            pair.iter().any(|id| *id < 100) && pair.iter().any(|id| *id >= 100),
            "each round serves one photo and one video call: {order:?}"
        );
    }
}
