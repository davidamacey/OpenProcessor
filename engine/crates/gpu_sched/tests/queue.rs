//! `ClassQueue`: capacity, strict class priority, fairness, FIFO, and a panic in a caller's
//! predicate.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers and property bodies panic on a broken fixture"
)]

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use gpu_sched::{Class, ClassQueue, FairnessKey};
use proptest::prelude::*;

fn key(n: u8) -> FairnessKey {
    FairnessKey([n; 16])
}

fn push(queue: &ClassQueue<u32>, class: Class, who: u8, item: u32) {
    queue
        .try_push(class, key(who), Instant::now(), item)
        .unwrap();
}

fn drain(queue: &ClassQueue<u32>) -> Vec<u32> {
    std::iter::from_fn(|| queue.try_pop_where(|_| true).map(|q| q.item)).collect()
}

#[test]
fn queue_rejects_at_capacity_per_class() {
    let queue = ClassQueue::new(3);
    for i in 0..3 {
        push(&queue, Class::Ingest, 0, i);
    }
    let full = queue
        .try_push(Class::Ingest, key(0), Instant::now(), 99)
        .unwrap_err();
    assert_eq!(full.class, Class::Ingest);
    assert_eq!(full.item, 99, "the refused item comes back to the caller");
    assert_eq!(queue.depth(Class::Ingest), 3);
    // The bound is per class: another class still has room.
    push(&queue, Class::Interactive, 0, 7);
}

#[test]
fn class_priority_is_strict() {
    let queue = ClassQueue::new(16);
    push(&queue, Class::Background, 0, 4);
    push(&queue, Class::Ingest, 0, 3);
    push(&queue, Class::Interactive, 0, 2);
    push(&queue, Class::Ingest, 1, 33);
    assert_eq!(drain(&queue), vec![2, 3, 33, 4]);
}

#[test]
fn background_waits_behind_a_never_ending_ingest_stream() {
    // Strict priority has no minimum share for background (plan 6.2).
    let queue = ClassQueue::new(64);
    push(&queue, Class::Background, 0, 1000);
    for i in 0..50 {
        push(&queue, Class::Ingest, 0, i);
        assert_eq!(queue.try_pop_where(|_| true).unwrap().item, i);
    }
    assert_eq!(queue.depth(Class::Background), 1);
}

#[test]
fn fairness_round_robins_keys() {
    let queue = ClassQueue::new(64);
    for i in 0..10 {
        push(&queue, Class::Ingest, 1, 100 + i);
    }
    push(&queue, Class::Ingest, 2, 200);
    let order = drain(&queue);
    assert_eq!(
        &order[..3],
        &[100, 200, 101],
        "the short key is served second"
    );
    assert_eq!(order.len(), 11);
}

#[test]
fn three_keys_alternate_until_each_is_empty() {
    let queue = ClassQueue::new(64);
    for (k, n) in [(1u8, 3u32), (2, 1), (3, 2)] {
        for i in 0..n {
            push(&queue, Class::Interactive, k, u32::from(k) * 10 + i);
        }
    }
    assert_eq!(drain(&queue), vec![10, 20, 30, 11, 31, 12]);
}

#[test]
fn fifo_inside_a_key_and_a_class() {
    let queue = ClassQueue::new(64);
    for i in 0..20 {
        push(&queue, Class::Ingest, 5, i);
    }
    assert_eq!(drain(&queue), (0..20).collect::<Vec<_>>());
}

#[test]
fn try_pop_where_takes_the_first_fitting_head_and_keeps_the_rest_in_order() {
    let queue = ClassQueue::new(64);
    push(&queue, Class::Ingest, 1, 1);
    push(&queue, Class::Ingest, 1, 2);
    push(&queue, Class::Ingest, 2, 3);
    // 2 is not a head (FIFO inside key 1), so the even predicate takes nothing.
    assert!(queue.try_pop_where(|q| q.item % 2 == 0).is_none());
    assert_eq!(
        queue.try_pop_where(|q| q.item == 3).map(|q| q.item),
        Some(3)
    );
    assert_eq!(drain(&queue), vec![1, 2]);
}

#[test]
fn remove_where_takes_an_item_from_the_middle() {
    let queue = ClassQueue::new(64);
    for i in 0..5 {
        push(&queue, Class::Ingest, 1, i);
    }
    assert_eq!(queue.remove_where(|q| q.item == 2).map(|q| q.item), Some(2));
    assert_eq!(queue.depth(Class::Ingest), 4);
    assert_eq!(drain(&queue), vec![0, 1, 3, 4]);
}

#[test]
fn enqueued_at_is_the_time_the_caller_gave() {
    let queue = ClassQueue::new(4);
    let at = Instant::now();
    queue.try_push(Class::Ingest, key(0), at, 1).unwrap();
    assert_eq!(queue.try_pop_where(|_| true).unwrap().enqueued_at, at);
}

#[test]
fn a_panicking_predicate_leaves_the_queue_usable_and_whole() {
    let queue = ClassQueue::new(8);
    for i in 0..4 {
        push(&queue, Class::Ingest, 1, i);
    }
    let popped = catch_unwind(AssertUnwindSafe(|| {
        queue.try_pop_where(|_| panic!("a bad predicate"))
    }));
    assert!(popped.is_err());
    let removed = catch_unwind(AssertUnwindSafe(|| {
        queue.remove_where(|_| panic!("a bad predicate"))
    }));
    assert!(removed.is_err());
    // The lock was poisoned by the panics; the queue still answers, with every item in place.
    assert_eq!(queue.len(), 4);
    assert_eq!(drain(&queue), vec![0, 1, 2, 3]);
    push(&queue, Class::Ingest, 1, 9);
    assert_eq!(queue.depth(Class::Ingest), 1);
}

proptest! {
    /// With everything pushed up front, the pop order never goes back to a lower class, each
    /// key's items come out in push order, and nothing is lost or repeated.
    #[test]
    fn pop_order_is_class_then_fifo_per_key(
        items in proptest::collection::vec((0usize..3, 0u8..4), 1..300),
    ) {
        let queue = ClassQueue::new(4096);
        let mut meta = Vec::new();
        for (i, (c, k)) in items.iter().enumerate() {
            let id = u32::try_from(i).unwrap();
            push(&queue, Class::ALL[*c], *k, id);
            meta.push((*c, *k));
        }
        let order = drain(&queue);
        prop_assert_eq!(order.len(), items.len());
        let mut sorted = order.clone();
        sorted.sort_unstable();
        prop_assert_eq!(sorted, (0..u32::try_from(items.len()).unwrap()).collect::<Vec<_>>());
        let classes: Vec<usize> = order.iter().map(|id| meta[*id as usize].0).collect();
        prop_assert!(classes.windows(2).all(|w| w[0] <= w[1]), "class went back: {classes:?}");
        let mut last: HashMap<(usize, u8), u32> = HashMap::new();
        for id in &order {
            let m = meta[*id as usize];
            if let Some(prev) = last.insert(m, *id) {
                prop_assert!(prev < *id, "key {m:?} out of order");
            }
        }
    }

    /// No key starves: an item is popped within a bound that depends only on what was ahead of
    /// it, every item of a higher class, and per other key of its class at most as many items as
    /// its own depth inside its key.
    #[test]
    fn no_key_starves(items in proptest::collection::vec((0usize..3, 0u8..4), 1..300)) {
        let queue = ClassQueue::new(4096);
        let mut meta = Vec::new();
        let mut per_key: HashMap<(usize, u8), u32> = HashMap::new();
        for (i, (c, k)) in items.iter().enumerate() {
            let depth = per_key.entry((*c, *k)).or_insert(0);
            *depth += 1;
            meta.push((*c, *k, *depth));
            push(&queue, Class::ALL[*c], *k, u32::try_from(i).unwrap());
        }
        for (pos, id) in drain(&queue).iter().enumerate() {
            let (class, k, depth) = meta[*id as usize];
            let higher = meta.iter().filter(|m| m.0 < class).count();
            let others: usize = per_key
                .iter()
                .filter(|((c, kk), _)| *c == class && *kk != k)
                .map(|(_, n)| (*n).min(depth) as usize)
                .sum();
            let bound = higher + others + depth as usize;
            prop_assert!(pos < bound, "item {id} popped at {pos}, bound {bound}");
        }
    }
}
