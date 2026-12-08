// Adapted from transcribe-app `engine/crates/ot-engine-core/src/queue.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: three classes with strict priority (the backfill minimum share, the cost and the served
// window are gone: plan 6.2 says strict at dispatch); the async `pop` and its `Notify` are gone (the
// batcher polls); the push takes the time from the caller, so a fake clock drives every test.

//! `ClassQueue<T>`: the one bounded queue with the scheduler's ordering.
//!
//! Every model batcher holds one, so the ordering rule exists once. Pop order (plan 6.2, Triton's
//! `priority_levels`: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md>):
//!
//! 1. Strict class priority: `Interactive > Ingest > Background`.
//! 2. Inside a class, round-robin over [`FairnessKey`]s; FIFO inside a key.
//!
//! Each class holds at most `max_queue_size` items: a push beyond that returns the item in
//! [`QueueFull`] (Triton's `ModelQueuePolicy.max_queue_size`, which rejects immediately). The state
//! sits behind one `std::sync::Mutex`; a panic in a caller's predicate leaves the queue usable
//! (`crate::sync::lock`).

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::Mutex;
use std::time::Instant;

use crate::class::{Class, FairnessKey};
use crate::sync::lock;

/// An item with the facts its ordering was decided on.
#[derive(Debug)]
pub struct Queued<T> {
    /// Its class.
    pub class: Class,
    /// Its round-robin key inside the class.
    pub key: FairnessKey,
    /// When it was pushed.
    pub enqueued_at: Instant,
    /// The payload.
    pub item: T,
}

/// A push into a full class. Carries the item back to the caller.
pub struct QueueFull<T> {
    /// The class that was full.
    pub class: Class,
    /// The item that was not queued.
    pub item: T,
}

impl<T> fmt::Debug for QueueFull<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueueFull")
            .field("class", &self.class)
            .finish_non_exhaustive()
    }
}

impl<T> fmt::Display for QueueFull<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the {} queue is full", self.class)
    }
}

impl<T> std::error::Error for QueueFull<T> {}

/// One class: keys in round-robin order, a FIFO per key.
struct Lane<T> {
    rotation: VecDeque<FairnessKey>,
    per_key: HashMap<FairnessKey, VecDeque<Queued<T>>>,
    len: usize,
}

impl<T> Lane<T> {
    fn new() -> Self {
        Self {
            rotation: VecDeque::new(),
            per_key: HashMap::new(),
            len: 0,
        }
    }

    fn push(&mut self, q: Queued<T>) {
        let fifo = self.per_key.entry(q.key).or_default();
        if fifo.is_empty() {
            self.rotation.push_back(q.key);
        }
        fifo.push_back(q);
        self.len += 1;
    }

    /// Takes the head of the first key (in rotation order) whose head satisfies `pred`; that
    /// key moves to the back of the rotation, the others keep their order.
    fn take_head_where(&mut self, pred: &impl Fn(&Queued<T>) -> bool) -> Option<Queued<T>> {
        let pos = self.rotation.iter().position(|k| {
            self.per_key
                .get(k)
                .and_then(VecDeque::front)
                .is_some_and(pred)
        })?;
        let key = self.rotation.remove(pos)?;
        let fifo = self.per_key.get_mut(&key)?;
        let q = fifo.pop_front()?;
        if fifo.is_empty() {
            self.per_key.remove(&key);
        } else {
            self.rotation.push_back(key);
        }
        self.len -= 1;
        Some(q)
    }

    /// Removes the first item anywhere in the lane that satisfies `pred` (no rotation).
    fn remove_where(&mut self, pred: &impl Fn(&Queued<T>) -> bool) -> Option<Queued<T>> {
        let key = *self
            .rotation
            .iter()
            .find(|k| self.per_key.get(k).is_some_and(|f| f.iter().any(pred)))?;
        let fifo = self.per_key.get_mut(&key)?;
        let idx = fifo.iter().position(pred)?;
        let q = fifo.remove(idx)?;
        if fifo.is_empty() {
            self.per_key.remove(&key);
            self.rotation.retain(|k| *k != key);
        }
        self.len -= 1;
        Some(q)
    }
}

/// A bounded queue with the scheduler's ordering (module docs).
pub struct ClassQueue<T> {
    max_queue_size: usize,
    lanes: Mutex<[Lane<T>; 3]>,
}

impl<T> fmt::Debug for ClassQueue<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClassQueue")
            .field("max_queue_size", &self.max_queue_size)
            .finish_non_exhaustive()
    }
}

impl<T> ClassQueue<T> {
    /// An empty queue whose every class holds at most `max_queue_size` items.
    #[must_use]
    pub fn new(max_queue_size: usize) -> Self {
        Self {
            max_queue_size,
            lanes: Mutex::new([Lane::new(), Lane::new(), Lane::new()]),
        }
    }

    /// Queues `item` at time `now`, or returns it in [`QueueFull`] when its class is at capacity.
    ///
    /// # Errors
    ///
    /// [`QueueFull`] when `class` already holds `max_queue_size` items.
    pub fn try_push(
        &self,
        class: Class,
        key: FairnessKey,
        now: Instant,
        item: T,
    ) -> Result<(), QueueFull<T>> {
        let mut lanes = lock(&self.lanes);
        let lane = &mut lanes[class.index()];
        if lane.len >= self.max_queue_size {
            return Err(QueueFull { class, item });
        }
        lane.push(Queued {
            class,
            key,
            enqueued_at: now,
            item,
        });
        Ok(())
    }

    /// Takes the next item, in pop order, whose value satisfies `pred`, without waiting.
    ///
    /// Only the head of each key is considered, so FIFO inside a key always holds; a batcher
    /// uses this to take the next item that fits its batch without reordering the rest.
    pub fn try_pop_where(&self, pred: impl Fn(&Queued<T>) -> bool) -> Option<Queued<T>> {
        let mut lanes = lock(&self.lanes);
        Class::ALL
            .into_iter()
            .find_map(|c| lanes[c.index()].take_head_where(&pred))
    }

    /// Removes the first queued item (any class, any position) that satisfies `pred`. Used for
    /// cancellation and for dropping an expired deadline: the item leaves at once.
    pub fn remove_where(&self, pred: impl Fn(&Queued<T>) -> bool) -> Option<Queued<T>> {
        let mut lanes = lock(&self.lanes);
        Class::ALL
            .into_iter()
            .find_map(|c| lanes[c.index()].remove_where(&pred))
    }

    /// Items waiting in `class`.
    #[must_use]
    pub fn depth(&self, class: Class) -> usize {
        lock(&self.lanes)[class.index()].len
    }

    /// Items waiting in every class.
    #[must_use]
    pub fn len(&self) -> usize {
        lock(&self.lanes).iter().map(|l| l.len).sum()
    }

    /// True when nothing waits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
