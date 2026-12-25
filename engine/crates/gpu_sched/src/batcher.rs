// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/batcher.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the config is plain fields with typed validation (no config crate, no pending rows);
// the live gate, the shrinking class cap, the continuous-executor room and the cost are gone;
// a submission may carry a deadline and an expired one is dropped before dispatch (the
// `timeout_action = REJECT`); the poll returns the expired items with the next step; a batch that
// leaves is filled up to `max_batch` instead of cut to a preferred size.

//! `BatcherCore<T, K>`: the per-model dynamic batcher (plan 6.2), a pure state machine over the
//! time its caller passes in.
//!
//! **Order is not decided here.** Items wait in a [`ClassQueue`], which orders them (strict class
//! priority, round-robin over [`FairnessKey`], FIFO inside a key); this type decides *when* a batch
//! leaves and *how big* it is, with the semantics of the documented dynamic batcher
//! (<https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md> and `model_config.proto`, `ModelDynamicBatching` and
//! `ModelQueuePolicy`), but for the size of a batch that leaves:
//!
//! - **Rows, not jobs.** An item carries the rows it adds to a batch (the batch dimension of its
//!   call, as that page counts it). `preferred_batch_sizes`
//!   and `max_batch` are in rows. An item with more rows than `max_batch` can never run and is
//!   refused at submit ([`TooManyRows`]). An item is never split.
//! - `preferred_batch_sizes` decide *when*: a group that has a preferred size queued, or
//!   `max_batch`, is sent at once.
//! - They do not decide *how big*. A batch that leaves is filled up to `max_batch`, in queue order,
//!   with the items of its key that still fit. The documented batcher sends exactly a preferred
//!   size, which suits engines that are fast at those sizes only. This one is for models that run
//!   every size up to their maximum: there, cutting seven waiting rows to four and two only makes
//!   more batches, and a batch cut to eight rows never holds two calls of five.
//! - **An idle model waits for nothing.** A poll that says the model is idle (no batch of it is in
//!   flight) sends what is queued at once, whatever its size or delay. So the preferred sizes and
//!   the delays hold calls back only while a batch is in flight, when gathering costs the card
//!   nothing. This is opportunistic batching
//!   (<https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html>) with
//!   its wait set to nothing on an idle model.
//! - Otherwise the batcher waits while no item has waited longer than its delay; when the oldest
//!   due time of a group is reached, the batch is sent as it is. An item's delay is its own
//!   ([`Submission::delay`]) or, when it has none, `max_queue_delay`; a zero delay makes its whole
//!   group due at once, so the items queued with it leave in its batch. The timer belongs to the
//!   item that is due first and is never extended by a later arrival or a later batch.
//! - A full class refuses the submission with a retry hint (`max_queue_size`, rejected at once).
//! - An item whose deadline has passed is dropped before dispatch and handed back
//!   (`timeout_action = REJECT`; `DELAY` is not built).
//!
//! Items carry a compatibility key `K` (the input shape): items with different keys never share a
//! batch. The next batch is the queue's next item among the groups that are ready, filled with the
//! queue's next items of the same key ([`ClassQueue::try_pop_where`]), so FIFO inside a fairness
//! key holds.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::hash::Hash;
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use crate::admission::MAX_RETRY;
use crate::class::{Class, FairnessKey};
use crate::queue::{ClassQueue, DEFAULT_TURN_AFTER, Queued};

/// A batcher's settings (`model_config.proto`'s `max_batch_size`, `preferred_batch_size`,
/// `max_queue_delay_microseconds` and `max_queue_size`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatcherConfig {
    /// Row counts that let a batch leave before its due time, strictly ascending. The batch then
    /// takes what is queued up to `max_batch`, so the first entry is the one the batcher acts on; a
    /// runtime also warms and tunes its model for every entry.
    pub preferred_batch_sizes: Vec<u32>,
    /// Largest batch.
    pub max_batch: u32,
    /// How long the oldest item may wait for a preferred batch while the model is busy.
    pub max_queue_delay: Duration,
    /// Items each class may hold.
    pub max_queue_size: usize,
}

/// A configuration that cannot drive a batcher.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BatcherConfigError {
    /// `max_batch` is zero.
    #[error("max_batch must be at least 1")]
    ZeroMaxBatch,
    /// `max_queue_size` is zero: a queue must be bounded and able to hold an item.
    #[error("max_queue_size must be at least 1")]
    ZeroQueueSize,
    /// The preferred sizes are not strictly ascending or leave 1..=`max_batch`.
    #[error("preferred_batch_sizes {sizes:?} must be strictly ascending, each between 1 and {max}")]
    BadPreferredSizes {
        /// The sizes given.
        sizes: Vec<u32>,
        /// `max_batch`.
        max: u32,
    },
}

impl BatcherConfig {
    /// Checks the rules every batcher needs.
    ///
    /// # Errors
    ///
    /// The first rule the settings break.
    pub fn validate(&self) -> Result<(), BatcherConfigError> {
        let max = self.max_batch;
        if max == 0 {
            return Err(BatcherConfigError::ZeroMaxBatch);
        }
        if self.max_queue_size == 0 {
            return Err(BatcherConfigError::ZeroQueueSize);
        }
        let p = &self.preferred_batch_sizes;
        if p.windows(2).any(|w| w[0] >= w[1]) || p.iter().any(|&s| s == 0 || s > max) {
            return Err(BatcherConfigError::BadPreferredSizes {
                sizes: p.clone(),
                max,
            });
        }
        Ok(())
    }
}

/// One item for a batcher, with what the queue orders it by.
#[derive(Debug)]
pub struct Submission<T, K> {
    /// Class of its call.
    pub class: Class,
    /// Round-robin key of its call's owner.
    pub fairness: FairnessKey,
    /// Compatibility key: items with different keys never share a batch.
    pub key: K,
    /// Rows the item adds to a batch: the batch dimension of its call.
    pub rows: NonZeroU32,
    /// How long this item may wait for a preferred batch, counted from its submission; `None`
    /// takes the batcher's `max_queue_delay`. A caller that has nothing to gain from waiting
    /// (a video's frame) passes zero.
    pub delay: Option<Duration>,
    /// When the caller stops waiting; an item still queued then is dropped, not dispatched.
    pub deadline: Option<Instant>,
    /// The payload.
    pub item: T,
}

/// A submission refused because its class is full. Carries the item back.
pub struct Busy<T> {
    /// When a retry may succeed.
    pub retry_after: Duration,
    /// The item that was not queued.
    pub item: T,
}

impl<T> fmt::Debug for Busy<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Busy")
            .field("retry_after", &self.retry_after)
            .finish_non_exhaustive()
    }
}

/// A submission refused because the item alone has more rows than `max_batch`. Carries the item
/// back.
pub struct TooManyRows<T> {
    /// Rows of the item.
    pub rows: u32,
    /// The batcher's `max_batch`.
    pub max_batch: u32,
    /// The item that was not queued.
    pub item: T,
}

impl<T> fmt::Debug for TooManyRows<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TooManyRows")
            .field("rows", &self.rows)
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

/// Why a submission was not queued. Both carry the item back.
#[derive(Debug)]
pub enum Refused<T> {
    /// The item's class is full.
    Busy(Busy<T>),
    /// The item has more rows than a batch can hold.
    TooManyRows(TooManyRows<T>),
}

/// One item of a batch, with the facts the metrics need.
#[derive(Debug)]
pub struct BatchItem<T> {
    /// The payload.
    pub item: T,
    /// Rows it adds to the batch.
    pub rows: u32,
    /// Its class (`_queue_seconds{class}`).
    pub class: Class,
    /// How long it waited in the batcher.
    pub queued: Duration,
}

/// Items that run together; they all have the same compatibility key.
#[derive(Debug)]
pub struct Batch<T, K> {
    /// Their compatibility key.
    pub key: K,
    /// The items, in queue order.
    pub items: Vec<BatchItem<T>>,
}

impl<T, K> Batch<T, K> {
    /// Rows of the whole batch: what the model runs and what a cap bounds.
    #[must_use]
    pub fn rows(&self) -> u32 {
        self.items
            .iter()
            .fold(0_u32, |sum, i| sum.saturating_add(i.rows))
    }
}

/// What the batcher wants next.
#[derive(Debug)]
pub enum Poll<T, K> {
    /// Run this batch now.
    Ready(Batch<T, K>),
    /// Nothing is due before this time (unless an item arrives).
    WaitUntil(Instant),
    /// Nothing is queued.
    Empty,
}

/// The answer of a poll: the items dropped for an expired deadline, which the caller answers
/// with a timeout, and the next step.
#[derive(Debug)]
pub struct Polled<T, K> {
    /// Items whose deadline passed while queued; never dispatched.
    pub expired: Vec<T>,
    /// What to do next.
    pub next: Poll<T, K>,
}

#[derive(Debug)]
struct Entry<T, K> {
    key: K,
    seq: u64,
    rows: u32,
    deadline: Option<Instant>,
    item: T,
}

/// What a compatibility key has queued.
#[derive(Debug, Default)]
struct Group {
    /// Rows and due time of each queued item, by sequence number.
    arrivals: BTreeMap<u64, (u32, Instant)>,
    /// The due times, earliest first.
    dues: BTreeSet<(Instant, u64)>,
    /// Rows queued.
    rows: u32,
}

impl Group {
    fn insert(&mut self, seq: u64, rows: u32, due: Instant) {
        self.arrivals.insert(seq, (rows, due));
        self.dues.insert((due, seq));
        self.rows = self.rows.saturating_add(rows);
    }

    fn remove(&mut self, seq: u64) {
        if let Some((rows, due)) = self.arrivals.remove(&seq) {
            self.dues.remove(&(due, seq));
            self.rows = self.rows.saturating_sub(rows);
        }
    }
}

/// The per-model dynamic batcher (module docs).
pub struct BatcherCore<T, K> {
    cfg: BatcherConfig,
    queue: ClassQueue<Entry<T, K>>,
    /// Per compatibility key, what it has queued.
    groups: HashMap<K, Group>,
    /// Deadlines of the queued items that have one, earliest first.
    deadlines: BTreeSet<(Instant, u64)>,
    next_seq: u64,
    last_exec: Duration,
}

impl<T, K> fmt::Debug for BatcherCore<T, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatcherCore")
            .field("cfg", &self.cfg)
            .field("queued", &self.queue.len())
            .finish_non_exhaustive()
    }
}

impl<T, K: Clone + Eq + Hash> BatcherCore<T, K> {
    /// An empty batcher.
    ///
    /// # Errors
    ///
    /// A [`BatcherConfigError`] when `cfg` breaks a rule of [`BatcherConfig::validate`].
    pub fn new(cfg: BatcherConfig) -> Result<Self, BatcherConfigError> {
        Self::with_turn_after(cfg, Some(DEFAULT_TURN_AFTER))
    }

    /// As [`Self::new`], with a lower class served after `turn_after` consecutive higher-class
    /// dispatches (`None`: strict priority); see [`ClassQueue::with_turn_after`].
    ///
    /// # Errors
    ///
    /// A [`BatcherConfigError`] when `cfg` breaks a rule of [`BatcherConfig::validate`].
    pub fn with_turn_after(
        cfg: BatcherConfig,
        turn_after: Option<NonZeroU32>,
    ) -> Result<Self, BatcherConfigError> {
        cfg.validate()?;
        Ok(Self {
            queue: ClassQueue::with_turn_after(cfg.max_queue_size, turn_after),
            cfg,
            groups: HashMap::new(),
            deadlines: BTreeSet::new(),
            next_seq: 0,
            last_exec: Duration::ZERO,
        })
    }

    /// Items waiting.
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// True when nothing waits.
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// How long the last batch took; it sizes the retry hint of a refused submission.
    pub fn record_exec(&mut self, took: Duration) {
        self.last_exec = took;
    }

    /// Queue a submission at `now`, or refuse it.
    ///
    /// # Errors
    ///
    /// [`Refused::TooManyRows`] when the item alone cannot fit a batch, [`Refused::Busy`] with
    /// the item and a retry hint when its class is full.
    pub fn submit(&mut self, s: Submission<T, K>, now: Instant) -> Result<(), Refused<T>> {
        let rows = s.rows.get();
        if rows > self.cfg.max_batch {
            return Err(Refused::TooManyRows(TooManyRows {
                rows,
                max_batch: self.cfg.max_batch,
                item: s.item,
            }));
        }
        let seq = self.next_seq;
        let due = now + s.delay.unwrap_or(self.cfg.max_queue_delay);
        let entry = Entry {
            key: s.key.clone(),
            seq,
            rows,
            deadline: s.deadline,
            item: s.item,
        };
        match self.queue.try_push(s.class, s.fairness, now, entry) {
            Ok(()) => {
                self.next_seq += 1;
                self.groups.entry(s.key).or_default().insert(seq, rows, due);
                if let Some(d) = s.deadline {
                    self.deadlines.insert((d, seq));
                }
                Ok(())
            }
            Err(full) => Err(Refused::Busy(Busy {
                retry_after: self.retry_hint(),
                item: full.item.item,
            })),
        }
    }

    /// The expired items, and the next batch if one may leave at `now`, else when one will be due.
    /// `idle` says that no batch of the model is in flight: then whatever is queued may leave, and
    /// the next step is never [`Poll::WaitUntil`].
    pub fn poll(&mut self, now: Instant, idle: bool) -> Polled<T, K> {
        let expired = self.take_expired(now);
        let (ready, next_wake) = self.ready_groups(now, idle);
        let next = if let Some(batch) = (!ready.is_empty())
            .then(|| self.take(&ready, now))
            .flatten()
        {
            Poll::Ready(batch)
        } else {
            self.wait_or_empty(now, next_wake)
        };
        Polled { expired, next }
    }

    /// The expired items and a batch of whatever is queued, ignoring the delay: used to drain at
    /// shutdown. The next step is `Ready` or `Empty`.
    pub fn flush(&mut self, now: Instant) -> Polled<T, K> {
        // a drain waits for nothing, which is what a poll of an idle model does
        self.poll(now, true)
    }

    /// Remove every queued item whose payload matches `pred` (a cancelled call), in any class.
    /// An item already in a batch is not here; the caller discards its outputs.
    pub fn cancel_where(&mut self, pred: impl Fn(&T) -> bool) -> Vec<T> {
        let mut out = Vec::new();
        while let Some(q) = self.queue.remove_where(|q| pred(&q.item.item)) {
            self.forget(&q);
            out.push(q.item.item);
        }
        out
    }

    /// Drops every queued item whose deadline is at or before `now`.
    fn take_expired(&mut self, now: Instant) -> Vec<T> {
        let mut out = Vec::new();
        while self.deadlines.first().is_some_and(|&(d, _)| d <= now) {
            let Some(q) = self
                .queue
                .remove_where(|q| q.item.deadline.is_some_and(|d| d <= now))
            else {
                break;
            };
            self.forget(&q);
            out.push(q.item.item);
        }
        out
    }

    /// The groups that can send now, every one of them when the model is `idle`; and the earliest
    /// time a group that cannot send yet, or an item that will expire, needs the caller back.
    fn ready_groups(&self, now: Instant, idle: bool) -> (HashSet<K>, Option<Instant>) {
        let mut ready: HashSet<K> = HashSet::new();
        let mut next_wake = self.deadlines.first().map(|&(d, _)| d);
        for (key, group) in &self.groups {
            let Some(&(due, _)) = group.dues.first() else {
                continue;
            };
            if idle || due <= now || self.leaves_early(group.rows) {
                ready.insert(key.clone());
            } else {
                next_wake = Some(next_wake.map_or(due, |d| d.min(due)));
            }
        }
        (ready, next_wake)
    }

    fn wait_or_empty(&self, now: Instant, next_wake: Option<Instant>) -> Poll<T, K> {
        match next_wake {
            Some(at) => Poll::WaitUntil(at),
            None if self.is_empty() => Poll::Empty,
            // A ready group whose items all sit behind another group's in a fairness FIFO waits
            // for that group (FIFO inside a key is kept); look again after one delay.
            None => Poll::WaitUntil(now + self.cfg.max_queue_delay.max(Duration::from_millis(1))),
        }
    }

    /// Whether a group with `rows` queued leaves before its due time: it has reached the least
    /// preferred size, or the cap when there is none (no preferred size is above the cap).
    fn leaves_early(&self, rows: u32) -> bool {
        let least = self.cfg.preferred_batch_sizes.first();
        rows >= least.copied().unwrap_or(self.cfg.max_batch)
    }

    /// The queue's next item among the ready groups, then the queue's next items of the same key
    /// that still fit under `max_batch`.
    fn take(&mut self, ready: &HashSet<K>, now: Instant) -> Option<Batch<T, K>> {
        let head = self.queue.try_pop_where(|q| ready.contains(&q.item.key))?;
        let key = head.item.key.clone();
        // a submission with more rows than the cap was refused, so the head always fits
        let mut room = self.cfg.max_batch.saturating_sub(head.item.rows);
        let mut items = vec![head];
        while room > 0 {
            match self
                .queue
                .try_pop_where(|q| q.item.key == key && q.item.rows <= room)
            {
                Some(q) => {
                    room -= q.item.rows;
                    items.push(q);
                }
                None => break,
            }
        }
        let items = items
            .into_iter()
            .map(|q| {
                self.forget(&q);
                BatchItem {
                    class: q.class,
                    rows: q.item.rows,
                    queued: now.saturating_duration_since(q.enqueued_at),
                    item: q.item.item,
                }
            })
            .collect();
        Some(Batch { key, items })
    }

    /// Drops the bookkeeping of an item that left the queue.
    fn forget(&mut self, q: &Queued<Entry<T, K>>) {
        let Entry {
            key, seq, deadline, ..
        } = &q.item;
        if let Some(d) = deadline {
            self.deadlines.remove(&(*d, *seq));
        }
        if let Some(group) = self.groups.get_mut(key) {
            group.remove(*seq);
            if group.arrivals.is_empty() {
                self.groups.remove(key);
            }
        }
    }

    /// Batches ahead of a new item, times what one batch takes (the last measured, at least the
    /// queue delay).
    fn retry_hint(&self) -> Duration {
        let per_batch = self
            .last_exec
            .max(self.cfg.max_queue_delay)
            .max(Duration::from_millis(1));
        let batches = self
            .queue
            .len()
            .div_ceil(usize::try_from(self.cfg.max_batch).unwrap_or(1).max(1));
        per_batch
            .saturating_mul(u32::try_from(batches).unwrap_or(u32::MAX).max(1))
            .min(MAX_RETRY)
    }
}
