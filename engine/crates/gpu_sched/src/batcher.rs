// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/batcher.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the config is plain fields with typed validation (no config crate, no pending rows);
// the live gate, the shrinking class cap, the continuous-executor room and the cost are gone;
// a submission may carry a deadline and an expired one is dropped before dispatch (Triton's
// `timeout_action = REJECT`); the poll returns the expired items with the next step.

//! `BatcherCore<T, K>`: the per-model dynamic batcher (plan 6.2), a pure state machine over the
//! time its caller passes in.
//!
//! **Order is not decided here.** Items wait in a [`ClassQueue`], which orders them (strict class
//! priority, round-robin over [`FairnessKey`], FIFO inside a key); this type decides *when* a batch
//! leaves and *how big* it is, with the semantics of Triton's dynamic batcher
//! (`docs/user_guide/batcher.md` and `model_config.proto`, `ModelDynamicBatching` and
//! `ModelQueuePolicy`):
//!
//! - A batch of the largest `preferred_batch_sizes` entry that can be formed is sent at once; so
//!   is a batch of `max_batch`.
//! - Otherwise the batcher waits while no item has waited longer than `max_queue_delay`; when the
//!   oldest item of a group reaches it, the batch is sent as it is. The timer belongs to the
//!   oldest queued item and is never extended by a later arrival or a later batch.
//! - A full class refuses the submission with a retry hint (`max_queue_size`, rejected at once).
//! - An item whose deadline has passed is dropped before dispatch and handed back
//!   (`timeout_action = REJECT`; `DELAY` is not built).
//!
//! Items carry a compatibility key `K` (the input shape): items with different keys never share a
//! batch. The next batch is the queue's next item among the groups that are ready, filled with the
//! queue's next items of the same key ([`ClassQueue::try_pop_where`]), so FIFO inside a fairness
//! key holds.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::hash::Hash;
use std::time::{Duration, Instant};

use crate::class::{Class, FairnessKey};
use crate::queue::{ClassQueue, Queued};

/// Retry hints are never longer than this.
const MAX_RETRY: Duration = Duration::from_secs(60);

/// A batcher's settings (Triton's `max_batch_size`, `preferred_batch_size`,
/// `max_queue_delay_microseconds` and `max_queue_size`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatcherConfig {
    /// Sizes sent as soon as they can be formed, strictly ascending.
    pub preferred_batch_sizes: Vec<u32>,
    /// Largest batch.
    pub max_batch: u32,
    /// How long the oldest item may wait for a preferred batch.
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

/// One item of a batch, with the facts the metrics need.
#[derive(Debug)]
pub struct BatchItem<T> {
    /// The payload.
    pub item: T,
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
    deadline: Option<Instant>,
    item: T,
}

/// The per-model dynamic batcher (module docs).
pub struct BatcherCore<T, K> {
    cfg: BatcherConfig,
    queue: ClassQueue<Entry<T, K>>,
    /// Per compatibility key, the arrival times of its queued items by sequence number.
    groups: HashMap<K, BTreeMap<u64, Instant>>,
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
        cfg.validate()?;
        Ok(Self {
            queue: ClassQueue::new(cfg.max_queue_size),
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

    /// Queue a submission at `now`, or refuse it when its class is full.
    ///
    /// # Errors
    ///
    /// [`Busy`] with the item and a retry hint.
    pub fn submit(&mut self, s: Submission<T, K>, now: Instant) -> Result<(), Busy<T>> {
        let seq = self.next_seq;
        let entry = Entry {
            key: s.key.clone(),
            seq,
            deadline: s.deadline,
            item: s.item,
        };
        match self.queue.try_push(s.class, s.fairness, now, entry) {
            Ok(()) => {
                self.next_seq += 1;
                self.groups.entry(s.key).or_default().insert(seq, now);
                if let Some(d) = s.deadline {
                    self.deadlines.insert((d, seq));
                }
                Ok(())
            }
            Err(full) => Err(Busy {
                retry_after: self.retry_hint(),
                item: full.item.item,
            }),
        }
    }

    /// The expired items, and the next batch if one is due at `now`, else when one will be.
    pub fn poll(&mut self, now: Instant) -> Polled<T, K> {
        let expired = self.take_expired(now);
        let (ready, next_wake) = self.ready_groups(now);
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
        let expired = self.take_expired(now);
        let cap = self.cfg.max_batch;
        let ready: HashMap<K, u32> = self
            .groups
            .iter()
            .map(|(k, a)| {
                (
                    k.clone(),
                    u32::try_from(a.len()).unwrap_or(u32::MAX).min(cap),
                )
            })
            .collect();
        let next = self.take(&ready, now).map_or(Poll::Empty, Poll::Ready);
        Polled { expired, next }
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

    /// For every group that can send now, the size to send; and the earliest time a group that
    /// cannot send yet, or an item that will expire, needs the caller back.
    fn ready_groups(&self, now: Instant) -> (HashMap<K, u32>, Option<Instant>) {
        let cap = self.cfg.max_batch;
        let mut ready: HashMap<K, u32> = HashMap::new();
        let mut next_wake = self.deadlines.first().map(|&(d, _)| d);
        for (key, arrivals) in &self.groups {
            let Some(oldest) = arrivals.values().next() else {
                continue;
            };
            let n = u32::try_from(arrivals.len()).unwrap_or(u32::MAX);
            let due = *oldest + self.cfg.max_queue_delay;
            if let Some(size) = self.preferred_or_cap(n, cap) {
                ready.insert(key.clone(), size);
            } else if due <= now {
                ready.insert(key.clone(), n.min(cap));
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

    /// The largest preferred size that `n` items fill under `cap`, or the cap when `n` reaches
    /// it; `None` while neither can be formed.
    fn preferred_or_cap(&self, n: u32, cap: u32) -> Option<u32> {
        let fit = n.min(cap);
        self.cfg
            .preferred_batch_sizes
            .iter()
            .rev()
            .find(|&&p| p <= fit)
            .copied()
            .or_else(|| (n >= cap).then_some(cap))
    }

    /// The queue's next item among the ready groups, then up to its group's size more of the
    /// same key.
    fn take(&mut self, ready: &HashMap<K, u32>, now: Instant) -> Option<Batch<T, K>> {
        let head = self
            .queue
            .try_pop_where(|q| ready.contains_key(&q.item.key))?;
        let key = head.item.key.clone();
        let size = ready.get(&key).copied().unwrap_or(1).max(1);
        let mut items = vec![head];
        while items.len() < usize::try_from(size).unwrap_or(usize::MAX) {
            match self.queue.try_pop_where(|q| q.item.key == key) {
                Some(q) => items.push(q),
                None => break,
            }
        }
        let items = items
            .into_iter()
            .map(|q| {
                self.forget(&q);
                BatchItem {
                    class: q.class,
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
        if let Some(arrivals) = self.groups.get_mut(key) {
            arrivals.remove(seq);
            if arrivals.is_empty() {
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
