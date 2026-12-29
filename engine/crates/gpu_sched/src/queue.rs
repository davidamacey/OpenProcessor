// Adapted from transcribe-app `engine/crates/ot-engine-core/src/queue.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the class names; the cost and the served window are gone, and the backfill minimum share
// became a count of consecutive higher-class pops (`turn_after`) that applies to every lower class;
// the async `pop` and its `Notify` are gone (the batcher polls); the push takes the time from the
// caller, so a fake clock drives every test.

//! `ClassQueue<T>`: the one bounded queue with the scheduler's ordering.
//!
//! Every model batcher holds one, so the ordering rule exists once. Pop order (plan 6.2, the
//! `priority_levels` of <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md>):
//!
//! 1. **A turn for a starved class.** A lower class that had work ready through
//!    [`ClassQueue::turn_after`] consecutive pops of higher classes is owed a turn, and is served
//!    next once `turn_after` pops have passed since the last turn; of several owed classes the
//!    one served longest ago goes. Without it strict priority lets a constant stream of `Interactive`
//!    calls hold `Bulk` back for ever. The source engine's queue gave its backfill class a minimum share
//!    of the audio-seconds served over a window of 200 pops (default 5 %); this is the same
//!    guarantee counted in pops, which are batches here and all cost the same to count, so it needs no
//!    window, no cost and no float: the starved classes together get at least one pop in every
//!    `turn_after + 1` (default [`DEFAULT_TURN_AFTER`], about 6 %), and take those turns in rotation.
//! 2. Otherwise strict class priority: `Live > Interactive > Bulk > Backfill`.
//! 3. Inside a class, round-robin over [`FairnessKey`]s; FIFO inside a key.
//!
//! The turn does not widen the highest waiting class's wait beyond one batch: two turns are always at
//! least `turn_after` pops apart, and between them the next pop is the highest class with work. A running
//! batch is never interrupted (the queue only orders; the runner executes), so an `Interactive` call with
//! no `Live` work ahead of it waits for at most the one lower-class batch in flight.
//!
//! Each class holds at most `max_queue_size` items: a push beyond that returns the item in
//! [`QueueFull`] (`ModelQueuePolicy.max_queue_size`, which rejects immediately). The state
//! sits behind one `std::sync::Mutex`; a panic in a caller's predicate leaves the queue usable
//! (`crate::sync::lock`).

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Mutex;
use std::time::Instant;

use crate::class::{Class, FairnessKey};
use crate::sync::lock;

/// Consecutive higher-class pops after which a lower class that had work ready is served: 16, so
/// a starved class gets at least 1 pop in 17 (5.9 %; the source engine's backfill default was
/// 5 % of the served audio-seconds), or 1 in 17 for each class starved with it. At six videos a batch of
/// the detector takes about 10 ms, so the wait of `Backfill` under constant `Bulk` work alone is bounded by
/// about 170 ms of the model's time.
pub const DEFAULT_TURN_AFTER: NonZeroU32 = NonZeroU32::MIN.saturating_add(15);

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

    /// Whether the head of some key satisfies `pred`.
    fn has_head_where(&self, pred: &impl Fn(&Queued<T>) -> bool) -> bool {
        self.rotation.iter().any(|k| {
            self.per_key
                .get(k)
                .and_then(VecDeque::front)
                .is_some_and(pred)
        })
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

/// One place per class in every per-class array.
const CLASSES: usize = Class::ALL.len();

/// The lanes and what the turn rule counts.
struct State<T> {
    lanes: [Lane<T>; CLASSES],
    /// Per class, the higher-class pops it has seen with work ready since it was last served.
    streak: [u32; CLASSES],
    /// Pops since the last turn.
    since_turn: u32,
    /// Pops so far, and per class the number of the pop that last served it.
    pops: u64,
    served_at: [u64; CLASSES],
}

impl<T> State<T> {
    /// The class owed a turn now: at least `after` pops since the last turn, and a class other
    /// than the one strict priority would serve that has been passed over for `after` pops; the
    /// one served longest ago when several are.
    fn owed_turn(&self, after: NonZeroU32, pred: &impl Fn(&Queued<T>) -> bool) -> Option<Class> {
        if self.since_turn < after.get() {
            return None;
        }
        let first = Class::ALL
            .into_iter()
            .find(|c| self.lanes[c.index()].has_head_where(pred))?;
        Class::ALL
            .into_iter()
            .filter(|c| {
                *c != first
                    && self.streak[c.index()] >= after.get()
                    && self.lanes[c.index()].has_head_where(pred)
            })
            .min_by_key(|c| self.served_at[c.index()])
    }

    /// Books a pop of `class` (`turn`: it was a turn): its own streak restarts, and every lower
    /// class with work ready has been passed over once more.
    fn record_pop(&mut self, class: Class, turn: bool, pred: &impl Fn(&Queued<T>) -> bool) {
        self.pops += 1;
        self.served_at[class.index()] = self.pops;
        self.streak[class.index()] = 0;
        self.since_turn = if turn {
            0
        } else {
            self.since_turn.saturating_add(1)
        };
        for lower in Class::ALL.into_iter().skip(class.index() + 1) {
            if self.lanes[lower.index()].has_head_where(pred) {
                let streak = &mut self.streak[lower.index()];
                *streak = streak.saturating_add(1);
            }
        }
    }
}

/// A bounded queue with the scheduler's ordering (module docs).
pub struct ClassQueue<T> {
    max_queue_size: usize,
    turn_after: Option<NonZeroU32>,
    state: Mutex<State<T>>,
}

impl<T> fmt::Debug for ClassQueue<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClassQueue")
            .field("max_queue_size", &self.max_queue_size)
            .field("turn_after", &self.turn_after)
            .finish_non_exhaustive()
    }
}

impl<T> ClassQueue<T> {
    /// An empty queue whose every class holds at most `max_queue_size` items and whose lower
    /// classes get a turn after [`DEFAULT_TURN_AFTER`] pops.
    #[must_use]
    pub fn new(max_queue_size: usize) -> Self {
        Self::with_turn_after(max_queue_size, Some(DEFAULT_TURN_AFTER))
    }

    /// As [`Self::new`], with a lower class served after `turn_after` consecutive higher-class
    /// pops; `None` is strict priority (a lower class waits as long as a higher one has work).
    #[must_use]
    pub fn with_turn_after(max_queue_size: usize, turn_after: Option<NonZeroU32>) -> Self {
        Self {
            max_queue_size,
            turn_after,
            state: Mutex::new(State {
                lanes: std::array::from_fn(|_| Lane::new()),
                streak: [0; CLASSES],
                since_turn: u32::MAX,
                pops: 0,
                served_at: [0; CLASSES],
            }),
        }
    }

    /// Consecutive higher-class pops after which a starved lower class is served; `None` for
    /// strict priority.
    #[must_use]
    pub fn turn_after(&self) -> Option<NonZeroU32> {
        self.turn_after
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
        let mut st = lock(&self.state);
        let State { lanes, streak, .. } = &mut *st;
        let lane = &mut lanes[class.index()];
        if lane.len >= self.max_queue_size {
            return Err(QueueFull { class, item });
        }
        if lane.len == 0 {
            // an item that arrives at an empty lane has waited behind nothing yet
            streak[class.index()] = 0;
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
    /// uses this to take the next item that fits its batch without reordering the rest. A class
    /// counts as having work ready only through such a head.
    pub fn try_pop_where(&self, pred: impl Fn(&Queued<T>) -> bool) -> Option<Queued<T>> {
        let mut st = lock(&self.state);
        let owed = self.turn_after.and_then(|after| st.owed_turn(after, &pred));
        let (class, popped) = if let Some(class) = owed {
            (class, st.lanes[class.index()].take_head_where(&pred)?)
        } else {
            Class::ALL
                .into_iter()
                .find_map(|c| Some((c, st.lanes[c.index()].take_head_where(&pred)?)))?
        };
        st.record_pop(class, owed.is_some(), &pred);
        Some(popped)
    }

    /// Removes the first queued item (any class, any position) that satisfies `pred`. Used for
    /// cancellation and for dropping an expired deadline: the item leaves at once.
    pub fn remove_where(&self, pred: impl Fn(&Queued<T>) -> bool) -> Option<Queued<T>> {
        let mut st = lock(&self.state);
        Class::ALL
            .into_iter()
            .find_map(|c| st.lanes[c.index()].remove_where(&pred))
    }

    /// Items waiting in `class`.
    #[must_use]
    pub fn depth(&self, class: Class) -> usize {
        lock(&self.state).lanes[class.index()].len
    }

    /// Items waiting in every class.
    #[must_use]
    pub fn len(&self) -> usize {
        lock(&self.state).lanes.iter().map(|l| l.len).sum()
    }

    /// True when nothing waits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
