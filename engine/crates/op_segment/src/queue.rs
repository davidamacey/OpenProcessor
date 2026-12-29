//! The two queues in front of the model thread (plan 39 section D2), each with its own places: a job
//! somebody waits for goes before the bulk ones, and the bulk ones still get their turn.
//!
//! A job whose caller has left holds no place: it is taken out before its queue is judged full and before
//! the next job is chosen.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The most jobs of the first queue taken in a row while one of the second waits.
const FIRST_IN_A_ROW: usize = 8;
/// The longest the thread waits before it asks a decision with a time again, whatever the clock says.
const MAX_NAP: Duration = Duration::from_millis(250);

/// Which of the two queues a job waits in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    /// Somebody waits for the answer: the calls of the classes `live` and `interactive`.
    First,
    /// The calls of the classes `bulk` and `backfill`, and the HTTP routes.
    Second,
}

/// A job that can tell whether anybody still waits for it.
pub(crate) trait Waiting {
    fn abandoned(&self) -> bool;
}

/// What the taking thread does now, as its own rules say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision<A> {
    /// Take a waiting job.
    Run,
    /// Do this, and ask again.
    Act(A),
    /// Wait for a job or a change, at most this long.
    Wait(Option<Duration>),
}

/// What [`Queue::next`] gives the taking thread.
#[derive(Debug)]
pub(crate) enum Next<T, A> {
    Job(T),
    Act(A),
    /// The queues are closed, and no waiting job is to be run.
    Closed,
}

/// Why a job did not get in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refused {
    /// Its queue has no place.
    Full,
    /// No job gets in any more.
    Closed,
}

struct Lines<T> {
    first: VecDeque<T>,
    second: VecDeque<T>,
    /// Jobs of the first queue taken in a row while the second had one waiting.
    passed: usize,
    running: bool,
    closed: bool,
}

impl<T: Waiting> Lines<T> {
    fn forget_the_abandoned(&mut self) {
        self.first.retain(|job| !job.abandoned());
        self.second.retain(|job| !job.abandoned());
    }

    fn waiting(&mut self) -> bool {
        self.forget_the_abandoned();
        !self.first.is_empty() || !self.second.is_empty()
    }

    fn choose(&mut self) -> Option<T> {
        self.forget_the_abandoned();
        let due = self.passed >= FIRST_IN_A_ROW && !self.second.is_empty();
        if !due && let Some(job) = self.first.pop_front() {
            self.passed = if self.second.is_empty() {
                0
            } else {
                self.passed + 1
            };
            return Some(job);
        }
        self.passed = 0;
        self.second.pop_front()
    }
}

/// Two bounded queues and the one thread that takes from them.
pub(crate) struct Queue<T> {
    lines: Mutex<Lines<T>>,
    changed: Condvar,
    places: usize,
}

impl<T: Waiting> Queue<T> {
    /// Empty queues of `places` jobs each.
    pub(crate) fn new(places: usize) -> Self {
        Self {
            lines: Mutex::new(Lines {
                first: VecDeque::new(),
                second: VecDeque::new(),
                passed: 0,
                running: false,
                closed: false,
            }),
            changed: Condvar::new(),
            places,
        }
    }

    fn lines(&self) -> MutexGuard<'_, Lines<T>> {
        // nothing panics while it is held, and a poisoned lock still holds whole queues
        self.lines.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Put `job` at the end of its queue, without waiting for a place.
    pub(crate) fn push(&self, priority: Priority, job: T) -> Result<(), Refused> {
        let mut lines = self.lines();
        if lines.closed {
            return Err(Refused::Closed);
        }
        let line = match priority {
            Priority::First => &mut lines.first,
            Priority::Second => &mut lines.second,
        };
        line.retain(|job| !job.abandoned());
        if line.len() >= self.places {
            return Err(Refused::Full);
        }
        line.push_back(job);
        drop(lines);
        self.changed.notify_one();
        Ok(())
    }

    /// What `decide` says to do, told whether a job waits. A job taken counts as running until
    /// [`Self::done`]. Waits while `decide` says so; [`Self::wake`] makes it ask again. A closed queue
    /// gives the jobs that `decide` runs and then [`Next::Closed`], and nothing else.
    pub(crate) fn next<A>(&self, mut decide: impl FnMut(bool) -> Decision<A>) -> Next<T, A> {
        let mut lines = self.lines();
        loop {
            let waiting = lines.waiting();
            let nap = match decide(waiting) {
                Decision::Run => {
                    if let Some(job) = lines.choose() {
                        lines.running = true;
                        return Next::Job(job);
                    }
                    None
                }
                Decision::Act(step) if !lines.closed => return Next::Act(step),
                Decision::Act(_) => None,
                Decision::Wait(nap) => nap,
            };
            if lines.closed {
                return Next::Closed;
            }
            lines = match nap {
                Some(nap) => {
                    let waited = self.changed.wait_timeout(lines, nap.min(MAX_NAP));
                    waited.unwrap_or_else(PoisonError::into_inner).0
                }
                None => self
                    .changed
                    .wait(lines)
                    .unwrap_or_else(PoisonError::into_inner),
            };
        }
    }

    /// Something that [`Self::next`]'s decision reads has changed.
    pub(crate) fn wake(&self) {
        // taken, so that the change is not made between the decision and the wait
        drop(self.lines());
        self.changed.notify_all();
    }

    /// Whether a job waits.
    pub(crate) fn waiting(&self) -> bool {
        self.lines().waiting()
    }

    /// Takes every waiting job out; the queues stay open.
    pub(crate) fn drain(&self) -> Vec<T> {
        let mut lines = self.lines();
        let Lines { first, second, .. } = &mut *lines;
        first.drain(..).chain(second.drain(..)).collect()
    }

    /// The job of the last [`Self::next`] has run.
    pub(crate) fn done(&self) {
        self.lines().running = false;
    }

    /// Whether a job runs or waits.
    pub(crate) fn busy(&self) -> bool {
        let mut lines = self.lines();
        lines.waiting() || lines.running
    }

    /// No job gets in from now on; those that wait are still taken.
    pub(crate) fn close(&self) {
        self.lines().closed = true;
        self.changed.notify_all();
    }

    /// No job gets in or is taken from now on: those that were waiting.
    pub(crate) fn fail(&self) -> Vec<T> {
        let mut lines = self.lines();
        lines.closed = true;
        lines.running = false;
        drop(lines);
        self.changed.notify_all();
        self.drain()
    }
}
