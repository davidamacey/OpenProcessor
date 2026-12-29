//! The two queues in front of the model thread (plan 39 section D2), each with its own places: a job
//! somebody waits for goes before the bulk ones, and the bulk ones still get their turn.
//!
//! A job whose caller has left holds no place: it is taken out before its queue is judged full and before
//! the next job is chosen.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// The most jobs of the first queue taken in a row while one of the second waits.
const FIRST_IN_A_ROW: usize = 8;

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

    /// The next job, which counts as running until [`Self::done`]; waits for one. `None` once the queues
    /// are closed and empty.
    pub(crate) fn pop(&self) -> Option<T> {
        let mut lines = self.lines();
        loop {
            if let Some(job) = lines.choose() {
                lines.running = true;
                return Some(job);
            }
            if lines.closed {
                return None;
            }
            lines = self
                .changed
                .wait(lines)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The job of the last [`Self::pop`] has run.
    pub(crate) fn done(&self) {
        self.lines().running = false;
    }

    /// Whether a job runs or waits.
    pub(crate) fn busy(&self) -> bool {
        let mut lines = self.lines();
        lines.forget_the_abandoned();
        lines.running || !lines.first.is_empty() || !lines.second.is_empty()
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
        let Lines { first, second, .. } = &mut *lines;
        first.drain(..).chain(second.drain(..)).collect()
    }
}
