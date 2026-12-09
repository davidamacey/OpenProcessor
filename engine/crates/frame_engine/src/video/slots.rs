//! Who may start analysing next: K slots, some held back for fresh videos, solo requests and a
//! bounded waiting line. Port of the C++ engine's `server/admission.*` with its tests.
//!
//! One engine process per card owns the slot count, so the count lives here and not in a store.
//! A slot is a [`SlotGuard`]: it is given back when the guard drops, which also happens when the
//! handler's future is dropped (the client went away), so no path leaks one.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::sync::Notify;

use super::proto::Priority;

/// What a caller asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionRequest {
    /// The video's reference; one request per reference at a time.
    pub video_ref: String,
    /// Fresh videos go before backlog and may use the slots held for them.
    pub priority: Priority,
    /// Runs with no batch-mate: starts only on an empty engine and nothing starts beside it.
    pub solo: bool,
}

/// The answer of [`Admission::acquire`].
#[derive(Debug)]
pub enum Admit {
    /// A slot is held until the guard drops.
    Admitted(SlotGuard),
    /// More requests than slots are already waiting.
    Full,
    /// This `video_ref` is already waiting or running.
    Duplicate,
    /// [`Admission::cancel`] reached the waiting request.
    Gone,
    /// [`Admission::begin_drain`] was called.
    Draining,
}

/// Where a cancelled request was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelWhere {
    /// No request has this reference.
    Unknown,
    /// It was waiting and leaves with [`Admit::Gone`].
    Waiting,
    /// It runs and sees [`SlotGuard::cancelled`].
    Running,
}

/// The counts `Status` reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Snapshot {
    /// K.
    pub slots: u32,
    /// How many of the K run only fresh videos.
    pub fresh_slots: u32,
    /// Requests holding a slot.
    pub running: u32,
    /// Requests in the line.
    pub waiting: u32,
}

/// The slot counts are not usable.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SlotConfigError {
    /// K is 0.
    #[error("slots must be at least 1")]
    NoSlots,
    /// More held slots than slots.
    #[error("fresh_slots {fresh} must not exceed slots {slots}")]
    TooManyFresh {
        /// The held count asked for.
        fresh: u32,
        /// K.
        slots: u32,
    },
}

#[derive(Debug)]
struct Entry {
    request: AdmissionRequest,
    running: bool,
    cancelled: Arc<AtomicBool>,
}

#[derive(Debug, Default)]
struct State {
    entries: BTreeMap<String, Entry>,
    /// Waiting references in service order.
    line: VecDeque<String>,
    running: u32,
    backlog_running: u32,
    solo_running: bool,
    draining: bool,
}

#[derive(Debug)]
struct Inner {
    slots: u32,
    fresh_slots: u32,
    state: Mutex<State>,
    changed: Notify,
}

/// The slot table of one engine.
#[derive(Debug, Clone)]
pub struct Admission {
    inner: Arc<Inner>,
}

impl Inner {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_fresh(entry: &Entry) -> bool {
        entry.request.priority == Priority::Fresh
    }

    fn can_start(&self, s: &State, entry: &Entry) -> bool {
        if s.solo_running {
            return false;
        }
        if entry.request.solo {
            return s.running == 0;
        }
        if s.running >= self.slots {
            return false;
        }
        Self::is_fresh(entry) || s.backlog_running < self.slots - self.fresh_slots
    }

    /// The reference of the first request that may start now.
    fn pick(&self, s: &State) -> Option<String> {
        for reference in &s.line {
            let entry = &s.entries[reference];
            if entry.cancelled.load(Ordering::Acquire) {
                continue;
            }
            if self.can_start(s, entry) {
                return Some(reference.clone());
            }
            // A solo request that cannot start holds the line.
            if entry.request.solo {
                return None;
            }
        }
        None
    }

    fn leave_line(&self, s: &mut State, reference: &str) {
        s.line.retain(|r| r != reference);
        s.entries.remove(reference);
        self.changed.notify_waiters();
    }

    fn release(&self, reference: &str) {
        let mut s = self.state();
        let Some(entry) = s.entries.get(reference) else {
            return;
        };
        if !entry.running {
            return;
        }
        let (fresh, solo) = (Self::is_fresh(entry), entry.request.solo);
        s.running -= 1;
        if !fresh {
            s.backlog_running -= 1;
        }
        if solo {
            s.solo_running = false;
        }
        s.entries.remove(reference);
        self.changed.notify_waiters();
    }
}

/// A held slot; dropping it gives the slot back.
#[derive(Debug)]
pub struct SlotGuard {
    inner: Arc<Inner>,
    video_ref: String,
    cancelled: Arc<AtomicBool>,
}

impl SlotGuard {
    /// The video this slot runs.
    #[must_use]
    pub fn video_ref(&self) -> &str {
        &self.video_ref
    }

    /// True once [`Admission::cancel`] reached the running request.
    #[must_use]
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.inner.release(&self.video_ref);
    }
}

/// Removes a waiting request when the waiting future is dropped before it was admitted.
struct Waiting<'a> {
    inner: &'a Inner,
    video_ref: String,
    armed: bool,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut s = self.inner.state();
            self.inner.leave_line(&mut s, &self.video_ref);
        }
    }
}

impl Admission {
    /// `fresh_slots` of the `slots` run only fresh videos.
    ///
    /// # Errors
    ///
    /// [`SlotConfigError`] when `slots` is 0 or `fresh_slots` exceeds it.
    pub fn new(slots: u32, fresh_slots: u32) -> Result<Self, SlotConfigError> {
        if slots == 0 {
            return Err(SlotConfigError::NoSlots);
        }
        if fresh_slots > slots {
            return Err(SlotConfigError::TooManyFresh {
                fresh: fresh_slots,
                slots,
            });
        }
        Ok(Self {
            inner: Arc::new(Inner {
                slots,
                fresh_slots,
                state: Mutex::new(State::default()),
                changed: Notify::new(),
            }),
        })
    }

    /// Waits until the request may start. The line is fresh before backlog, first come first
    /// served inside each. A solo request starts only on an empty engine and nothing starts while
    /// it runs; a waiting solo request that cannot start yet holds the line, so a steady stream of
    /// others cannot starve it. Dropping the future leaves the line.
    pub async fn acquire(&self, request: AdmissionRequest) -> Admit {
        let reference = request.video_ref.clone();
        let cancelled = Arc::new(AtomicBool::new(false));
        {
            let mut s = self.inner.state();
            if s.draining {
                return Admit::Draining;
            }
            if s.entries.contains_key(&reference) {
                return Admit::Duplicate;
            }
            let fresh = request.priority == Priority::Fresh;
            s.entries.insert(
                reference.clone(),
                Entry {
                    request,
                    running: false,
                    cancelled: Arc::clone(&cancelled),
                },
            );
            // Fresh requests go before the first backlog request of the line.
            let at = if fresh {
                s.line
                    .iter()
                    .position(|other| !Inner::is_fresh(&s.entries[other]))
                    .unwrap_or(s.line.len())
            } else {
                s.line.len()
            };
            s.line.insert(at, reference.clone());
            if self.inner.pick(&s).as_deref() != Some(reference.as_str())
                && s.line.len() > self.inner.slots as usize
            {
                self.inner.leave_line(&mut s, &reference);
                return Admit::Full;
            }
        }
        let mut waiting = Waiting {
            inner: &self.inner,
            video_ref: reference.clone(),
            armed: true,
        };
        loop {
            // Registered before the state is read, so a change between the read and the wait is
            // not missed (`Notify::notified`, "enable").
            let notified = self.inner.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut s = self.inner.state();
                if s.draining {
                    waiting.armed = false;
                    self.inner.leave_line(&mut s, &reference);
                    return Admit::Draining;
                }
                if cancelled.load(Ordering::Acquire) {
                    waiting.armed = false;
                    self.inner.leave_line(&mut s, &reference);
                    return Admit::Gone;
                }
                if self.inner.pick(&s).as_deref() == Some(reference.as_str()) {
                    waiting.armed = false;
                    s.line.retain(|r| *r != reference);
                    let entry = s.entries.get_mut(&reference);
                    let Some(entry) = entry else {
                        return Admit::Gone;
                    };
                    entry.running = true;
                    let (fresh, solo) = (Inner::is_fresh(entry), entry.request.solo);
                    s.running += 1;
                    if !fresh {
                        s.backlog_running += 1;
                    }
                    if solo {
                        s.solo_running = true;
                    }
                    self.inner.changed.notify_waiters();
                    return Admit::Admitted(SlotGuard {
                        inner: Arc::clone(&self.inner),
                        video_ref: reference,
                        cancelled,
                    });
                }
            }
            notified.await;
        }
    }

    /// Marks the request cancelled: a waiting one leaves with [`Admit::Gone`], a running one sees
    /// [`SlotGuard::cancelled`].
    pub fn cancel(&self, video_ref: &str) -> CancelWhere {
        let s = self.inner.state();
        let Some(entry) = s.entries.get(video_ref) else {
            return CancelWhere::Unknown;
        };
        entry.cancelled.store(true, Ordering::Release);
        let running = entry.running;
        drop(s);
        self.inner.changed.notify_waiters();
        if running {
            CancelWhere::Running
        } else {
            CancelWhere::Waiting
        }
    }

    /// No new request is admitted; every waiting one leaves with [`Admit::Draining`]. Running ones continue.
    pub fn begin_drain(&self) {
        self.inner.state().draining = true;
        self.inner.changed.notify_waiters();
    }

    /// True after [`Admission::begin_drain`].
    #[must_use]
    pub fn draining(&self) -> bool {
        self.inner.state().draining
    }

    /// True once no request is waiting or running; gives up after `timeout`.
    pub async fn wait_idle(&self, timeout: Duration) -> bool {
        let wait = async {
            loop {
                let notified = self.inner.changed.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.inner.state().entries.is_empty() {
                    return;
                }
                notified.await;
            }
        };
        tokio::time::timeout(timeout, wait).await.is_ok()
    }

    /// The counts for `Status`.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        let s = self.inner.state();
        Snapshot {
            slots: self.inner.slots,
            fresh_slots: self.inner.fresh_slots,
            running: s.running,
            waiting: u32::try_from(s.line.len()).unwrap_or(u32::MAX),
        }
    }
}

#[cfg(test)]
mod tests;
