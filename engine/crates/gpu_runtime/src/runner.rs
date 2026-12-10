// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/runner.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the batcher is `gpu_sched`'s (items carry a class, a fairness key and a deadline); the
// live gate and the continuous executor are gone; an expired item is answered through `Job::finish`;
// the executor is built on the runner thread by a setup closure, whose failure (a failed warm-up)
// is reported to the spawner.

//! `ModelRunner`: one OS thread per model that turns its batcher's batches into executor calls
//! (plan 6.2: `instance_group.count` runners, each its own thread).
//!
//! - **One thread per model.** Model execution blocks on the card, so it never runs on an async
//!   worker; one thread also gives one ordered stream of units per model. Concurrency comes from
//!   batching, never from a second weight copy.
//! - **Bounded input.** Producers call [`RunnerHandle::submit`] from any thread; it never blocks
//!   and returns [`SubmitError::Busy`] with a retry hint when the item's class is full. The
//!   batcher's class queue is the bounded channel: a second channel in front of it would only add a
//!   second bound and a second place to lose items at shutdown. A `Condvar` wakes the thread; every
//!   wait has a timeout.
//! - **Graceful shutdown.** [`ModelRunner::shutdown`] refuses new items, runs everything queued
//!   (ignoring the delay), and waits for the thread with a timeout; a runner that does not stop in
//!   time is reported, never killed.
//!
//! A panicking executor loses its batch (its jobs' reply channels close, which their owners see as
//! a failure) but does not stop the runner.

use std::hash::Hash;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gpu_sched::{Batch, BatcherCore, Busy, Clock, Poll, Polled, Refused, Submission, TooManyRows};

use crate::governor::ModelId;
use crate::model::{Job, JobError, LoadError};

/// The longest the thread sleeps without looking at its batcher again.
const MAX_IDLE_WAIT: Duration = Duration::from_secs(1);

/// Why a submission was not queued. Each carries the item back.
pub enum SubmitError<T> {
    /// The item's class is full; retry after the hint.
    Busy(Busy<T>),
    /// The item has more rows than a batch of the model can hold; a retry cannot succeed.
    TooManyRows(TooManyRows<T>),
    /// The runner is shutting down.
    Closed(T),
}

impl<T> std::fmt::Debug for SubmitError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy(busy) => f.debug_tuple("Busy").field(busy).finish(),
            Self::TooManyRows(rows) => f.debug_tuple("TooManyRows").field(rows).finish(),
            Self::Closed(_) => f.write_str("Closed"),
        }
    }
}

impl<T> From<Refused<T>> for SubmitError<T> {
    fn from(refused: Refused<T>) -> Self {
        match refused {
            Refused::Busy(busy) => Self::Busy(busy),
            Refused::TooManyRows(rows) => Self::TooManyRows(rows),
        }
    }
}

/// Why a runner did not start or stop cleanly.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RunnerError {
    /// The OS refused the thread.
    #[error("the {model} runner thread did not start: {source}")]
    Spawn {
        /// The model.
        model: ModelId,
        /// The OS error.
        source: std::io::Error,
    },
    /// The executor's setup (load and warm-up) failed.
    #[error("the {model} runner's setup failed: {source}")]
    Setup {
        /// The model.
        model: ModelId,
        /// What failed.
        source: Box<LoadError>,
    },
    /// The executor's setup did not finish in time; the thread exits when it does.
    #[error("the {model} runner's setup took longer than {timeout:?}")]
    SetupTimeout {
        /// The model.
        model: ModelId,
        /// The timeout given.
        timeout: Duration,
    },
    /// Its thread was still running a batch when the shutdown timeout passed.
    #[error("the {model} runner did not stop within {timeout:?}; {queued} items were still queued")]
    ShutdownTimeout {
        /// The model.
        model: ModelId,
        /// The timeout given.
        timeout: Duration,
        /// Items still queued.
        queued: usize,
    },
    /// Its thread panicked outside an executor call.
    #[error("the {0} runner thread panicked")]
    Panicked(ModelId),
}

struct State<J, K> {
    core: BatcherCore<J, K>,
    closing: bool,
}

struct Shared<J, K> {
    model: ModelId,
    state: Mutex<State<J, K>>,
    wake: Condvar,
    clock: Arc<dyn Clock>,
}

impl<J, K> Shared<J, K> {
    /// Every update of the state is a single batcher call or a flag, so a poisoned lock still
    /// holds a consistent batcher.
    fn lock(&self) -> MutexGuard<'_, State<J, K>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A cloneable submitter for a model runner.
pub struct RunnerHandle<J, K>(Arc<Shared<J, K>>);

impl<J, K> Clone for RunnerHandle<J, K> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<J, K> std::fmt::Debug for RunnerHandle<J, K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnerHandle")
            .field("model", &self.0.model)
            .finish_non_exhaustive()
    }
}

impl<J, K: Clone + Eq + Hash> RunnerHandle<J, K> {
    /// Queue a job; never blocks.
    ///
    /// # Errors
    ///
    /// [`SubmitError::Busy`] when its class is full, [`SubmitError::TooManyRows`] when the job
    /// alone has more rows than a batch holds, [`SubmitError::Closed`] during shutdown.
    pub fn submit(&self, s: Submission<J, K>) -> Result<(), SubmitError<J>> {
        let now = self.0.clock.now();
        let mut st = self.0.lock();
        if st.closing {
            return Err(SubmitError::Closed(s.item));
        }
        st.core.submit(s, now).map_err(SubmitError::from)?;
        drop(st);
        self.0.wake.notify_one();
        Ok(())
    }

    /// Remove every queued job that matches `pred` (a cancelled call). A job already in a batch
    /// is not here; its owner discards the answer.
    pub fn cancel_where(&self, pred: impl Fn(&J) -> bool) -> Vec<J> {
        self.0.lock().core.cancel_where(pred)
    }

    /// Jobs waiting.
    #[must_use]
    pub fn queued(&self) -> usize {
        self.0.lock().core.len()
    }
}

/// The thread of one model (module docs).
pub struct ModelRunner<J, K> {
    handle: RunnerHandle<J, K>,
    thread: Option<JoinHandle<()>>,
    done: mpsc::Receiver<()>,
}

impl<J, K> std::fmt::Debug for ModelRunner<J, K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelRunner")
            .field("model", &self.handle.0.model)
            .finish_non_exhaustive()
    }
}

impl<J: Job, K: Clone + Eq + Hash + Send + 'static> ModelRunner<J, K> {
    /// Start the thread of `model`. `setup` runs on it first and builds the executor (the load
    /// and the warm-up happen there); `exec` then runs each batch, owns its jobs and answers each
    /// through [`Job::finish`]. The call returns once the setup has finished.
    ///
    /// # Errors
    ///
    /// [`RunnerError::Spawn`], [`RunnerError::Setup`] with the setup's error, or
    /// [`RunnerError::SetupTimeout`] (the thread then exits as soon as its setup returns).
    pub fn spawn<E>(
        model: ModelId,
        core: BatcherCore<J, K>,
        clock: Arc<dyn Clock>,
        setup_timeout: Duration,
        setup: impl FnOnce() -> Result<E, LoadError> + Send + 'static,
    ) -> Result<Self, RunnerError>
    where
        E: FnMut(Batch<J, K>) + Send + 'static,
    {
        let shared = Arc::new(Shared {
            model: model.clone(),
            state: Mutex::new(State {
                core,
                closing: false,
            }),
            wake: Condvar::new(),
            clock,
        });
        let (done_tx, done) = mpsc::sync_channel(1);
        let (ready_tx, ready) = mpsc::sync_channel(1);
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name(format!("gpu-model-{model}"))
            .spawn(move || {
                let built = catch_unwind(AssertUnwindSafe(setup))
                    .unwrap_or_else(|_| Err(LoadError::Failed("the setup panicked".to_owned())));
                match built {
                    Ok(exec) => {
                        // The spawner may have given up; the loop then sees `closing` and ends.
                        let _ = ready_tx.send(None);
                        run(&worker, exec);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Some(e));
                    }
                }
                let _ = done_tx.send(());
            })
            .map_err(|source| RunnerError::Spawn {
                model: model.clone(),
                source,
            })?;
        let this = Self {
            handle: RunnerHandle(shared),
            thread: Some(thread),
            done,
        };
        match ready.recv_timeout(setup_timeout) {
            Ok(None) => Ok(this),
            Ok(Some(source)) => Err(RunnerError::Setup {
                model,
                source: Box::new(source),
            }),
            Err(RecvTimeoutError::Timeout) => Err(RunnerError::SetupTimeout {
                model,
                timeout: setup_timeout,
            }),
            Err(RecvTimeoutError::Disconnected) => Err(RunnerError::Panicked(model)),
        }
    }

    /// A submitter for producers on other threads.
    #[must_use]
    pub fn handle(&self) -> RunnerHandle<J, K> {
        self.handle.clone()
    }

    /// Refuse new items, run what is queued, and wait up to `timeout` for the thread.
    ///
    /// # Errors
    ///
    /// [`RunnerError::ShutdownTimeout`] when a batch is still running at the timeout (the thread
    /// finishes on its own and is detached); [`RunnerError::Panicked`].
    pub fn shutdown(mut self, timeout: Duration) -> Result<(), RunnerError> {
        self.close();
        let shared = &self.handle.0;
        match self.done.recv_timeout(timeout) {
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {}
            Err(RecvTimeoutError::Timeout) => {
                return Err(RunnerError::ShutdownTimeout {
                    model: shared.model.clone(),
                    timeout,
                    queued: shared.lock().core.len(),
                });
            }
        }
        match self.thread.take().map(JoinHandle::join) {
            Some(Err(_)) => Err(RunnerError::Panicked(shared.model.clone())),
            _ => Ok(()),
        }
    }

    fn close(&self) {
        self.handle.0.lock().closing = true;
        self.handle.0.wake.notify_all();
    }
}

impl<J, K> Drop for ModelRunner<J, K> {
    /// Dropping without [`ModelRunner::shutdown`] still drains: the thread runs what is queued
    /// and exits on its own. Nothing waits here.
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.handle.0.lock().closing = true;
            self.handle.0.wake.notify_all();
        }
    }
}

/// The thread's loop: dispatch what is due, sleep until the next deadline or a submission.
fn run<J: Job, K: Clone + Eq + Hash>(shared: &Shared<J, K>, mut exec: impl FnMut(Batch<J, K>)) {
    let mut st = shared.lock();
    loop {
        let now = shared.clock.now();
        let Polled { expired, next } = if st.closing {
            st.core.flush(now)
        } else {
            st.core.poll(now)
        };
        if !expired.is_empty() {
            drop(st);
            for job in expired {
                job.finish(Err(JobError::Expired));
            }
            st = shared.lock();
        }
        let wait = match next {
            Poll::Ready(batch) => {
                drop(st);
                let started = Instant::now();
                if catch_unwind(AssertUnwindSafe(|| exec(batch))).is_err() {
                    tracing::error!(model = %shared.model, "a model executor panicked; its batch is lost");
                }
                st = shared.lock();
                st.core.record_exec(started.elapsed());
                continue;
            }
            Poll::Empty if st.closing => return,
            Poll::WaitUntil(at) => at.saturating_duration_since(now).min(MAX_IDLE_WAIT),
            Poll::Empty => MAX_IDLE_WAIT,
        };
        st = shared
            .wake
            .wait_timeout(st, wait)
            .map_or_else(|e| e.into_inner().0, |(guard, _)| guard);
    }
}
