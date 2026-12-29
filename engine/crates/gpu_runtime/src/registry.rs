// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/registry.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the registry never evicts by itself, so the eviction policy, minimum residency, load order
// and wait answers are gone (the policy is the caller's: preload, on demand and idle unload are
// Python's and arrive as load and unload calls); a model's state is `gpu_sched`'s residency machine
// with leased calls and a bounded drain; the runner thread and the weight store
// are built here; the out-of-memory rule lives with the runner (`unit.rs`).

//! The model registry: which models are on the card, and their lifecycle (plan 6.3).
//!
//! - **Explicit.** [`ModelRegistry::load`] and [`ModelRegistry::begin_unload`] are the repository
//!   calls (`RepositoryModelLoad`, `RepositoryModelUnload`). A load beyond the budget is **refused
//!   with its reason** (the governor's arithmetic), never made room for by dropping someone else.
//! - **One weight copy.** Weights come through the shared [`WeightStore`], so a tensor two models
//!   carry is resident once. Concurrency comes from batching, never from a second copy.
//! - **States** are `gpu_sched`'s: absent, loading, ready, draining, unloaded. A call holds a
//!   [`ModelHandle`], which is a lease (a refcount) taken only while the model is ready; unload
//!   turns the model to draining (no new lease), waits for the leases within a grace period, then
//!   stops the runner and frees the weights. A drain that outlasts its grace is never forced: the
//!   unload is given up and reported, and the model serves again. This removes the unload race of
//!   a repository that unloads under a running request.
//! - **Calls block**: a load reads files and uploads weights on the calling thread, so it belongs
//!   on a blocking pool, never on an async worker.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use gpu_sched::{
    BatcherConfig, BatcherConfigError, BatcherCore, Clock, DrainStatus, Lease, Residency,
    ResidencyError, ResidencyState, Submission,
};

use crate::device::DeviceBackend;
use crate::governor::{EvictingGovernor, Lease as VramLease, ModelId, VramError};
use crate::model::{Job, LoadContext, LoadError, Model, ModelBuilder};
use crate::residency::ModelStatus;
use crate::runner::{ModelRunner, RunnerError, RunnerHandle, SubmitError};
use crate::unit::UnitRunner;
use crate::weights::WeightStore;

/// The registry's time limits; every wait in the runtime is bounded by one of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeSettings {
    /// How long a runner's setup (the warm-up batches) may take.
    pub setup_timeout: Duration,
    /// How long an unload waits for the runner thread to stop.
    pub shutdown_timeout: Duration,
}

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            setup_timeout: Duration::from_secs(120),
            shutdown_timeout: Duration::from_secs(30),
        }
    }
}

/// Why the registry could not serve a request.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RegistryError {
    /// No model with this id is registered.
    #[error("model {0} is not registered")]
    Unknown(ModelId),
    /// The model is not in a state that allows the action; a call on a model that is not ready
    /// fails closed.
    #[error("model {model}: {source}")]
    State {
        /// The model.
        model: ModelId,
        /// The refused transition.
        source: ResidencyError,
    },
    /// The model loaded with other job or key types than the caller asked for.
    #[error("model {0} does not take the job and key types asked for")]
    WrongTypes(ModelId),
    /// The batcher settings are invalid.
    #[error("model {model}: {source}")]
    Batcher {
        /// The model.
        model: ModelId,
        /// The refused setting.
        source: BatcherConfigError,
    },
    /// The load failed; nothing stays allocated, the model is as it was.
    #[error("loading {model}: {source}")]
    Load {
        /// The model.
        model: ModelId,
        /// Why: a refused lease, a hash mismatch, a failed warm-up.
        source: Box<LoadError>,
    },
    /// The runner thread did not start or stop cleanly.
    #[error(transparent)]
    Runner(#[from] RunnerError),
    /// Calls still hold the model after its grace period; the unload is given up and the model is
    /// ready again.
    #[error(
        "model {model} is still held by {leases} call(s) after its grace period; it stays loaded"
    )]
    StillLeased {
        /// The model.
        model: ModelId,
        /// Leases out.
        leases: usize,
    },
}

/// Where an unload stands after [`ModelRegistry::complete_unload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unload {
    /// The model is unloaded; its weights and workspace leases are back with the governor.
    Done,
    /// Calls still hold the model and the grace period has not run out.
    Waiting {
        /// Leases out.
        leases: usize,
    },
}

/// A runner of any job and key type, stopped through one interface.
trait ErasedRunner: Send {
    fn shutdown(self: Box<Self>, timeout: Duration) -> Result<(), RunnerError>;
}

impl<J: Job, K: Clone + Eq + Hash + Send + 'static> ErasedRunner for ModelRunner<J, K> {
    fn shutdown(self: Box<Self>, timeout: Duration) -> Result<(), RunnerError> {
        Self::shutdown(*self, timeout)
    }
}

struct Entry {
    residency: Residency,
    /// The loaded model's runner and its typed submitter, while it is loaded.
    live: Option<Live>,
    /// Why the last load was refused; cleared when a load succeeds.
    reason: Option<String>,
}

impl Entry {
    fn status(&self) -> ModelStatus {
        ModelStatus {
            state: self.residency.state(),
            reason: self.reason.clone(),
            leases: self.residency.leases(),
        }
    }
}

struct Live {
    runner: Box<dyn ErasedRunner>,
    handle: Arc<dyn Any + Send + Sync>,
    /// What the load was measured to hold on the card beyond its leases ([`EvictingGovernor::adopt`]).
    unnamed: Option<VramLease>,
}

struct Shared<D: DeviceBackend> {
    dev: Arc<D>,
    gov: Arc<EvictingGovernor>,
    weights: Arc<WeightStore<D>>,
    clock: Arc<dyn Clock>,
    settings: RuntimeSettings,
    entries: Mutex<BTreeMap<ModelId, Entry>>,
    /// Held while one model is built and warmed up. A build reads weights, loads kernels and captures
    /// CUDA graphs on the card's context; builds that overlap in one process failed with stream-capture
    /// errors and, with four at once, a segmentation fault (Gate 2, 9 Dec 2026). Loads are rare, so
    /// they take turns; calls on loaded models are not held up.
    loading: Mutex<()>,
}

impl<D: DeviceBackend> Shared<D> {
    /// Every update of an entry is one field write, so a poisoned lock is still whole.
    fn lock(&self) -> MutexGuard<'_, BTreeMap<ModelId, Entry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A ready model with one call counted against it; dropping it ends the call's hold.
pub struct ModelHandle<J, K> {
    // Field order is drop order: the lease ends after the submitter is gone.
    runner: RunnerHandle<J, K>,
    _lease: Lease,
}

impl<J, K> fmt::Debug for ModelHandle<J, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelHandle").finish_non_exhaustive()
    }
}

impl<J: Job, K: Clone + Eq + Hash + Send + 'static> ModelHandle<J, K> {
    /// Queue a job on the model; never blocks. The answer arrives through [`Job::finish`]. Keep
    /// the handle until it has: that is what stops an unload from freeing the weights under it.
    ///
    /// # Errors
    ///
    /// [`SubmitError::Busy`] with a retry hint when the job's class is full.
    pub fn submit(&self, s: Submission<J, K>) -> Result<(), SubmitError<J>> {
        self.runner.submit(s)
    }

    /// Remove every queued job that matches `pred`.
    pub fn cancel_where(&self, pred: impl Fn(&J) -> bool) -> Vec<J> {
        self.runner.cancel_where(pred)
    }
}

/// The model registry of one card (module docs). Cheap to clone; clones share the state.
pub struct ModelRegistry<D: DeviceBackend>(Arc<Shared<D>>);

impl<D: DeviceBackend> Clone for ModelRegistry<D> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<D: DeviceBackend> fmt::Debug for ModelRegistry<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelRegistry")
            .field("settings", &self.0.settings)
            .finish_non_exhaustive()
    }
}

impl<D: DeviceBackend> ModelRegistry<D> {
    /// A registry over one card's governor and weight store.
    #[must_use]
    pub fn new(
        dev: Arc<D>,
        gov: Arc<EvictingGovernor>,
        weights: Arc<WeightStore<D>>,
        clock: Arc<dyn Clock>,
        settings: RuntimeSettings,
    ) -> Self {
        Self(Arc::new(Shared {
            dev,
            gov,
            weights,
            clock,
            settings,
            entries: Mutex::default(),
            loading: Mutex::new(()),
        }))
    }

    /// Where a model is, if it was ever loaded.
    #[must_use]
    pub fn state(&self, id: &ModelId) -> Option<ResidencyState> {
        self.0.lock().get(id).map(|e| e.residency.state())
    }

    /// A model's standing, if it was ever loaded.
    #[must_use]
    pub fn status(&self, id: &ModelId) -> Option<ModelStatus> {
        self.0.lock().get(id).map(Entry::status)
    }

    /// The standing of every model the registry has seen, in name order.
    #[must_use]
    pub fn statuses(&self) -> Vec<(ModelId, ModelStatus)> {
        self.0
            .lock()
            .iter()
            .map(|(id, entry)| (id.clone(), entry.status()))
            .collect()
    }

    /// Load a model: read and verify its weights, start its runner
    /// and run one warm-up batch per preferred size. The model serves calls only when this
    /// returns.
    ///
    /// # Errors
    ///
    /// [`RegistryError::State`] when the model is not absent or unloaded;
    /// [`RegistryError::Batcher`]; [`RegistryError::Load`] naming why (a refused lease with the
    /// budget arithmetic, a hash mismatch naming both digests, a failed warm-up). A failed load
    /// leaves the model as it was.
    pub fn load<B: ModelBuilder<D>>(
        &self,
        id: &ModelId,
        builder: B,
        cfg: BatcherConfig,
    ) -> Result<(), RegistryError> {
        let core = BatcherCore::new(cfg.clone()).map_err(|source| RegistryError::Batcher {
            model: id.clone(),
            source,
        })?;
        let residency = {
            let mut entries = self.0.lock();
            let entry = entries.entry(id.clone()).or_insert_with(|| Entry {
                residency: Residency::new(),
                live: None,
                reason: None,
            });
            entry.residency.clone()
        };
        residency
            .begin_load()
            .map_err(|source| RegistryError::State {
                model: id.clone(),
                source,
            })?;
        let started = {
            let _turn = self
                .0
                .loading
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let before = (self.0.gov.device_used(), self.0.gov.beside_shown());
            let started = self.start(id, builder, &cfg, core);
            // Ready or failed, the load's allocations are made (or handed back): the device's free
            // memory shows them from here, so the governor stops counting its workspace leases
            // a second time.
            self.0.gov.settle(id);
            started.map(|live| self.true_up(id, live, before))
        };
        match started {
            Ok(live) => {
                if let Some(entry) = self.0.lock().get_mut(id) {
                    entry.live = Some(live);
                    entry.reason = None;
                }
                // `begin_load` succeeded above and nothing else moves a loading model.
                residency
                    .finish_load()
                    .map_err(|source| RegistryError::State {
                        model: id.clone(),
                        source,
                    })?;
                self.0.gov.events().model_loaded(id, true);
                Ok(())
            }
            Err(source) => {
                if let Some(entry) = self.0.lock().get_mut(id) {
                    entry.reason = Some(source.to_string());
                }
                residency
                    .fail_load()
                    .map_err(|source| RegistryError::State {
                        model: id.clone(),
                        source,
                    })?;
                Err(source)
            }
        }
    }

    /// Put on the books what the load of `id` holds on the card beyond its leases: the device's
    /// growth since `before` (loads take turns, so it is this load's, plus whatever else the card did
    /// meanwhile, which errs on the side of refusing) less the model's leases, and less what another
    /// process's booked memory may have added to that growth, which is on the ledger already. Without it the
    /// execution contexts and graphs a load makes stay off the books, and the budget admits a load
    /// the card cannot hold (RR12). A device that cannot be read leaves the books as they are; the
    /// next lease's device check still reads the card.
    fn true_up(
        &self,
        id: &ModelId,
        mut live: Live,
        (before, beside_shown): (Result<u64, VramError>, u64),
    ) -> Live {
        let gov = &self.0.gov;
        match (before, gov.device_used()) {
            (Ok(before), Ok(after)) => {
                let unnamed = after
                    .saturating_sub(before)
                    .saturating_sub(gov.leased_to(id))
                    .saturating_sub(gov.beside_granted().saturating_sub(beside_shown));
                if unnamed > 0 {
                    tracing::info!(
                        model = %id, bytes = unnamed,
                        "the load holds memory beyond its leases; it is on the ledger until the model unloads"
                    );
                    live.unnamed = Some(gov.adopt(id, unnamed));
                }
            }
            (Err(e), _) | (_, Err(e)) => {
                tracing::warn!(model = %id, "the card's memory could not be read around the load: {e}");
            }
        }
        live
    }

    fn start<B: ModelBuilder<D>>(
        &self,
        id: &ModelId,
        builder: B,
        cfg: &BatcherConfig,
        core: BatcherCore<<B::Model as Model<D>>::Job, <B::Model as Model<D>>::Key>,
    ) -> Result<Live, RegistryError> {
        let shared = &self.0;
        let fail = |source: LoadError| RegistryError::Load {
            model: id.clone(),
            source: Box::new(source),
        };
        let sizes = batch_sizes(cfg);
        let model = builder
            .build(&LoadContext {
                id,
                weights: &shared.weights,
                device: &shared.dev,
            })
            .map_err(fail)?;
        let mut unit = UnitRunner::new(model, shared.gov.class_cap(id), id.clone());
        let setup = move || {
            for size in sizes {
                unit.warm_up(size).map_err(|fault| LoadError::WarmUp {
                    batch_size: size,
                    fault,
                })?;
            }
            Ok(unit)
        };
        let runner = ModelRunner::spawn(
            id.clone(),
            core,
            Arc::clone(&shared.clock),
            shared.settings.setup_timeout,
            setup,
        )
        .map_err(|e| match e {
            RunnerError::Setup { source, .. } => fail(*source),
            other => RegistryError::Runner(other),
        })?;
        let handle: Arc<dyn Any + Send + Sync> = Arc::new(runner.handle());
        Ok(Live {
            runner: Box::new(runner),
            handle,
            unnamed: None,
        })
    }

    /// A handle for one call on a ready model.
    ///
    /// # Errors
    ///
    /// [`RegistryError::Unknown`]; [`RegistryError::State`] while the model is loading, draining
    /// or gone (fail closed); [`RegistryError::WrongTypes`].
    pub fn acquire<J: Job, K: Clone + Eq + Hash + Send + 'static>(
        &self,
        id: &ModelId,
    ) -> Result<ModelHandle<J, K>, RegistryError> {
        let entries = self.0.lock();
        let entry = entries
            .get(id)
            .ok_or_else(|| RegistryError::Unknown(id.clone()))?;
        let lease = entry
            .residency
            .acquire()
            .map_err(|source| RegistryError::State {
                model: id.clone(),
                source,
            })?;
        let runner = entry
            .live
            .as_ref()
            .and_then(|live| live.handle.downcast_ref::<RunnerHandle<J, K>>())
            .cloned()
            .ok_or_else(|| RegistryError::WrongTypes(id.clone()))?;
        Ok(ModelHandle {
            runner,
            _lease: lease,
        })
    }

    /// Start an unload: the model turns to draining, so no new call gets a handle, and the
    /// existing handles have `grace` to finish. Follow with [`Self::complete_unload`].
    ///
    /// # Errors
    ///
    /// [`RegistryError::Unknown`]; [`RegistryError::State`] unless the model is ready.
    pub fn begin_unload(&self, id: &ModelId, grace: Duration) -> Result<(), RegistryError> {
        let residency = self.residency(id)?;
        residency
            .begin_unload(self.0.clock.now(), grace)
            .map_err(|source| RegistryError::State {
                model: id.clone(),
                source,
            })
    }

    /// Finish an unload once no call holds the model: stop its runner, free its weights and
    /// hand its leases back to the governor.
    ///
    /// # Errors
    ///
    /// [`RegistryError::StillLeased`] when the grace period ran out with calls still holding the
    /// model (nothing is forced: the unload is given up and the model is ready again);
    /// [`RegistryError::Runner`] when the runner did not stop in time; [`RegistryError::State`]
    /// unless the model is draining.
    pub fn complete_unload(&self, id: &ModelId) -> Result<Unload, RegistryError> {
        let residency = self.residency(id)?;
        let drain = residency
            .advance_unload(self.0.clock.now())
            .map_err(|source| RegistryError::State {
                model: id.clone(),
                source,
            })?;
        match drain {
            DrainStatus::Waiting { leases, .. } => return Ok(Unload::Waiting { leases }),
            DrainStatus::TimedOut { leases } => {
                return Err(RegistryError::StillLeased {
                    model: id.clone(),
                    leases,
                });
            }
            DrainStatus::Drained => {}
        }
        let live = self
            .0
            .lock()
            .get_mut(id)
            .and_then(|e| e.live.take())
            .ok_or_else(|| RegistryError::Unknown(id.clone()))?;
        let Live {
            runner,
            handle,
            unnamed,
        } = live;
        drop(handle);
        // The thread owns the model: it frees the weights when it exits.
        runner.shutdown(self.0.settings.shutdown_timeout)?;
        // and with it what the load held beyond its leases
        drop(unnamed);
        residency
            .finish_unload()
            .map_err(|source| RegistryError::State {
                model: id.clone(),
                source,
            })?;
        self.0.gov.events().model_loaded(id, false);
        Ok(Unload::Done)
    }

    /// Begin an unload and wait for it: polls every few milliseconds until the calls end or the
    /// grace period runs out.
    ///
    /// # Errors
    ///
    /// As [`Self::begin_unload`] and [`Self::complete_unload`].
    pub fn unload(&self, id: &ModelId, grace: Duration) -> Result<(), RegistryError> {
        self.begin_unload(id, grace)?;
        while self.complete_unload(id)? != Unload::Done {
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }

    fn residency(&self, id: &ModelId) -> Result<Residency, RegistryError> {
        self.0
            .lock()
            .get(id)
            .map(|e| e.residency.clone())
            .ok_or_else(|| RegistryError::Unknown(id.clone()))
    }
}

/// The batch sizes a model is sized and warmed for: every preferred size and the maximum.
fn batch_sizes(cfg: &BatcherConfig) -> Vec<u32> {
    let mut sizes = cfg.preferred_batch_sizes.clone();
    sizes.push(cfg.max_batch);
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}
