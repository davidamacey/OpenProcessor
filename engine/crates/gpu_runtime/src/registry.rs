// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/registry.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the registry never evicts by itself, so the eviction policy, minimum residency, load order
// and wait answers are gone (the policy is the caller's: preload, on demand and idle unload are
// Python's and arrive as load and unload calls); a model's state is `gpu_sched`'s residency machine
// with leased calls and a bounded drain; the runner thread, the scratch arena and the weight store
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
//!   stops the runner and frees the weights. A drain that outlasts its grace is reported, never
//!   forced. This removes the unload race of a repository that unloads under a running request.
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

use crate::arena::ScratchArena;
use crate::device::DeviceBackend;
use crate::governor::{EvictingGovernor, ModelId};
use crate::model::{Job, LoadContext, LoadError, Model, ModelBuilder};
use crate::residency::ModelStatus;
use crate::runner::{ModelRunner, RunnerError, RunnerHandle, SubmitError};
use crate::unit::UnitRunner;
use crate::weights::WeightStore;

/// The registry's time limits; every wait in the runtime is bounded by one of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeSettings {
    /// How long a unit waits for a scratch slot before its jobs get `ScratchBusy`.
    pub slot_wait: Duration,
    /// How long a load waits for the slots to come back before it grows the arena.
    pub resize_wait: Duration,
    /// How long a runner's setup (the warm-up batches) may take.
    pub setup_timeout: Duration,
    /// How long an unload waits for the runner thread to stop.
    pub shutdown_timeout: Duration,
}

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            slot_wait: Duration::from_secs(5),
            resize_wait: Duration::from_secs(10),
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
    /// Calls still hold the model after its grace period; it stays draining.
    #[error("model {model} is still held by {leases} call(s) after its grace period")]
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
    /// The model is unloaded; its weights and scratch lease are back with the governor.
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
}

struct Shared<D: DeviceBackend> {
    dev: Arc<D>,
    gov: Arc<EvictingGovernor>,
    weights: Arc<WeightStore<D>>,
    arena: ScratchArena<D>,
    clock: Arc<dyn Clock>,
    settings: RuntimeSettings,
    entries: Mutex<BTreeMap<ModelId, Entry>>,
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
    /// A registry over one card's governor, weight store and scratch arena.
    #[must_use]
    pub fn new(
        dev: Arc<D>,
        gov: Arc<EvictingGovernor>,
        weights: Arc<WeightStore<D>>,
        arena: ScratchArena<D>,
        clock: Arc<dyn Clock>,
        settings: RuntimeSettings,
    ) -> Self {
        Self(Arc::new(Shared {
            dev,
            gov,
            weights,
            arena,
            clock,
            settings,
            entries: Mutex::default(),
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

    /// Load a model: size the scratch arena for it, read and verify its weights, start its runner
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
        match self.start(id, builder, &cfg, core) {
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
        let mut scratch = 0;
        for &size in &sizes {
            scratch = scratch.max(builder.scratch_bytes(size).map_err(|e| fail(e.into()))?);
        }
        shared
            .arena
            .ensure(scratch, shared.settings.resize_wait)
            .map_err(|e| fail(e.into()))?;
        let model = builder
            .build(&LoadContext {
                id,
                weights: &shared.weights,
                device: &shared.dev,
            })
            .map_err(fail)?;
        let mut unit = UnitRunner {
            model,
            arena: shared.arena.clone(),
            cap: shared.gov.class_cap(id),
            slot_wait: shared.settings.slot_wait,
            id: id.clone(),
        };
        let setup = move || {
            for size in sizes {
                unit.warm_up(size).map_err(|fault| LoadError::WarmUp {
                    batch_size: size,
                    fault,
                })?;
            }
            Ok(move |batch| unit.run_batch(batch))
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
    /// model (it stays draining, nothing is forced); [`RegistryError::Runner`] when the runner did
    /// not stop in time; [`RegistryError::State`] unless the model is draining.
    pub fn complete_unload(&self, id: &ModelId) -> Result<Unload, RegistryError> {
        let residency = self.residency(id)?;
        match residency.drain_status(self.0.clock.now()) {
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
        let Live { runner, handle } = live;
        drop(handle);
        // The thread owns the model: it frees the weights when it exits.
        runner.shutdown(self.0.settings.shutdown_timeout)?;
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
