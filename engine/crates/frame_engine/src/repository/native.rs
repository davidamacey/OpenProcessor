//! [`NativeRepository`]: the repository calls over the in-process model registry (plan 6.3, 6.4).
//!
//! The repository directory holds `<name>/config.pbtxt` and `<name>/<version>/...`. A model is on
//! the card only after an explicit load; the engine never loads or evicts on its own (preload, on
//! demand and idle unload are Python's policy and arrive as these calls). Everything that reads
//! files or waits for a drain runs on the blocking pool.
//!
//! The families are the caller's: [`Families`] turns a validated config into the family's
//! [`gpu_runtime::ModelBuilder`] and loads it into the registry, because the builders are generic
//! over the job type and the repository must not be.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, SystemTime};

use gpu_runtime::{DeviceBackend, LoadError, ModelId, ModelRegistry, RegistryError, WeightError};
use gpu_sched::{BatcherConfig, ResidencyState};

use super::config::{self, ServingConfig};
use super::service::{IndexEntry, ModelRepository, RepositoryError};
use super::statistics;
use crate::models::config::valid_name;
use crate::models::metrics::ModelMetrics;
use crate::proto::{ModelConfig, ModelStatistics};
use crate::wire::contract::TensorModel;

/// The largest `config.pbtxt` the engine reads.
const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// What a family needs to load one model.
#[derive(Debug)]
pub struct LoadRequest<'a> {
    /// The model's repository name.
    pub name: &'a str,
    /// The version directory to load: `<repository>/<name>/<version>`.
    pub version_dir: &'a Path,
    /// The parsed config.
    pub config: &'a ServingConfig,
    /// The batcher the config describes.
    pub batcher: BatcherConfig,
}

/// Why a [`Families`] could not load.
#[derive(Debug)]
pub enum FamilyError {
    /// No family serves this model's architecture.
    NotNative,
    /// The registry refused or failed the load.
    Registry(RegistryError),
}

/// What holds card memory beside the repository's models and can give it back, asked when the ledger
/// refuses a load.
pub trait GiveBack: Send + Sync {
    /// Asks for the memory and says whether some came back. Blocks, for a bounded time: it is called on
    /// a blocking thread.
    fn give_back(&self) -> bool;
}

/// The families of the native runtime: given a request, build the family's model and load it into
/// `registry` (`registry.load(&ModelId::new(request.name), builder, request.batcher)`).
pub trait Families<D: DeviceBackend>: Send + Sync + 'static {
    /// Load the model, or say that no family serves it.
    ///
    /// # Errors
    ///
    /// [`FamilyError::NotNative`] for a model no family claims; [`FamilyError::Registry`] for a
    /// refused or failed load.
    fn load(
        &self,
        registry: &ModelRegistry<D>,
        request: LoadRequest<'_>,
    ) -> Result<(), FamilyError>;
}

/// The repository over one card's registry. Cheap to clone; clones share the registry.
pub struct NativeRepository<D: DeviceBackend>(Arc<Inner<D>>);

struct Inner<D: DeviceBackend> {
    dir: PathBuf,
    registry: ModelRegistry<D>,
    families: Arc<dyn Families<D>>,
    metrics: ModelMetrics,
    unload_grace: Duration,
    /// The tensor table of each loaded model, from the config it was loaded with, so a tensor call
    /// reads no file and a rewritten `config.pbtxt` changes nothing until the model is loaded again.
    tables: RwLock<BTreeMap<String, Arc<TensorModel>>>,
    beside: OnceLock<Arc<dyn GiveBack>>,
}

impl<D: DeviceBackend> NativeRepository<D> {
    /// The repository at `dir`, loading through `families` into `registry`. An unload waits at most
    /// `unload_grace` for the calls that hold the model.
    pub fn new(
        dir: PathBuf,
        registry: ModelRegistry<D>,
        families: Arc<dyn Families<D>>,
        metrics: ModelMetrics,
        unload_grace: Duration,
    ) -> Self {
        Self(Arc::new(Inner {
            dir,
            registry,
            families,
            metrics,
            unload_grace,
            tables: RwLock::new(BTreeMap::new()),
            beside: OnceLock::new(),
        }))
    }

    /// From now on a load the ledger refuses asks `holder` for its memory, once, and where some came
    /// back is tried once more. The first holder stays.
    pub fn beside(&self, holder: Arc<dyn GiveBack>) {
        // one card has one holder: a second is not expected and not taken
        let _ = self.0.beside.set(holder);
    }
}

/// Why a model of the start list did not load.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("preload {model}: {reason}")]
pub struct PreloadError {
    /// The model that was refused.
    pub model: String,
    /// The repository's refusal, with the ledger's arithmetic when it was over budget.
    pub reason: RepositoryError,
}

impl<D> NativeRepository<D>
where
    D: DeviceBackend,
    D::Buffer: Sync,
{
    /// Load `names` in order before the engine serves, as an explicit `RepositoryModelLoad` of
    /// each would. The documented preload of explicit model control differs in one way: it
    /// marks a model that fails `UNAVAILABLE` and goes on
    /// (<https://github.com/triton-inference-server/server/blob/r26.11/docs/user_guide/model_management.md>),
    /// where an engine that was told to hold these models and cannot refuses the start. The models
    /// already loaded are unloaded before the refusal returns ([`Self::unload_on_error`]): the
    /// process ends with the failed start, and a model thread still dropping its TensorRT engine
    /// then races the library's exit teardown.
    ///
    /// # Errors
    ///
    /// [`PreloadError`] for the first model that is unknown, no native family's, invalid or over the
    /// ledger.
    pub fn preload(&self, names: &[String]) -> Result<(), PreloadError> {
        self.unload_on_error(names.iter().try_for_each(|name| {
            self.0.load_blocking(name).map_err(|reason| PreloadError {
                model: name.clone(),
                reason,
            })
        }))
    }

    /// `step` as it is when it succeeded. When it failed, every model the registry has seen is
    /// unloaded and its thread ended first, so the start that refuses leaves no model thread to
    /// outlive it. Blocks on a failure: call it on a blocking thread.
    ///
    /// # Errors
    ///
    /// The error of `step`, unchanged.
    pub fn unload_on_error<T, E>(&self, step: Result<T, E>) -> Result<T, E> {
        if step.is_err() {
            for (model, why) in self.unload_all() {
                tracing::warn!(%model, "the model did not unload after the failed start: {why}");
            }
        }
        step
    }

    /// Unload every model the registry has seen and wait for each model's thread to end. A model's
    /// executor, and with it a TensorRT engine and its contexts, is dropped on that thread; a
    /// process that ends while the thread is still destroying them races the library's own exit
    /// teardown and can crash inside it (the engine's start test did, in some runs). Blocks: call
    /// it on a blocking thread. Returns each model that did not unload, with why.
    pub fn unload_all(&self) -> Vec<(String, RepositoryError)> {
        self.0
            .registry
            .statuses()
            .into_iter()
            .filter_map(|(id, _)| {
                let name = id.as_str().to_owned();
                self.0.unload_blocking(&name).err().map(|e| (name, e))
            })
            .collect()
    }
}

impl<D: DeviceBackend> Clone for NativeRepository<D> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<D: DeviceBackend> Inner<D> {
    fn model_dir(&self, name: &str) -> Result<PathBuf, RepositoryError> {
        if !valid_name(name) {
            return Err(RepositoryError::NotFound(format!("unknown model {name:?}")));
        }
        let dir = self.dir.join(name);
        if dir.join("config.pbtxt").is_file() {
            Ok(dir)
        } else {
            Err(RepositoryError::NotFound(format!(
                "unknown model {name:?}: the repository has no {name}/config.pbtxt"
            )))
        }
    }

    fn load_blocking(&self, name: &str) -> Result<(), RepositoryError> {
        let dir = self.model_dir(name)?;
        let parsed = read_config(&dir, name)?;
        let batcher = parsed
            .batcher()
            .map_err(|e| RepositoryError::Invalid(format!("{name}: {e}")))?;
        let version = versions(&dir).last().copied().ok_or_else(|| {
            RepositoryError::Invalid(format!("{name}: no version directory beside config.pbtxt"))
        })?;
        let version_dir = dir.join(version.to_string());
        let id = ModelId::new(name);
        if matches!(
            self.registry.state(&id),
            Some(ResidencyState::Ready | ResidencyState::Loading | ResidencyState::Draining)
        ) {
            return Err(RepositoryError::FailedPrecondition(format!(
                "{name} is loaded; unload it first, then load it again"
            )));
        }
        let load = || {
            let request = LoadRequest {
                name,
                version_dir: &version_dir,
                config: &parsed,
                batcher: batcher.clone(),
            };
            self.families.load(&self.registry, request)
        };
        let mut loaded = load();
        // no lock is held here: whatever the holder waits for, every served call goes on
        if matches!(&loaded, Err(FamilyError::Registry(RegistryError::Load { source, .. })) if over_budget(source))
            && self.beside.get().is_some_and(|holder| holder.give_back())
        {
            loaded = load();
        }
        match loaded {
            Ok(()) => {
                // a model just loaded is not an idle one
                self.metrics.used(name, SystemTime::now());
                // a config with no tensor table (no input, a string tensor) loads and is simply not
                // callable as a tensor model
                if let Ok(table) = parsed.tensor_model() {
                    self.tables_mut().insert(name.to_owned(), Arc::new(table));
                }
                Ok(())
            }
            Err(FamilyError::NotNative) => Err(RepositoryError::NotNative(format!(
                "no native family serves {name}"
            ))),
            Err(FamilyError::Registry(e)) => Err(registry_refusal(name, &e)),
        }
    }

    fn tables_mut(&self) -> std::sync::RwLockWriteGuard<'_, BTreeMap<String, Arc<TensorModel>>> {
        self.tables
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn unload_blocking(&self, name: &str) -> Result<(), RepositoryError> {
        let id = ModelId::new(name);
        match self.registry.state(&id) {
            None | Some(ResidencyState::Absent | ResidencyState::Unloaded) => {
                self.tables_mut().remove(name);
                Ok(())
            }
            Some(ResidencyState::Loading) => Err(RepositoryError::FailedPrecondition(format!(
                "{name} is loading; unload it when it is ready"
            ))),
            Some(ResidencyState::Draining) => self.finish_unload(&id),
            Some(ResidencyState::Ready) => {
                self.registry
                    .begin_unload(&id, self.unload_grace)
                    .map_err(|e| registry_refusal(name, &e))?;
                self.finish_unload(&id)
            }
        }
    }

    fn finish_unload(&self, id: &ModelId) -> Result<(), RepositoryError> {
        loop {
            match self.registry.complete_unload(id) {
                Ok(gpu_runtime::Unload::Done) => {
                    self.tables_mut().remove(id.as_str());
                    return Ok(());
                }
                Ok(gpu_runtime::Unload::Waiting { .. }) => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => return Err(registry_refusal(id.as_str(), &e)),
            }
        }
    }

    fn index_blocking(&self, ready_only: bool) -> Result<Vec<IndexEntry>, RepositoryError> {
        let listing = fs::read_dir(&self.dir)
            .map_err(|e| RepositoryError::Internal(format!("{}: {e}", self.dir.display())))?;
        let mut names: Vec<String> = listing
            .flatten()
            .filter(|e| e.path().join("config.pbtxt").is_file())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| valid_name(n))
            .collect();
        names.sort_unstable();
        let mut rows = Vec::new();
        for name in names {
            let status = self.registry.status(&ModelId::new(&name));
            let (state, reason) = describe(status.as_ref());
            if ready_only && state != "READY" {
                continue;
            }
            let versions = versions(&self.dir.join(&name));
            let served = versions.last().copied();
            if versions.is_empty() {
                rows.push(IndexEntry {
                    name,
                    version: String::new(),
                    state,
                    reason,
                });
                continue;
            }
            for v in versions {
                // only the served version is on the card; the others are on disk only
                let (state, reason) = if Some(v) == served {
                    (state, reason.clone())
                } else {
                    ("", String::new())
                };
                if ready_only && state != "READY" {
                    continue;
                }
                rows.push(IndexEntry {
                    name: name.clone(),
                    version: v.to_string(),
                    state,
                    reason,
                });
            }
        }
        Ok(rows)
    }
}

/// The `config.pbtxt` of the model folder `dir`, refused unless it names `name` (a load and the
/// engine list of `op-frame-engine engines` read it the same way).
pub(crate) fn read_config(dir: &Path, name: &str) -> Result<ServingConfig, RepositoryError> {
    let path = dir.join("config.pbtxt");
    let invalid = |why: String| RepositoryError::Invalid(format!("{name}: {why}"));
    let meta = fs::metadata(&path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(invalid(format!(
            "config.pbtxt is {} bytes; at most {MAX_CONFIG_BYTES}",
            meta.len()
        )));
    }
    let text =
        fs::read_to_string(&path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    let parsed = config::parse(&text).map_err(|e| invalid(e.to_string()))?;
    if parsed.name() != name {
        return Err(invalid(format!(
            "config.pbtxt names the model {:?}, not its directory's name",
            parsed.name()
        )));
    }
    Ok(parsed)
}

/// The version directories of a model, ascending (numeric names only).
pub(crate) fn versions(dir: &Path) -> Vec<u64> {
    let mut found: Vec<u64> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().to_str()?.parse().ok())
        .collect();
    found.sort_unstable();
    found
}

/// The index states of explicit model control for a model's standing. A model never asked
/// to load is listed `UNAVAILABLE` with the reason `unloaded`, as one that was unloaded is.
fn describe(status: Option<&gpu_runtime::ModelStatus>) -> (&'static str, String) {
    let unloaded = || ("UNAVAILABLE", "unloaded".to_owned());
    let Some(s) = status else {
        return unloaded();
    };
    let reason = s.reason.clone().unwrap_or_default();
    match s.state {
        ResidencyState::Ready => ("READY", String::new()),
        ResidencyState::Loading => ("LOADING", String::new()),
        ResidencyState::Draining => ("UNLOADING", String::new()),
        ResidencyState::Unloaded => unloaded(),
        ResidencyState::Absent if reason.is_empty() => unloaded(),
        ResidencyState::Absent => ("UNAVAILABLE", reason),
    }
}

/// What a registry refusal means to the caller of the repository.
fn registry_refusal(name: &str, e: &RegistryError) -> RepositoryError {
    let text = format!("{name}: {e}");
    match e {
        RegistryError::Unknown(_) => RepositoryError::NotFound(text),
        RegistryError::State { .. } | RegistryError::StillLeased { .. } => {
            RepositoryError::FailedPrecondition(text)
        }
        RegistryError::Load { source, .. } if over_budget(source) => {
            RepositoryError::OverBudget(text)
        }
        RegistryError::Batcher { .. } | RegistryError::WrongTypes(_) => {
            RepositoryError::Invalid(text)
        }
        _ => RepositoryError::Internal(text),
    }
}

/// Whether a failed load was the governor's refusal.
fn over_budget(e: &LoadError) -> bool {
    matches!(
        e,
        LoadError::Vram(_) | LoadError::Weights(WeightError::Vram { .. })
    )
}

#[tonic::async_trait]
impl<D> ModelRepository for NativeRepository<D>
where
    D: DeviceBackend,
    D::Buffer: Sync,
{
    async fn index(&self, ready_only: bool) -> Result<Vec<IndexEntry>, RepositoryError> {
        let this = Arc::clone(&self.0);
        blocking(move || this.index_blocking(ready_only)).await
    }

    async fn load(&self, name: &str) -> Result<(), RepositoryError> {
        let (this, name) = (Arc::clone(&self.0), name.to_owned());
        blocking(move || this.load_blocking(&name)).await
    }

    async fn unload(&self, name: &str) -> Result<(), RepositoryError> {
        let (this, name) = (Arc::clone(&self.0), name.to_owned());
        blocking(move || this.unload_blocking(&name)).await
    }

    async fn config(&self, name: &str, version: &str) -> Result<ModelConfig, RepositoryError> {
        let (this, name, version) = (Arc::clone(&self.0), name.to_owned(), version.to_owned());
        blocking(move || {
            let dir = this.model_dir(&name)?;
            if !version.is_empty() && !versions(&dir).iter().any(|v| v.to_string() == version) {
                return Err(RepositoryError::NotFound(format!(
                    "{name}: no version {version:?}"
                )));
            }
            Ok(read_config(&dir, &name)?.proto().clone())
        })
        .await
    }

    async fn statistics(&self, name: &str) -> Result<Vec<ModelStatistics>, RepositoryError> {
        let (this, name) = (Arc::clone(&self.0), name.to_owned());
        blocking(move || {
            let names: Vec<String> = if name.is_empty() {
                this.registry
                    .statuses()
                    .into_iter()
                    .map(|(id, _)| id.as_str().to_owned())
                    .collect()
            } else {
                this.model_dir(&name)?;
                vec![name]
            };
            Ok(names
                .iter()
                .map(|n| {
                    let version = versions(&this.dir.join(n))
                        .last()
                        .map_or_else(String::new, ToString::to_string);
                    statistics::of(&this.metrics, n, &version)
                })
                .collect())
        })
        .await
    }

    async fn tensor_model(&self, name: &str) -> Result<Option<Arc<TensorModel>>, RepositoryError> {
        let held = self
            .0
            .tables
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
            .cloned();
        if held.is_some() {
            return Ok(held);
        }
        let (this, name) = (Arc::clone(&self.0), name.to_owned());
        blocking(move || {
            let Ok(dir) = this.model_dir(&name) else {
                return Ok(None);
            };
            let table = read_config(&dir, &name)?
                .tensor_model()
                .map_err(|e| RepositoryError::Invalid(format!("{name}: {e}")))?;
            Ok(Some(Arc::new(table)))
        })
        .await
    }

    fn is_ready(&self, name: &str) -> bool {
        self.0.registry.state(&ModelId::new(name)) == Some(ResidencyState::Ready)
    }
}

async fn blocking<T: Send + 'static>(
    job: impl FnOnce() -> Result<T, RepositoryError> + Send + 'static,
) -> Result<T, RepositoryError> {
    tokio::task::spawn_blocking(job)
        .await
        .map_err(|e| RepositoryError::Internal(format!("the repository job failed: {e}")))?
}
