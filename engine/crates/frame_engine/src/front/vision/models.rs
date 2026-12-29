//! The models of a call: what a name stands for, and a model that is loaded when it is first asked
//! for. Every file is read off the async workers.

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::labels::{Labels, LabelsError, model_ref};
use super::tasks::Miss;
use crate::repository::{ModelRepository, RepositoryError};
use crate::wire::contract::TensorModel;

/// The longest a call waits for a model that is loaded on demand.
const LOAD_WAIT: Duration = Duration::from_secs(10);
/// What is left of a deadline for the answer: enough that on a busy host the caller reads "the model is
/// loading" and not its own deadline.
const LOAD_MARGIN: Duration = Duration::from_millis(100);
/// How often a call looks at a load another call began.
const LOAD_LOOK: Duration = Duration::from_millis(25);
/// The hint of a call that gave up on a load: a load goes on without it.
const LOAD_RETRY: Duration = Duration::from_secs(5);
/// The picture input of every model the plan names.
const IMAGES: &str = "images";
/// The sides a plan may give a detector.
const SIDES: std::ops::RangeInclusive<i64> = 32..=4096;

/// What a task needs of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    Detector,
    Pose,
    Classifier,
    /// A model with no class names: an encoder, a face model.
    Plain,
}

impl Kind {
    /// The task a manifest of this kind names; `None` for one that is not asked.
    pub(super) const fn task(self) -> Option<&'static str> {
        match self {
            Self::Detector => Some("detect"),
            Self::Pose => Some("pose"),
            Self::Classifier => Some("classify"),
            Self::Plain => None,
        }
    }
}

/// A model that is installed.
#[derive(Debug, Clone)]
pub(super) struct Facts {
    pub(super) model: pb::ModelRef,
    /// The class names, of every kind but [`Kind::Plain`].
    pub(super) labels: Option<Arc<Labels>>,
    table: Option<Arc<TensorModel>>,
}

impl Facts {
    /// The side of the model's square input; `free` for one that takes any.
    pub(super) fn side(&self, free: u32) -> u32 {
        self.table
            .iter()
            .flat_map(|table| &table.inputs)
            .find(|input| input.name == IMAGES)
            .and_then(|input| input.shape.iter().rev().nth(1).copied())
            .filter(|side| SIDES.contains(side))
            .and_then(|side| u32::try_from(side).ok())
            .unwrap_or(free)
    }

    /// The names of the first input and the first output of a model that is called as tensors;
    /// `None` when its configuration names none.
    pub(super) fn tensors(&self) -> Option<(&str, &str)> {
        let table = self.table.as_ref()?;
        Some((&table.inputs.first()?.name, &table.outputs.first()?.name))
    }

    /// `batch` under the most rows one call of the model takes.
    pub(super) fn batch(&self, batch: u32) -> u32 {
        let most = self
            .table
            .as_ref()
            .and_then(|table| u32::try_from(table.max_batch_size).ok());
        batch.min(most.unwrap_or(batch)).max(1)
    }
}

/// Why a name stands for no model a task can use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NoModel {
    /// No such model, or one that does something else.
    Unknown,
    /// The repository lists the model and holds no weights of it.
    NotInstalled,
}

/// Every model asked for, by name and kind.
pub(super) type Found = HashMap<(String, Kind), Result<Facts, NoModel>>;

/// Looks up `asked`: the tensor tables in the repository's memory where it holds them, then every
/// manifest and class name file in one job off the async workers.
pub(super) async fn find(
    root: Option<&PathBuf>,
    repository: Option<&Arc<dyn ModelRepository>>,
    asked: Vec<(String, Kind)>,
) -> Found {
    let (Some(root), Some(repository)) = (root, repository) else {
        let unknown = |name| (name, Err(NoModel::Unknown));
        return asked.into_iter().map(unknown).collect();
    };
    let mut listed = Vec::with_capacity(asked.len());
    for (name, kind) in asked {
        let table = match repository.tensor_model(&name).await {
            Ok(Some(table)) => Ok(Some(table)),
            // listed, with a configuration that names no picture input the engine can read
            Err(RepositoryError::Invalid(_)) => Ok(None),
            Ok(None) | Err(RepositoryError::NotFound(_)) => Err(NoModel::Unknown),
            Err(_) => Err(NoModel::NotInstalled),
        };
        listed.push(((name, kind), table));
    }
    let root = root.clone();
    let read = move || {
        listed
            .into_iter()
            .map(|((name, kind), table)| {
                let facts = table.and_then(|table| facts(&root, &name, kind, table));
                ((name, kind), facts)
            })
            .collect()
    };
    match tokio::task::spawn_blocking(read).await {
        Ok(found) => found,
        Err(e) => {
            tracing::error!("the model names could not be read: {e}");
            Found::new()
        }
    }
}

fn facts(
    root: &std::path::Path,
    name: &str,
    kind: Kind,
    table: Option<Arc<TensorModel>>,
) -> Result<Facts, NoModel> {
    let Some(task) = kind.task() else {
        let model = model_ref(root, name).map_err(|_| NoModel::NotInstalled)?;
        return Ok(Facts {
            model,
            labels: None,
            table,
        });
    };
    match Labels::of(root, name) {
        Ok(labels) if labels.task() == task => Ok(Facts {
            model: labels.model_ref(),
            labels: Some(labels),
            table,
        }),
        Err(LabelsError::Folder(_)) => Err(NoModel::NotInstalled),
        Ok(_) | Err(_) => Err(NoModel::Unknown),
    }
}

/// When a call that starts to wait for its models now stops waiting: early enough before its
/// `deadline` to say so.
pub(super) fn wait_until(deadline: Instant) -> Instant {
    let last = deadline.checked_sub(LOAD_MARGIN).unwrap_or(deadline);
    last.min(Instant::now() + LOAD_WAIT)
}

/// Waits until every one of `models` answers calls, loading those nobody has, all at once: a model that
/// takes its whole wait costs no other its own. The models that do not answer, and how a task that needs
/// one is answered.
pub(super) async fn ready(
    repository: Option<&Arc<dyn ModelRepository>>,
    models: BTreeSet<String>,
    until: Instant,
) -> Vec<(String, Miss)> {
    let Some(repository) = repository else {
        let absent = |model| (model, Miss::Disabled(Reason::ModelNotInstalled));
        return models.into_iter().map(absent).collect();
    };
    let mut loads = JoinSet::new();
    for model in models {
        if !repository.is_ready(&model) {
            let repository = Arc::clone(repository);
            loads.spawn(async move {
                let late = Miss::Failed(Reason::ModelLoading, Some(LOAD_RETRY));
                let loaded = tokio::time::timeout_at(until, load(&*repository, &model)).await;
                let miss = loaded.unwrap_or(Err(late)).err()?;
                Some((model, miss))
            });
        }
    }
    // a caller that goes away drops the set, which ends its tasks
    loads.join_all().await.into_iter().flatten().collect()
}

/// Loads `model`, or waits for the load of another call.
async fn load(repository: &dyn ModelRepository, model: &str) -> Result<(), Miss> {
    loop {
        match repository.load(model).await {
            Ok(()) => return Ok(()),
            // loaded or loading for another call, or on its way out
            Err(RepositoryError::FailedPrecondition(_)) => {
                tokio::time::sleep(LOAD_LOOK).await;
                if repository.is_ready(model) {
                    return Ok(());
                }
            }
            Err(e) => {
                tracing::warn!("{model} did not load on demand: {e}");
                return Err(refused(&e));
            }
        }
    }
}

/// What a refused load means to a caller.
fn refused(e: &RepositoryError) -> Miss {
    match e {
        RepositoryError::OverBudget(_) => Miss::Failed(Reason::MemoryBudget, Some(LOAD_RETRY)),
        RepositoryError::NotFound(_)
        | RepositoryError::Invalid(_)
        | RepositoryError::NotNative(_) => Miss::Disabled(Reason::ModelNotInstalled),
        RepositoryError::FailedPrecondition(_) | RepositoryError::Internal(_) => {
            Miss::Failed(Reason::ModelError, None)
        }
    }
}
