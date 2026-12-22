//! What the front's repository calls ask of the engine (plan 6.4): the index, explicit load and
//! unload, the model's config and its statistics subset. [`ModelRepository`] is the seam; the
//! front holds one and knows nothing of the card, and [`super::NativeRepository`] is the
//! implementation over the model registry.
//!
//! The semantics are the documented explicit model control
//! (<https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md>):
//! nothing loads unless asked; a loaded model is unloaded before it is loaded again; an unload of
//! a model that is not loaded is accepted (the Python callers send it before every reload).

use std::sync::Arc;

use tonic::Status;

use crate::proto::{ModelConfig, ModelStatistics};
use crate::wire::contract::TensorModel;

/// One row of the repository index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexEntry {
    /// The model's name.
    pub name: String,
    /// The version directory this row is about; empty for a model with none.
    pub version: String,
    /// `READY`, `LOADING`, `UNLOADING` or `UNAVAILABLE` (a model never asked to load is
    /// `UNAVAILABLE` with the reason `unloaded`, as in the documented explicit mode); empty only for a
    /// version that is on disk and not the one served.
    pub state: &'static str,
    /// Why the model is in that state, when the engine knows.
    pub reason: String,
}

/// Why a repository call was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RepositoryError {
    /// No such model, or no such version of it.
    #[error("{0}")]
    NotFound(String),
    /// The model's `config.pbtxt` or its files were refused.
    #[error("{0}")]
    Invalid(String),
    /// The model is not in a state that allows the call (loaded already, still held by calls).
    #[error("{0}")]
    FailedPrecondition(String),
    /// The load does not fit the card's ledger; the text carries the arithmetic.
    #[error("{0}")]
    OverBudget(String),
    /// No family of the native runtime serves this model.
    #[error("{0}")]
    NotNative(String),
    /// Anything else.
    #[error("{0}")]
    Internal(String),
}

impl From<RepositoryError> for Status {
    fn from(e: RepositoryError) -> Self {
        let text = e.to_string();
        match e {
            RepositoryError::NotFound(_) => Self::not_found(text),
            RepositoryError::Invalid(_) => Self::invalid_argument(text),
            RepositoryError::FailedPrecondition(_) => Self::failed_precondition(text),
            RepositoryError::OverBudget(_) => Self::resource_exhausted(text),
            RepositoryError::NotNative(_) => Self::unimplemented(text),
            RepositoryError::Internal(_) => Self::internal(text),
        }
    }
}

/// The model repository the front answers `RepositoryIndex`, `RepositoryModelLoad`,
/// `RepositoryModelUnload`, `ModelConfig`, `ModelStatistics` and the readiness of a tensor model
/// from.
#[tonic::async_trait]
pub trait ModelRepository: Send + Sync + 'static {
    /// Every model in the repository, one row per version; `ready_only` keeps the ready ones.
    async fn index(&self, ready_only: bool) -> Result<Vec<IndexEntry>, RepositoryError>;

    /// Load `name` and return when it serves (or was refused). A model that is ready is refused:
    /// unload it first.
    async fn load(&self, name: &str) -> Result<(), RepositoryError>;

    /// Unload `name`, waiting for the calls that hold it. A model that is not loaded is accepted.
    async fn unload(&self, name: &str) -> Result<(), RepositoryError>;

    /// The model's config; `version` empty means the one served.
    async fn config(&self, name: &str, version: &str) -> Result<ModelConfig, RepositoryError>;

    /// The statistics of `name` (every model when empty).
    async fn statistics(&self, name: &str) -> Result<Vec<ModelStatistics>, RepositoryError>;

    /// The tensor table of `name` (its inputs, outputs and batch limit), from the config the
    /// repository holds: the loaded model's own while it is loaded, else the file on disk.
    /// `None` when the repository has no such model; the front tables a shipped model from the
    /// contract and asks here only for a model the contract does not pin (a promoted or
    /// bake-off model).
    async fn tensor_model(&self, name: &str) -> Result<Option<Arc<TensorModel>>, RepositoryError>;

    /// Whether `name` serves calls now.
    fn is_ready(&self, name: &str) -> bool;
}
