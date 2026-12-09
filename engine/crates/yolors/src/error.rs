//! The errors of the crate: a model that cannot be built is always a typed refusal, never a
//! silent fallback to another task, family or precision.

use crate::arch::Task;

/// Why a manifest or a spec is not a model this crate builds.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SpecError {
    /// `model.json` is missing, unreadable or not the manifest this crate reads.
    #[error("model.json: {0}")]
    Manifest(String),
    /// The manifest's `architecture` names a family this crate has no template for.
    #[error("unknown architecture `{0}`")]
    UnknownArchitecture(String),
    /// The manifest's `scale` is not one of the family's.
    #[error("{family} has no scale `{scale}`")]
    UnknownScale {
        /// The family.
        family: String,
        /// The scale asked for.
        scale: String,
    },
    /// The manifest carries no `task`, or one that is not a task of the Ultralytics models.
    #[error("the manifest's task is missing or unknown: `{0}`")]
    UnknownTask(String),
    /// The task is a known one whose head is not built yet (never served as another task).
    #[error("the {task:?} head is not implemented yet")]
    TaskNotBuilt {
        /// The task asked for.
        task: Task,
    },
    /// A layer of the spec names a module this crate has no block for.
    #[error("layer {layer}: unknown module `{module}`")]
    UnknownModule {
        /// The layer index.
        layer: usize,
        /// The module name.
        module: String,
    },
    /// A layer's arguments do not fit its module.
    #[error("layer {layer} ({module}): {reason}")]
    BadArguments {
        /// The layer index.
        layer: usize,
        /// The module name.
        module: String,
        /// What is wrong.
        reason: String,
    },
    /// The head or the graph uses a form this crate does not build (named).
    #[error("not implemented: {0}")]
    NotBuilt(String),
    /// The network input size is not one the strides divide.
    #[error("input size {height}x{width} is not a multiple of {multiple}")]
    InputSize {
        /// Height asked for.
        height: usize,
        /// Width asked for.
        width: usize,
        /// The required multiple (the largest stride).
        multiple: usize,
    },
    /// The manifest's tensors are not exactly the tensors the architecture needs.
    #[error("tensors do not match the architecture: {0}")]
    Tensors(String),
    /// The manifest's `spec` (the live graph the converter read) is not a model this crate builds.
    #[error("the manifest's spec: {0}")]
    Live(String),
    /// The manifest's `spec` and the family's built-in template describe different graphs, so one
    /// of them is wrong and neither is served.
    #[error("the manifest's spec and the built-in template disagree{}: {what}", layer.map_or(String::new(), |l| format!(" at layer {l}")))]
    Disagrees {
        /// The first layer that differs, when the difference is in a layer.
        layer: Option<usize>,
        /// What differs.
        what: String,
    },
    /// The manifest says its verification did not pass.
    #[error("the manifest's verification did not pass")]
    Unverified,
}

impl From<gpu_runtime::manifest::TableError> for SpecError {
    fn from(error: gpu_runtime::manifest::TableError) -> Self {
        Self::Tensors(error.to_string())
    }
}
