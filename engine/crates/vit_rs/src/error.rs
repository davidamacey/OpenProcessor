//! The errors of the crate: a model that cannot be built is always a typed refusal, never a
//! silent fallback to another family, bucket or precision.

/// Why a manifest or a spec is not a model this crate builds.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SpecError {
    /// `model.json` is missing, unreadable or not the manifest this crate reads.
    #[error("model.json: {0}")]
    Manifest(String),
    /// The manifest's `architecture` is not the family asked for (`pe` or `cct`).
    #[error("unknown architecture `{0}`")]
    UnknownArchitecture(String),
    /// The manifest's `spec` is malformed or has a value the family does not take (named).
    #[error("spec: {0}")]
    Spec(String),
    /// A form of the family this crate does not build (named), never served as another form.
    #[error("not implemented: {0}")]
    NotBuilt(String),
    /// The input size is not one of the model's shape buckets.
    #[error("input size {size} is not a bucket of this model (buckets: {buckets:?})")]
    UnsupportedBucket {
        /// The size asked for.
        size: usize,
        /// The sizes the manifest lists.
        buckets: Vec<usize>,
    },
    /// The manifest's tensors are not exactly the tensors the architecture needs.
    #[error("tensors do not match the architecture: {0}")]
    Tensors(String),
    /// The manifest says its verification did not pass.
    #[error("the manifest's verification did not pass")]
    Unverified,
}

impl From<gpu_runtime::manifest::TableError> for SpecError {
    fn from(error: gpu_runtime::manifest::TableError) -> Self {
        Self::Tensors(error.to_string())
    }
}
