//! Weights: the safetensors file of a model, mapped and checked against its manifest.
//!
//! Loading is fail-closed (plan section 6.6): the tensors of the file, the manifest and the
//! architecture must be the same set; each tensor must be `F32` with the manifest's shape and
//! SHA-256 (`gpu_runtime::WeightFile` maps the file, `Sha256Digest` hashes the bytes). [`read`]
//! returns the checkpoint as the converter wrote it; [`crate::recipe::build`] makes a program's
//! weights from it. One file serves every precision: FP16 is made from these at load.

use std::path::Path;

use gpu_runtime::checkpoint;

pub use gpu_runtime::checkpoint::TensorPlan;

/// The tensors of a network by name, in the converter's layouts, verified.
pub type Checkpoint = checkpoint::Checkpoint<SpecError>;

use crate::SpecError;
use crate::manifest::Manifest;

/// Why the weights of a network were refused: the manifest disagrees with the tensors, the file
/// does not map, or a tensor is not `F32`, of another shape or digest.
pub type LoadError = checkpoint::LoadError<SpecError>;

/// A network's checkpoint, read from `folder/<manifest file>` and checked against the manifest.
///
/// # Errors
///
/// [`LoadError`] for a tensor that is absent, not `F32`, of another shape or digest, or a file that
/// holds a tensor the manifest does not list.
pub fn read(
    folder: &Path,
    manifest: &Manifest,
    plan: &[TensorPlan],
) -> Result<Checkpoint, LoadError> {
    checkpoint::read_plan(&folder.join(&manifest.file.name), &manifest.tensors, plan)
}
