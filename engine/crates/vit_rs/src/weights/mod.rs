//! Weights: the safetensors file of a model, mapped, checked against its manifest and re-laid for
//! the program.
//!
//! Loading is fail-closed (plan section 6.6): the tensors of the file, the manifest and the
//! architecture must be the same set; each tensor must be `F32` with the manifest's shape and
//! SHA-256 (`gpu_runtime::WeightFile` maps the file, `Sha256Digest` hashes the bytes). [`read`]
//! returns the checkpoint as `PyTorch` has it; [`build`] makes the weights of one bucket's program
//! from it ([`layout`], [`tables`]). One file serves every bucket and precision.

pub mod layout;
pub mod tables;

use std::path::Path;

use gpu_runtime::checkpoint;

/// The tensors of a tower by name, in `PyTorch`'s layouts, verified.
pub type Checkpoint = checkpoint::Checkpoint<SpecError>;

use crate::SpecError;
use crate::arch::{Bucket, PeSpec, TensorPlan, WeightPlan, WeightSource};
use crate::manifest::Manifest;

/// Why the weights of a tower were refused: the spec or manifest disagrees with the tensors, the
/// file does not map, or a tensor is not `F32`, of another shape or digest.
pub type LoadError = checkpoint::LoadError<SpecError>;

/// A tower's checkpoint: `folder/<manifest file>`, every tensor of `plan` checked against the
/// manifest.
///
/// # Errors
///
/// [`LoadError`] as the shared reader gives it.
pub fn read(
    folder: &Path,
    manifest: &Manifest,
    plan: &[TensorPlan],
) -> Result<Checkpoint, LoadError> {
    checkpoint::read_plan(&folder.join(&manifest.file.name), &manifest.tensors, plan)
}

/// The weights of a program (a lowering's `weights`, in order) for `bucket`.
///
/// # Errors
///
/// [`LoadError::Tensor`] for a tensor the program needs that the checkpoint lacks, or a built
/// weight whose length is not the one the program declared.
pub fn build(
    plan: &[WeightPlan<WeightSource>],
    ckpt: &Checkpoint,
    spec: &PeSpec,
    bucket: Bucket,
) -> Result<Vec<Vec<f32>>, LoadError> {
    checkpoint::build_weights(
        plan,
        |w| (&w.source, w.len),
        |source, _| layout::build(source, ckpt, spec, bucket),
    )
}
