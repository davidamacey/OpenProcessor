//! Weights: the safetensors file of a model, mapped, checked against its manifest and re-laid for
//! the kernels.
//!
//! Loading is fail-closed (plan section 6.6): the tensors of the file, the manifest and the
//! architecture must be the same set; each tensor must be `F32` with the manifest's shape and
//! SHA-256 (`gpu_runtime::checkpoint::read` does the checking). Then
//! [`layout`] turns the checkpoint's `OIHW` convolution weights into the `OHWI` layout of the
//! kernels with the input channels padded to a multiple of 8, and bias vectors stay as they are.
//! One file serves every precision: FP16 is made from these at load.

pub mod fp16;
pub mod layout;

use std::path::Path;

use gpu_runtime::checkpoint::{self, TensorPlan};

use crate::SpecError;
use crate::arch::WeightPlan;
use crate::manifest::Manifest;

fn tensor_plans(plan: &[WeightPlan]) -> Vec<TensorPlan> {
    plan.iter()
        .flat_map(WeightPlan::parts)
        .map(|p| TensorPlan::new(p.name.as_str(), &p.shape))
        .collect()
}

/// Checks that the manifest's tensor table is exactly the tensors the architecture needs, with the
/// shapes it needs.
///
/// # Errors
///
/// [`SpecError::Tensors`] naming the first difference: a missing tensor, an extra one, a shape.
pub fn check_manifest(manifest: &Manifest, plan: &[WeightPlan]) -> Result<(), SpecError> {
    checkpoint::check_table(&manifest.tensors, &tensor_plans(plan))
}

/// Why a model's weights were refused: a disagreement of manifest and architecture with the
/// tensors, a file that does not map, or a tensor that is not `F32`, of another shape or digest.
pub type LoadError = checkpoint::LoadError<SpecError>;

/// Reads `folder/model.safetensors`, verifies every tensor of `plan` against the manifest and
/// returns them re-laid for the kernels, in `plan` order.
///
/// # Errors
///
/// [`LoadError`] for a tensor that is absent, not `F32`, of another shape or digest, or a file
/// that holds a tensor the manifest does not list.
pub fn load(
    folder: &Path,
    manifest: &Manifest,
    plan: &[WeightPlan],
) -> Result<Vec<Vec<f32>>, LoadError> {
    let ckpt: checkpoint::Checkpoint<SpecError> = checkpoint::read_plan(
        &folder.join(&manifest.file.name),
        &manifest.tensors,
        &tensor_plans(plan),
    )?;
    plan.iter()
        .map(|w| layout::relayout(w, |name| ckpt.get(name)))
        .collect()
}
