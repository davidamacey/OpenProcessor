//! Weights: the safetensors file of a model, mapped, checked against its manifest and re-laid for
//! the kernels.
//!
//! Loading is fail-closed (plan section 6.6): the tensors of the file, the manifest and the
//! architecture must be the same set; each tensor must be `F32` with the manifest's shape and
//! SHA-256 (`gpu_runtime::WeightFile` maps the file, `Sha256Digest` hashes the bytes). Then
//! [`layout`] turns the checkpoint's `OIHW` convolution weights into the `OHWI` layout of the
//! kernels with the input channels padded to a multiple of 8, and bias vectors stay as they are.
//! One file serves every precision: FP16 is made from these at load.

pub mod fp16;
pub mod layout;

use std::path::Path;

use gpu_runtime::manifest::check_tensor_table;
use gpu_runtime::{Dtype, Sha256Digest, WeightError, WeightFile};

use crate::SpecError;
use crate::arch::WeightPlan;
use crate::manifest::Manifest;

/// Why a model's weights were refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// The manifest or architecture disagrees with the tensors.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The file could not be mapped or a tensor is missing.
    #[error(transparent)]
    File(#[from] WeightError),
    /// A tensor is not `F32`, has another shape than declared, or another digest.
    #[error("tensor `{name}`: {reason}")]
    Tensor {
        /// The tensor name.
        name: String,
        /// What is wrong.
        reason: String,
    },
}

/// Checks that the manifest's tensor table is exactly the tensors the architecture needs, with the
/// shapes it needs.
///
/// # Errors
///
/// [`SpecError::Tensors`] naming the first difference: a missing tensor, an extra one, a shape.
pub fn check_manifest(manifest: &Manifest, plan: &[WeightPlan]) -> Result<(), SpecError> {
    check_tensor_table(
        &manifest.tensors,
        plan.iter().map(|w| (w.name.as_str(), w.shape.as_slice())),
    )
    .map_err(|e| SpecError::Tensors(e.to_string()))
}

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
    check_manifest(manifest, plan)?;
    let file = WeightFile::open(&folder.join(&manifest.file.name))?;
    let tensors = file.tensors()?;
    let bad = |name: &str, reason: String| LoadError::Tensor {
        name: name.to_owned(),
        reason,
    };
    if let Some(extra) = tensors
        .names()
        .into_iter()
        .find(|n| !manifest.tensors.contains_key(*n))
    {
        return Err(bad(
            extra,
            "the file holds it but the manifest does not list it".to_owned(),
        ));
    }
    plan.iter()
        .map(|w| {
            let view = tensors
                .tensor(&w.name)
                .map_err(|_| WeightError::Missing(w.name.clone()))?;
            if view.dtype() != Dtype::F32 {
                return Err(bad(&w.name, format!("dtype {:?}, not F32", view.dtype())));
            }
            if view.shape() != w.shape {
                return Err(bad(
                    &w.name,
                    format!("shape {:?}, expected {:?}", view.shape(), w.shape),
                ));
            }
            let declared: Sha256Digest = manifest.tensors[&w.name].sha256.parse()?;
            let actual = Sha256Digest::of(view.data());
            if actual != declared {
                return Err(bad(
                    &w.name,
                    format!("manifest declares sha256 {declared}, the file holds {actual}"),
                ));
            }
            Ok(layout::relayout(&layout::f32_le(view.data()), w))
        })
        .collect()
}
