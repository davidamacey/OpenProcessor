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

use std::collections::BTreeMap;
use std::path::Path;

use gpu_runtime::{Dtype, Sha256Digest, WeightError, WeightFile};

use crate::SpecError;
use crate::arch::{Bucket, PeSpec, TensorPlan, WeightPlan, WeightSource, check_manifest};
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

/// The tensors of a checkpoint by name, in `PyTorch`'s layouts, verified.
#[derive(Debug, Clone, Default)]
pub struct Checkpoint(BTreeMap<String, Vec<f32>>);

impl Checkpoint {
    /// A checkpoint of `tensors`, unverified (tests that build one in memory).
    #[must_use]
    pub fn from_tensors(tensors: BTreeMap<String, Vec<f32>>) -> Self {
        Self(tensors)
    }

    /// The values of the tensor `name`.
    ///
    /// # Errors
    ///
    /// [`LoadError::Tensor`] when the checkpoint has none of that name.
    pub fn get(&self, name: &str) -> Result<&[f32], LoadError> {
        self.0
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| LoadError::Tensor {
                name: name.to_owned(),
                reason: "not in the checkpoint".to_owned(),
            })
    }
}

/// Reads `folder/<manifest file>` and verifies every tensor of `plan` against the manifest.
///
/// # Errors
///
/// [`LoadError`] for a tensor that is absent, not `F32`, of another shape or digest, or a file
/// that holds a tensor the manifest does not list.
pub fn read(
    folder: &Path,
    manifest: &Manifest,
    plan: &[TensorPlan],
) -> Result<Checkpoint, LoadError> {
    check_manifest(manifest, plan)?;
    let file = WeightFile::open(&folder.join(&manifest.file.name))?;
    let tensors = file.tensors()?;
    let refuse = |name: &str, reason: String| LoadError::Tensor {
        name: name.to_owned(),
        reason,
    };
    if let Some(extra) = tensors
        .names()
        .into_iter()
        .find(|n| !manifest.tensors.contains_key(*n))
    {
        return Err(refuse(
            extra,
            "the file holds it but the manifest does not list it".to_owned(),
        ));
    }
    let mut out = BTreeMap::new();
    for want in plan {
        let view = tensors
            .tensor(&want.name)
            .map_err(|_| WeightError::Missing(want.name.clone()))?;
        if view.dtype() != Dtype::F32 {
            return Err(refuse(
                &want.name,
                format!("dtype {:?}, not F32", view.dtype()),
            ));
        }
        if view.shape() != want.shape {
            return Err(refuse(
                &want.name,
                format!("shape {:?}, expected {:?}", view.shape(), want.shape),
            ));
        }
        let declared: Sha256Digest = manifest.tensors[&want.name].sha256.parse()?;
        let actual = Sha256Digest::of(view.data());
        if actual != declared {
            return Err(refuse(
                &want.name,
                format!("manifest declares sha256 {declared}, the file holds {actual}"),
            ));
        }
        out.insert(want.name.clone(), layout::f32_le(view.data()));
    }
    Ok(Checkpoint(out))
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
    plan.iter()
        .map(|weight| {
            let values = layout::build(&weight.source, ckpt, spec, bucket)?;
            if values.len() == weight.len {
                Ok(values)
            } else {
                Err(LoadError::Tensor {
                    name: format!("{:?}", weight.source),
                    reason: format!(
                        "{} values, the program declares {}",
                        values.len(),
                        weight.len
                    ),
                })
            }
        })
        .collect()
}
