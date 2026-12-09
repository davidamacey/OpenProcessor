//! Weights: the safetensors file of a model, mapped and checked against its manifest.
//!
//! Loading is fail-closed (plan section 6.6): the tensors of the file, the manifest and the
//! architecture must be the same set; each tensor must be `F32` with the manifest's shape and
//! SHA-256 (`gpu_runtime::WeightFile` maps the file, `Sha256Digest` hashes the bytes). [`read`]
//! returns the checkpoint as the converter wrote it; [`crate::recipe::build`] makes a program's
//! weights from it. One file serves every precision: FP16 is made from these at load.

use std::collections::BTreeMap;
use std::path::Path;

use gpu_runtime::manifest::check_tensor_table;
use gpu_runtime::{Dtype, Sha256Digest, WeightError, WeightFile};

use crate::SpecError;
use crate::manifest::Manifest;

/// One tensor the architecture needs: its checkpoint name and shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPlan {
    /// The tensor's name in the file.
    pub name: String,
    /// Its shape.
    pub shape: Vec<usize>,
}

impl TensorPlan {
    pub(crate) fn new(name: impl Into<String>, shape: &[usize]) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
        }
    }
}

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

/// The tensors of a checkpoint by name, in the converter's layouts, verified.
#[derive(Debug, Clone, Default)]
pub struct Checkpoint(BTreeMap<String, Vec<f32>>);

impl FromIterator<(String, Vec<f32>)> for Checkpoint {
    /// A checkpoint of `tensors`, unverified (tests that build one in memory).
    fn from_iter<I: IntoIterator<Item = (String, Vec<f32>)>>(tensors: I) -> Self {
        Self(tensors.into_iter().collect())
    }
}

impl Checkpoint {
    /// The values of the tensor `name`.
    ///
    /// # Errors
    ///
    /// [`LoadError::Tensor`] when the checkpoint has none of that name.
    pub fn get(&self, name: &str) -> Result<&[f32], LoadError> {
        match self.0.get(name) {
            Some(values) => Ok(values),
            None => Err(LoadError::Tensor {
                name: name.to_owned(),
                reason: "not in the checkpoint".to_owned(),
            }),
        }
    }
}

/// Checks that the manifest's tensor table is exactly the tensors the architecture needs, with the
/// shapes it needs.
///
/// # Errors
///
/// [`SpecError::Tensors`] naming the first difference: a missing tensor, an extra one, a shape.
pub fn check_manifest(manifest: &Manifest, plan: &[TensorPlan]) -> Result<(), SpecError> {
    check_tensor_table(
        &manifest.tensors,
        plan.iter().map(|w| (w.name.as_str(), w.shape.as_slice())),
    )
    .map_err(|e| SpecError::Tensors(e.to_string()))
}

/// Little-endian `f32` values of a safetensors tensor's bytes.
fn f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// One tensor of the file as the plan wants it: `F32`, its shape, and the digest the manifest lists.
fn checked_values(
    (dtype, shape, data): (Dtype, &[usize], &[u8]),
    want: &TensorPlan,
    manifest: &Manifest,
) -> Result<Vec<f32>, LoadError> {
    let refuse = |reason: String| LoadError::Tensor {
        name: want.name.clone(),
        reason,
    };
    let declared: Sha256Digest = manifest.tensors[&want.name].sha256.parse()?;
    let actual = Sha256Digest::of(data);
    match (dtype, shape == want.shape, actual == declared) {
        (Dtype::F32, true, true) => Ok(f32_le(data)),
        (Dtype::F32, true, false) => Err(refuse(format!(
            "manifest declares sha256 {declared}, the file holds {actual}"
        ))),
        (Dtype::F32, false, _) => Err(refuse(format!(
            "shape {shape:?}, expected {:?}",
            want.shape
        ))),
        (other, ..) => Err(refuse(format!("dtype {other:?}, not F32"))),
    }
}

/// Reads `folder/<manifest file>` and verifies every tensor of `plan` against the manifest.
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
    check_manifest(manifest, plan)?;
    let file = WeightFile::open(&folder.join(&manifest.file.name))?;
    let tensors = file.tensors()?;
    let unlisted = tensors
        .names()
        .into_iter()
        .find(|n| !manifest.tensors.contains_key(*n));
    if let Some(name) = unlisted {
        return Err(LoadError::Tensor {
            name: name.to_owned(),
            reason: "the file holds it but the manifest does not list it".to_owned(),
        });
    }
    plan.iter()
        .map(|want| {
            let view = tensors
                .tensor(&want.name)
                .map_err(|_| WeightError::Missing(want.name.clone()))?;
            Ok((
                want.name.clone(),
                checked_values((view.dtype(), view.shape(), view.data()), want, manifest)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>, LoadError>>()
        .map(Checkpoint)
}
