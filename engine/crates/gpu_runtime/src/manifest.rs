//! The tensor table of `model.json` (`contracts/json/model_manifest_v1.json`, plan section 6.4):
//! the entries every model family reads and the check that a manifest lists exactly the tensors
//! an architecture needs. The manifest itself differs by family (a detector carries class names, a
//! vision tower a `spec` of its own); these parts do not.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

/// One tensor of the weight file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct TensorEntry {
    /// The shape.
    pub shape: Vec<usize>,
    /// `fp32` or `fp16`.
    pub precision: String,
    /// The SHA-256 of the tensor's bytes, lower-case hex.
    pub sha256: String,
}

/// The weight file's identity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct FileEntry {
    /// The file name, `model.safetensors`.
    pub name: String,
    /// The SHA-256 of the file.
    pub sha256: String,
}

/// What verification found.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Verification {
    /// True only when structure and every numeric check passed.
    pub passed: bool,
}

/// The first way a manifest's tensor table differs from the tensors an architecture needs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TableError {
    /// The architecture needs a tensor the manifest does not list.
    #[error("`{0}` is missing from the manifest")]
    Missing(String),
    /// The manifest lists a tensor the architecture does not use.
    #[error("`{0}` is in the manifest but the architecture does not use it")]
    Extra(String),
    /// A tensor has another shape than the architecture needs.
    #[error("`{name}` has shape {listed:?}, the architecture needs {wanted:?}")]
    Shape {
        /// The tensor.
        name: String,
        /// The manifest's shape.
        listed: Vec<usize>,
        /// The architecture's.
        wanted: Vec<usize>,
    },
    /// A tensor is not FP32.
    #[error("`{name}` is {precision}, not fp32")]
    Precision {
        /// The tensor.
        name: String,
        /// The manifest's precision.
        precision: String,
    },
}

/// Checks that `listed` is exactly the `wanted` tensors (name and shape), all FP32.
///
/// # Errors
///
/// The first [`TableError`]: a missing tensor, an extra one, a shape, a precision.
pub fn check_tensor_table<'a>(
    listed: &BTreeMap<String, TensorEntry>,
    wanted: impl IntoIterator<Item = (&'a str, &'a [usize])>,
) -> Result<(), TableError> {
    let wanted: Vec<(&str, &[usize])> = wanted.into_iter().collect();
    let names: BTreeSet<&str> = wanted.iter().map(|(name, _)| *name).collect();
    let present: BTreeSet<&str> = listed.keys().map(String::as_str).collect();
    if let Some(missing) = names.difference(&present).next() {
        return Err(TableError::Missing((*missing).to_owned()));
    }
    if let Some(extra) = present.difference(&names).next() {
        return Err(TableError::Extra((*extra).to_owned()));
    }
    for (name, shape) in wanted {
        let entry = &listed[name];
        if entry.shape != shape {
            return Err(TableError::Shape {
                name: name.to_owned(),
                listed: entry.shape.clone(),
                wanted: shape.to_vec(),
            });
        }
        if entry.precision != "fp32" {
            return Err(TableError::Precision {
                name: name.to_owned(),
                precision: entry.precision.clone(),
            });
        }
    }
    Ok(())
}
