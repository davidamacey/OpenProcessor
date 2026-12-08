//! The part of `model.json` this crate reads (`contracts/json/model_manifest_v1.json`, plan
//! section 6.4): the architecture, the family's `spec`, the input shape, every tensor's shape and
//! digest, and whether verification passed. Fields the engine does not need (the source, the
//! converter, the class names of a model that has none) are ignored.

use std::collections::BTreeMap;
use std::path::Path;

use gpu_runtime::manifest::{FileEntry, TensorEntry, Verification};
use serde::Deserialize;

use crate::SpecError;

/// `model.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Manifest {
    /// The model's name.
    pub name: String,
    /// The family: `pe` or `cct`.
    pub architecture: String,
    /// The variant, `core-l14-336`.
    pub scale: String,
    /// `[3, height, width]` of the checkpoint's own input size.
    pub input_shape: Vec<usize>,
    /// The family's own graph attributes (`arch::PeSpec`, `cct::CctSpec`).
    pub spec: serde_json::Value,
    /// The classes of a model that classifies, by name (the reader's alphabet, a character each);
    /// empty for one that does not.
    #[serde(default)]
    pub class_names: Vec<String>,
    /// The weight file.
    pub file: FileEntry,
    /// Every tensor of the weight file.
    pub tensors: BTreeMap<String, TensorEntry>,
    /// The verification verdict.
    pub verification: Verification,
}

impl Manifest {
    /// Reads and checks `folder/model.json`.
    ///
    /// # Errors
    ///
    /// [`SpecError::Manifest`] when the file is missing or malformed; [`SpecError::Unverified`]
    /// when its verification did not pass.
    pub fn read(folder: &Path) -> Result<Self, SpecError> {
        let path = folder.join("model.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| SpecError::Manifest(format!("{}: {e}", path.display())))?;
        Self::parse(&text)
    }

    /// Parses and checks manifest text.
    ///
    /// # Errors
    ///
    /// As [`Self::read`]; also [`SpecError::UnknownArchitecture`] for a family other than `pe` and
    /// `cct`.
    pub fn parse(text: &str) -> Result<Self, SpecError> {
        let manifest: Self =
            serde_json::from_str(text).map_err(|e| SpecError::Manifest(e.to_string()))?;
        if !matches!(manifest.architecture.as_str(), "pe" | "cct") {
            return Err(SpecError::UnknownArchitecture(manifest.architecture));
        }
        if !manifest.verification.passed {
            return Err(SpecError::Unverified);
        }
        Ok(manifest)
    }
}
