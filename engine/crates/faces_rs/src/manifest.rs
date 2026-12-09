//! The part of `model.json` this crate reads (`contracts/json/model_manifest_v1.json`, plan section
//! 6.4): the architecture, the family's `spec`, the input shape, every tensor's shape and digest, and
//! whether verification passed. Fields the engine does not need (the source, the converter) are
//! ignored.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::SpecError;

pub use gpu_runtime::manifest::{FileEntry, TensorEntry, Verification};

/// The families this crate builds.
const ARCHITECTURES: [&str; 2] = ["scrfd", "iresnet"];

/// `model.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Manifest {
    /// The model's name.
    pub name: String,
    /// The family: `scrfd` or `iresnet`.
    pub architecture: String,
    /// The variant, `10g-bnkps` or `r50-w600k`.
    pub scale: String,
    /// `[3, height, width]` of the converted input size.
    pub input_shape: Vec<usize>,
    /// The family's own graph attributes ([`crate::scrfd::ScrfdSpec`], [`crate::arcface::ArcfaceSpec`]).
    pub spec: serde_json::Value,
    /// The classes by name: `face` for the detector, none for the recogniser.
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
    /// [`SpecError::Manifest`] when the file is missing or malformed; [`SpecError::Unverified`] when
    /// its verification did not pass.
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
    /// As [`Self::read`]; also [`SpecError::UnknownArchitecture`] for a family this crate does not
    /// build.
    pub fn parse(text: &str) -> Result<Self, SpecError> {
        let manifest =
            serde_json::from_str::<Self>(text).map_err(|e| SpecError::Manifest(e.to_string()))?;
        match manifest {
            m if !m.verification.passed => Err(SpecError::Unverified),
            m if !ARCHITECTURES.contains(&m.architecture.as_str()) => {
                Err(SpecError::UnknownArchitecture(m.architecture))
            }
            m => Ok(m),
        }
    }

    /// The family's own `spec` as `T`, after checking that this manifest is of `architecture`.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family; [`SpecError::Spec`] for a `spec` that
    /// is not a `T`.
    pub fn spec_of<T: serde::de::DeserializeOwned>(&self, family: &str) -> Result<T, SpecError> {
        if self.architecture == family {
            T::deserialize(&self.spec).map_err(|e| SpecError::Spec(e.to_string()))
        } else {
            Err(SpecError::UnknownArchitecture(self.architecture.clone()))
        }
    }
}
