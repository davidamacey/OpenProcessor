//! The part of `model.json` this crate reads (`contracts/json/model_manifest_v1.json`, plan
//! section 6.4): the architecture, the model's `spec`, the input shape, the classes, every
//! tensor's shape and digest, and whether verification passed. Fields the engine does not need
//! (the source, the converter, the scale) are ignored.

use std::collections::BTreeMap;
use std::path::Path;

use gpu_runtime::manifest::{FileEntry, TensorEntry, Verification};
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::SpecError;

/// The architectures this crate builds: the PP-OCRv6 medium text detector and recogniser.
const BUILT: [&str; 2] = ["ppocr_det", "ppocr_rec"];

/// `model.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Manifest {
    /// The model's name.
    pub name: String,
    /// `ppocr_det` or `ppocr_rec`.
    pub architecture: String,
    /// `[3, height, width]`, a dynamic side written as 0.
    pub input_shape: Vec<usize>,
    /// The model's own graph attributes ([`crate::DetSpec`], [`crate::RecSpec`]).
    pub spec: serde_json::Value,
    /// The recogniser's classes by name (the CTC blank, the dictionary, the space); empty for the
    /// detector.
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
    /// Parses manifest text and checks it names a model this crate builds and that its verification
    /// passed.
    ///
    /// # Errors
    ///
    /// [`SpecError::Manifest`] for text that is not a manifest; [`SpecError::UnknownArchitecture`]
    /// for another model; [`SpecError::Unverified`] when verification did not pass.
    pub fn parse(text: &str) -> Result<Self, SpecError> {
        let parsed: Self =
            serde_json::from_str(text).map_err(|e| SpecError::Manifest(e.to_string()))?;
        match (&parsed.architecture, parsed.verification.passed) {
            (a, _) if !BUILT.contains(&a.as_str()) => {
                Err(SpecError::UnknownArchitecture(a.clone()))
            }
            (_, false) => Err(SpecError::Unverified),
            _ => Ok(parsed),
        }
    }

    /// Reads and checks `folder/model.json`.
    ///
    /// # Errors
    ///
    /// [`SpecError::Manifest`] when the file is missing; otherwise as [`Self::parse`].
    pub fn read(folder: &Path) -> Result<Self, SpecError> {
        let path = folder.join("model.json");
        std::fs::read_to_string(&path)
            .map_err(|e| SpecError::Manifest(format!("{}: {e}", path.display())))
            .and_then(|text| Self::parse(&text))
    }

    /// The model's `spec` as `T`, once this manifest is known to be of `architecture`.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another model; [`SpecError::Spec`] for a `spec` that
    /// is not a `T`.
    pub fn spec_of<T: DeserializeOwned>(&self, architecture: &str) -> Result<T, SpecError> {
        if self.architecture != architecture {
            return Err(SpecError::UnknownArchitecture(self.architecture.clone()));
        }
        T::deserialize(&self.spec).map_err(|e| SpecError::Spec(e.to_string()))
    }
}
