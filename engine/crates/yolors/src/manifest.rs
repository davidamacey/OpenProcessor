//! The part of `model.json` this crate reads (`contracts/json/model_manifest_v1.json`, plan
//! section 6.4): the architecture, the scale, the task, the input shape, the class names, the
//! live graph (`spec`), every tensor's shape and digest, and whether verification passed. Fields
//! the engine does not need (the source, the converter) are ignored.
//!
//! The manifest's `task` names the head (`detect`, `segment`, `pose`, `classify`, `obb`) and has
//! no default: a manifest without one is refused, never read as a detector.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::SpecError;
use crate::arch::LiveSpec;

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

/// `model.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Manifest {
    /// The model's name.
    pub name: String,
    /// The family, `yolo26`.
    pub architecture: String,
    /// The scale, `n`, `s`, `m`, `l`, `x`.
    pub scale: String,
    /// `detect`, `segment`, `pose`, `classify` or `obb`.
    #[serde(default)]
    pub task: Option<String>,
    /// `[batch, 3, height, width]` or `[3, height, width]`.
    pub input_shape: Vec<usize>,
    /// The class names; identity is the name, never the index.
    pub class_names: Vec<String>,
    /// The class count read from the head tensor.
    pub num_classes: usize,
    /// The graph the converter read from the live model (`export/weights/yolo_spec.py`): the
    /// source of the architecture, which the family's built-in template only checks.
    pub spec: LiveSpec,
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
    /// [`SpecError::Manifest`] when the file is missing or malformed or the class counts differ;
    /// [`SpecError::Unverified`] when its verification did not pass.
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
    /// As [`Self::read`].
    pub fn parse(text: &str) -> Result<Self, SpecError> {
        let manifest: Self =
            serde_json::from_str(text).map_err(|e| SpecError::Manifest(e.to_string()))?;
        if manifest.class_names.len() != manifest.num_classes {
            return Err(SpecError::Manifest(format!(
                "num_classes {} but {} class names",
                manifest.num_classes,
                manifest.class_names.len()
            )));
        }
        if !manifest.verification.passed {
            return Err(SpecError::Unverified);
        }
        Ok(manifest)
    }

    /// The network input height and width from `input_shape`.
    ///
    /// # Errors
    ///
    /// [`SpecError::Manifest`] for a shape that is not `[3, h, w]` or `[b, 3, h, w]`.
    pub fn input_hw(&self) -> Result<(usize, usize), SpecError> {
        match self.input_shape.as_slice() {
            [3, h, w] | [_, 3, h, w] => Ok((*h, *w)),
            other => Err(SpecError::Manifest(format!(
                "input_shape {other:?} is not [b, 3, h, w]"
            ))),
        }
    }
}
