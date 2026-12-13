//! The part of `model.json` this crate reads (`contracts/json/model_manifest_v1.json`, plan section
//! 6.4): the architecture, the family's `spec`, the input shape, every tensor's shape and digest, and
//! whether verification passed. Fields the engine does not need (the source, the converter) are
//! ignored.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::SpecError;

use gpu_runtime::manifest;
pub use gpu_runtime::manifest::{FileEntry, TensorEntry, Verification};

/// The families this crate builds.
const ARCHITECTURES: [&str; 4] = ["scrfd", "iresnet", "facemesh_v2", "blendshape_v2"];

/// `model.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Manifest {
    /// The model's name.
    pub name: String,
    /// The family: `scrfd`, `iresnet`, `facemesh_v2` or `blendshape_v2`.
    pub architecture: String,
    /// The variant, `10g-bnkps`, `r50-w600k` or the bundle's `float16-1`.
    pub scale: String,
    /// `[3, height, width]` of the converted input size (`[height, width, 3]` for `facemesh_v2`, the
    /// source graph's NHWC; the points `[146, 2]` for `blendshape_v2`).
    pub input_shape: Vec<usize>,
    /// The family's own graph attributes ([`crate::scrfd::ScrfdSpec`], [`crate::arcface::ArcfaceSpec`]).
    pub spec: serde_json::Value,
    /// The classes by name: `face` for the detector, none for the recogniser.
    #[serde(default)]
    pub class_names: Vec<String>,
    /// The lowest score a compact read of the detector's output may drop: a caller whose threshold
    /// is at or above it may read only the cells holding an anchor at or above it. `None` (a
    /// manifest without the field, or a recogniser) means every anchor is read.
    #[serde(default)]
    pub decode_score_floor: Option<f32>,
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
        Self::parse(&manifest::read_text(folder)?)
    }

    /// Parses and checks manifest text.
    ///
    /// # Errors
    ///
    /// As [`Self::read`]; also [`SpecError::UnknownArchitecture`] for a family this crate does not
    /// build.
    pub fn parse(text: &str) -> Result<Self, SpecError> {
        let manifest: Self = manifest::parse_json(text)?;
        manifest::ensure_built(&manifest.architecture, &ARCHITECTURES)?;
        manifest::ensure_verified(manifest.verification.passed)?;
        if let Some(floor) = manifest.decode_score_floor
            && !(floor > 0.0 && floor <= 1.0)
        {
            return Err(SpecError::Manifest(format!(
                "decode_score_floor {floor} is not a score in (0, 1]"
            )));
        }
        Ok(manifest)
    }

    /// The family's own `spec` as `T`, after checking that this manifest is of `architecture`.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family; [`SpecError::Spec`] for a `spec` that
    /// is not a `T`.
    pub fn spec_of<T: serde::de::DeserializeOwned>(&self, family: &str) -> Result<T, SpecError> {
        Ok(manifest::spec_of(&self.architecture, family, &self.spec)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../tests/fixtures/tiny_scrfd/model.json");

    fn with_floor(value: &str) -> String {
        let mut json: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture json");
        json["decode_score_floor"] = serde_json::from_str(value).expect("a json value");
        json.to_string()
    }

    #[test]
    fn a_manifest_without_a_floor_reads_every_anchor() {
        assert_eq!(
            Manifest::parse(FIXTURE).expect("parses").decode_score_floor,
            None
        );
    }

    #[test]
    fn a_floor_is_read() {
        let manifest = Manifest::parse(&with_floor("0.3")).expect("parses");
        assert_eq!(manifest.decode_score_floor, Some(0.3));
    }

    #[test]
    fn a_floor_that_is_not_a_score_is_refused() {
        for bad in ["0.0", "-0.5", "1.5"] {
            assert!(Manifest::parse(&with_floor(bad)).is_err(), "{bad}");
        }
        assert_eq!(
            Manifest::parse(&with_floor("null"))
                .expect("a null floor is none")
                .decode_score_floor,
            None
        );
    }
}
