//! The dedicated `ReID` family (plan 14 section 5, the fallback E9): any ONNX `ReID` network served on
//! the TensorRT executor from its manifest.
//!
//! The network is not one this build knows the graph of: the converter (`export/weights/reid_onnx.py`)
//! keeps the supplied ONNX file and writes a `model.json` of architecture `reid` that says what the
//! engine needs and the frame engine checks: the input size, the pixel normalisation the engine
//! bakes in (`(pixel / 255 - mean) / std`), the width of the embedding and that the converter's own
//! run of the file passed. There are no weights in the manifest and no `rust` executor form: a
//! `reid` model with no current engine is refused, never served from another path. The answer is
//! `reid_embeddings`, `[rows, output_dim]`, L2-normalised by the engine's tail like every embedding.

use serde::Deserialize;

/// The name of the model's output.
pub const OUTPUT: &str = "reid_embeddings";

/// The widest embedding a `ReID` network may write; a manifest above it is a mistake, not a model.
pub const MAX_OUTPUT_DIM: usize = 4096;

/// Why a `reid` manifest is refused; every message names the field.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ReidError {
    /// The text is not JSON of the manifest's shape, or a field is missing.
    #[error("reid manifest: {0}")]
    Manifest(String),
    /// A field holds a value no `ReID` network has.
    #[error("reid manifest: {field}: {why}")]
    Field {
        /// The field's name.
        field: &'static str,
        /// What is wrong with it.
        why: String,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct Verification {
    passed: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct OnnxEntry {
    sha256: String,
}

/// The manifest of a `reid` model, as the converter writes it.
#[derive(Debug, Clone, Deserialize)]
pub struct ReidManifest {
    architecture: String,
    /// `[3, height, width]` of the network's input.
    input_shape: Vec<usize>,
    /// Per-channel mean of the normalisation, in units of the 0..1 pixel range.
    mean: Vec<f32>,
    /// Per-channel standard deviation of the normalisation, in the same units.
    std: Vec<f32>,
    /// The width of one embedding.
    output_dim: usize,
    onnx: OnnxEntry,
    verification: Verification,
}

fn field(field: &'static str, why: impl Into<String>) -> ReidError {
    ReidError::Field {
        field,
        why: why.into(),
    }
}

impl ReidManifest {
    /// Reads a `model.json` and checks every field the engine depends on.
    ///
    /// # Errors
    ///
    /// [`ReidError`]: a missing field, another architecture, an input that is not `[3, h, w]`, a
    /// normalisation that is not three finite values with a positive deviation, an output width
    /// of zero or above [`MAX_OUTPUT_DIM`], a file digest that is not SHA-256 hex, or a conversion
    /// whose own verification did not pass.
    pub fn parse(text: &str) -> Result<Self, ReidError> {
        let m: Self = serde_json::from_str(text).map_err(|e| ReidError::Manifest(e.to_string()))?;
        if m.architecture != "reid" {
            return Err(field(
                "architecture",
                format!("{:?}, not \"reid\"", m.architecture),
            ));
        }
        match m.input_shape[..] {
            [3, h, w] if h > 0 && w > 0 => {}
            _ => {
                return Err(field(
                    "input_shape",
                    format!("{:?}, not [3, height, width]", m.input_shape),
                ));
            }
        }
        if m.mean.len() != 3 || m.mean.iter().any(|v| !v.is_finite()) {
            return Err(field("mean", "three finite values"));
        }
        if m.std.len() != 3 || m.std.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(field("std", "three finite positive values"));
        }
        if m.output_dim == 0 || m.output_dim > MAX_OUTPUT_DIM {
            return Err(field(
                "output_dim",
                format!("{}, not from 1 to {MAX_OUTPUT_DIM}", m.output_dim),
            ));
        }
        let digest = &m.onnx.sha256;
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(field("onnx.sha256", "not a lower-case SHA-256 digest"));
        }
        if !m.verification.passed {
            return Err(field(
                "verification.passed",
                "the conversion was not verified",
            ));
        }
        Ok(m)
    }

    /// `(height, width)` of the input.
    #[must_use]
    pub fn input_hw(&self) -> (usize, usize) {
        (self.input_shape[1], self.input_shape[2])
    }

    /// The width of one embedding.
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// The `(mean, std)` the engine's input normalisation bakes in.
    #[must_use]
    pub fn normalisation(&self) -> ([f32; 3], [f32; 3]) {
        (
            [self.mean[0], self.mean[1], self.mean[2]],
            [self.std[0], self.std[1], self.std[2]],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(edit: impl FnOnce(&mut serde_json::Value)) -> String {
        let mut v = serde_json::json!({
            "architecture": "reid",
            "name": "reid_tiny",
            "input_shape": [3, 128, 64],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "output_dim": 512,
            "onnx": {"name": "model.onnx", "sha256": "0".repeat(64), "bytes": 10},
            "verification": {"passed": true}
        });
        edit(&mut v);
        v.to_string()
    }

    #[test]
    fn a_complete_manifest_reads() {
        let m = ReidManifest::parse(&manifest(|_| {})).expect("reads");
        assert_eq!(m.input_hw(), (128, 64));
        assert_eq!(m.output_dim(), 512);
        assert_eq!(m.normalisation().1, [0.229, 0.224, 0.225]);
    }

    #[test]
    fn every_missing_or_wrong_field_is_refused_by_name() {
        for (name, edit, want) in [
            (
                "no output width",
                (|v: &mut serde_json::Value| {
                    v.as_object_mut().expect("object").remove("output_dim");
                }) as fn(&mut serde_json::Value),
                "output_dim",
            ),
            (
                "no input size",
                |v| {
                    v.as_object_mut().expect("object").remove("input_shape");
                },
                "input_shape",
            ),
            ("zero width", |v| v["output_dim"] = 0.into(), "output_dim"),
            (
                "a huge width",
                |v| v["output_dim"] = 100_000.into(),
                "output_dim",
            ),
            (
                "a flat input",
                |v| v["input_shape"] = serde_json::json!([128, 64]),
                "input_shape",
            ),
            (
                "a zero side",
                |v| v["input_shape"] = serde_json::json!([3, 0, 64]),
                "input_shape",
            ),
            (
                "two means",
                |v| v["mean"] = serde_json::json!([0.5, 0.5]),
                "mean",
            ),
            (
                "a zero deviation",
                |v| v["std"] = serde_json::json!([0.2, 0.0, 0.2]),
                "std",
            ),
            (
                "another family",
                |v| v["architecture"] = "pe".into(),
                "architecture",
            ),
            (
                "a bad digest",
                |v| v["onnx"]["sha256"] = "abc".into(),
                "onnx.sha256",
            ),
            (
                "unverified",
                |v| v["verification"]["passed"] = false.into(),
                "verification.passed",
            ),
        ] {
            let why = ReidManifest::parse(&manifest(edit))
                .expect_err(name)
                .to_string();
            assert!(why.contains(want), "{name}: {why}");
        }
    }
}
