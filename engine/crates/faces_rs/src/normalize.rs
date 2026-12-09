//! The pixel normalisation a converter folded into the first convolution (`export/weights/face_onnx.py`,
//! `centred_scale`): the source reads `(v - mean) / std`, the file's first layer reads
//! `(v - 127.5) / 255` and its weights carry the factor `255 / std`.

use serde::Deserialize;

use crate::SpecError;

/// What the manifest records of the fold.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Normalize {
    /// The mean in pixel units.
    pub mean: f64,
    /// The standard deviation in pixel units.
    pub std: f64,
    /// The tensor it was folded into.
    pub folded_into: String,
    /// The factor on that tensor's weights: `255 / std`.
    pub scale: f64,
}

impl Normalize {
    /// Fails unless this is the fold the engine's centred first layer expects into `tensor`: a mean of
    /// 127.5 and a factor of `255 / std`.
    ///
    /// # Errors
    ///
    /// [`SpecError::NotBuilt`] for any other normalisation.
    pub fn check(&self, tensor: &str) -> Result<(), SpecError> {
        let centred = (self.mean - 127.5).abs() < 1e-9;
        let scaled = self.std > 0.0 && (self.scale * self.std - 255.0).abs() < 1e-6;
        if self.folded_into == tensor && centred && scaled {
            return Ok(());
        }
        Err(SpecError::NotBuilt(format!(
            "a normalisation of mean {} and std {} folded as {:?} by {}",
            self.mean, self.std, self.folded_into, self.scale
        )))
    }
}
