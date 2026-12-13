//! The `BaseConfig` group.

use super::ConfigError;
use super::entry::Entry;

/// The `BaseConfig` group.
#[derive(Debug, Clone, PartialEq)]
pub struct BaseConfig {
    /// `minDetectorConfidence`: a detection below it is not considered.
    pub min_detector_confidence: f32,
    /// `checkClassMatch`: only same-class objects are associated.
    pub check_class_match: bool,
}

impl Default for BaseConfig {
    fn default() -> Self {
        Self {
            min_detector_confidence: 0.0,
            check_class_match: true,
        }
    }
}

impl BaseConfig {
    pub(super) fn apply(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "BaseConfig";
        match e.key.as_str() {
            "minDetectorConfidence" => self.min_detector_confidence = e.unit(s)?,
            "checkClassMatch" => self.check_class_match = e.flag(s)?,
            // Selects the frame numbering of a multi-stream batch; one stream per tracker here.
            "useBatchNumForFrameId" => {}
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }
}
