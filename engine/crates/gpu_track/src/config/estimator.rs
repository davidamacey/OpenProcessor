//! The `StateEstimator` group.

use super::ConfigError;
use super::entry::Entry;
use crate::kalman::{EstimatorKind, HeightNoise};

/// The `StateEstimator` group (the bbox Kalman filters, `stateEstimatorType` 1 and 2).
#[derive(Debug, Clone, PartialEq)]
pub struct StateEstimatorConfig {
    /// `stateEstimatorType: 2` (`REGULAR`, eight states); `false` is `SIMPLE` (1, six states).
    pub regular: bool,
    /// `useAspectRatio`: the aspect ratio in place of the width in the state (`REGULAR` only).
    pub use_aspect_ratio: bool,
    /// `noiseWeightVar4Loc`: above zero when set, `None` when the file leaves it negative (unset).
    pub noise_weight_loc: Option<f64>,
    /// `noiseWeightVar4Vel`: as above.
    pub noise_weight_vel: Option<f64>,
    /// `processNoiseVar4Loc`.
    pub process_noise_loc: f64,
    /// `processNoiseVar4Size`.
    pub process_noise_size: f64,
    /// `processNoiseVar4Vel`.
    pub process_noise_vel: f64,
    /// `measurementNoiseVar4Detector`.
    pub measurement_noise_detector: f64,
    /// `measurementNoiseVar4Tracker`: the variance of a visual tracker's localization.
    pub measurement_noise_tracker: f64,
}

impl StateEstimatorConfig {
    /// The filter the group asks for.
    #[must_use]
    pub fn kind(&self) -> EstimatorKind {
        match (self.regular, self.use_aspect_ratio) {
            (false, _) => EstimatorKind::Simple,
            (true, false) => EstimatorKind::Regular,
            (true, true) => EstimatorKind::RegularAspect,
        }
    }

    /// The height-proportional noise, when both weights are set.
    #[must_use]
    pub fn height_noise(&self) -> Option<HeightNoise> {
        Some(HeightNoise {
            loc: self.noise_weight_loc?,
            vel: self.noise_weight_vel?,
        })
    }

    /// Refuses a combination of keys the filters cannot honour (the keys are read one by one, so
    /// the combination is only known at the end of the file).
    pub(super) fn check(&self) -> Result<(), ConfigError> {
        let refuse = |key: &str, value: &str, reason: &'static str| ConfigError::Unsupported {
            line: 0,
            section: "StateEstimator".to_owned(),
            key: key.to_owned(),
            value: value.to_owned(),
            reason,
        };
        if self.noise_weight_loc.is_some() != self.noise_weight_vel.is_some() {
            return Err(refuse(
                "noiseWeightVar4Loc/noiseWeightVar4Vel",
                "one of the two set",
                "the weights apply together: set both above 0 or neither",
            ));
        }
        if self.use_aspect_ratio && !self.regular {
            return Err(refuse(
                "useAspectRatio",
                "1",
                "the aspect-ratio state needs stateEstimatorType 2 (regular)",
            ));
        }
        if self.use_aspect_ratio && self.height_noise().is_none() {
            return Err(refuse(
                "useAspectRatio",
                "1",
                "the aspect ratio is a pure number, so its noise is not the fixed pixel variances: set noiseWeightVar4Loc and noiseWeightVar4Vel",
            ));
        }
        Ok(())
    }
}

impl Default for StateEstimatorConfig {
    fn default() -> Self {
        Self {
            regular: false,
            use_aspect_ratio: false,
            noise_weight_loc: None,
            noise_weight_vel: None,
            process_noise_loc: 2.0,
            process_noise_size: 1.0,
            process_noise_vel: 0.1,
            measurement_noise_detector: 4.0,
            measurement_noise_tracker: 16.0,
        }
    }
}

impl StateEstimatorConfig {
    pub(super) fn apply(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "StateEstimator";
        let t = self;
        match e.key.as_str() {
            "stateEstimatorType" => match e.count(s)? {
                1 => t.regular = false,
                2 => t.regular = true,
                _ => {
                    return Err(e.unsupported(
                        s,
                        "only the simple (1) and regular (2) bbox filters are implemented",
                    ));
                }
            },
            "useAspectRatio" => t.use_aspect_ratio = e.flag(s)?,
            "noiseWeightVar4Loc" => t.noise_weight_loc = e.noise_weight(s)?,
            "noiseWeightVar4Vel" => t.noise_weight_vel = e.noise_weight(s)?,
            "processNoiseVar4Loc" => t.process_noise_loc = e.variance(s)?,
            "processNoiseVar4Size" => t.process_noise_size = e.variance(s)?,
            "processNoiseVar4Vel" => t.process_noise_vel = e.variance(s)?,
            "measurementNoiseVar4Detector" => t.measurement_noise_detector = e.variance(s)?,
            "measurementNoiseVar4Tracker" => t.measurement_noise_tracker = e.variance(s)?,
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }
}
