//! The `TrajectoryManagement` group: `useUniqueID` and `reidExtractionInterval`.
//!
//! The rest of the group's documented keys belong to target re-association, which is not built yet;
//! each is refused naming itself rather than read and ignored.

use super::ConfigError;
use super::entry::Entry;

/// The group's keys that configure target re-association (Gst-nvtracker, `DeepStream` 9.2,
/// "Trajectory Management"). Refused until re-association exists.
const REASSOCIATION_KEYS: &[&str] = &[
    "enableReAssoc",
    "minMatchingScore4Overall",
    "minTrackletMatchingScore",
    "minMatchingScore4ReidSimilarity",
    "matchingScoreWeight4TrackletSimilarity",
    "matchingScoreWeight4ReidSimilarity",
    "minTrajectoryLength4Projection",
    "prepLength4TrajectoryProjection",
    "trajectoryProjectionLength",
    "maxAngle4TrackletMatching",
    "minSpeedSimilarity4TrackletMatching",
    "minBboxSizeSimilarity4TrackletMatching",
    "maxTrackletMatchingTimeSearchRange",
    "trajectoryProjectionProcessNoiseScale",
    "trajectoryProjectionMeasurementNoiseScale",
    "trackletSpacialSearchRegionScale",
];

/// The `TrajectoryManagement` group.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrajectoryConfig {
    /// `useUniqueID`: NVIDIA's switch for 64-bit ids. Ids here are always 64-bit; read and kept.
    pub use_unique_id: bool,
    /// `reidExtractionInterval`: a target's gallery takes a feature at most every this many detector
    /// frames plus one (0: every frame it is matched; -1: only the first).
    pub reid_extraction_interval: i32,
}

impl TrajectoryConfig {
    pub(super) fn apply(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "TrajectoryManagement";
        match e.key.as_str() {
            "useUniqueID" => self.use_unique_id = e.flag(s)?,
            "reidExtractionInterval" => {
                self.reid_extraction_interval = e
                    .value
                    .parse::<i32>()
                    .ok()
                    .filter(|&v| v >= -1)
                    .ok_or_else(|| e.bad(s, "a whole number from -1"))?;
            }
            key if REASSOCIATION_KEYS.contains(&key) => {
                return Err(e.unsupported(s, "re-association is not built yet"));
            }
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }
}
