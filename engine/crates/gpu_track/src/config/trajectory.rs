//! The `TrajectoryManagement` group: `useUniqueID`, `reidExtractionInterval` and the keys of target
//! re-association (plan 14 section 4.2a).
//!
//! Key names, meanings, ranges and defaults are those of the key table of NVIDIA's Gst-nvtracker
//! documentation ("Trajectory Management", `DeepStream` 9.2, read 12 Dec 2026); the page documents
//! the keys, not the algorithm, which `crate::reassoc` writes from their meaning.

use super::entry::{Entry, refusal};
use super::reid::ReidConfig;
use super::{ConfigError, ReidType};

/// The `TrajectoryManagement` group.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryConfig {
    /// `useUniqueID`: NVIDIA's switch for 64-bit ids. Ids here are always 64-bit; read and kept.
    pub use_unique_id: bool,
    /// `reidExtractionInterval`: a target's gallery takes a feature at most every this many detector
    /// frames plus one (0: every frame it is matched; -1: only the first).
    pub reid_extraction_interval: i32,
    /// `enableReAssoc`: a lost target is looked for among the targets that appear later.
    pub enable_reassoc: bool,
    /// `minMatchingScore4Overall`: smallest total score of a re-association.
    pub min_overall: f32,
    /// `minTrackletMatchingScore`: smallest tracklet similarity, the mean `IoU` of the projected and the
    /// observed boxes.
    pub min_tracklet_score: f32,
    /// `minMatchingScore4ReidSimilarity`: smallest appearance similarity of a re-association that uses
    /// appearance (`reidType` 2 or 3).
    pub min_reid_similarity: f32,
    /// `matchingScoreWeight4TrackletSimilarity`.
    pub weight_tracklet: f32,
    /// `matchingScoreWeight4ReidSimilarity`.
    pub weight_reid: f32,
    /// `minTrajectoryLength4Projection`: frames of life a target needs to be projected.
    pub min_trajectory_length: u32,
    /// `prepLength4TrajectoryProjection`: the last this many observed boxes are what the projection
    /// is made from.
    pub prep_length: u32,
    /// `trajectoryProjectionLength`: frames a lost target's path is projected.
    pub projection_length: u32,
    /// `maxAngle4TrackletMatching`: largest difference of the directions of motion, in degrees.
    pub max_angle: u32,
    /// `minSpeedSimilarity4TrackletMatching`: smaller speed over larger speed.
    pub min_speed_similarity: f32,
    /// `minBboxSizeSimilarity4TrackletMatching`.
    pub min_bbox_size_similarity: f32,
    /// `maxTrackletMatchingTimeSearchRange`: detector frames after a target ends in which its tracklet
    /// can still take a reappearing target.
    pub max_time_search_range: u32,
    /// `trajectoryProjectionProcessNoiseScale`: the projection's process noise, as a multiple of the
    /// state estimator's.
    pub process_noise_scale: f64,
    /// `trajectoryProjectionMeasurementNoiseScale`.
    pub measurement_noise_scale: f64,
    /// `trackletSpacialSearchRegionScale`: the projected box grown by this multiple of its size on
    /// each side is where a reappearing target's centre may be.
    pub spatial_search_region_scale: f32,
}

impl Default for TrajectoryConfig {
    /// The key table's defaults.
    fn default() -> Self {
        Self {
            use_unique_id: false,
            reid_extraction_interval: 0,
            enable_reassoc: false,
            min_overall: 0.4,
            min_tracklet_score: 0.4,
            min_reid_similarity: 0.8,
            weight_tracklet: 1.0,
            weight_reid: 0.0,
            min_trajectory_length: 20,
            prep_length: 10,
            projection_length: 90,
            max_angle: 40,
            min_speed_similarity: 0.3,
            min_bbox_size_similarity: 0.6,
            max_time_search_range: 20,
            process_noise_scale: 1.0,
            measurement_noise_scale: 1.0,
            spatial_search_region_scale: 0.0,
        }
    }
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
            "enableReAssoc" => self.enable_reassoc = e.flag(s)?,
            "minMatchingScore4Overall" => self.min_overall = e.unit(s)?,
            "minTrackletMatchingScore" => self.min_tracklet_score = e.unit(s)?,
            "minMatchingScore4ReidSimilarity" => self.min_reid_similarity = e.unit(s)?,
            "matchingScoreWeight4TrackletSimilarity" => self.weight_tracklet = e.unit(s)?,
            "matchingScoreWeight4ReidSimilarity" => self.weight_reid = e.unit(s)?,
            "minTrajectoryLength4Projection" => self.min_trajectory_length = e.count(s)?,
            "prepLength4TrajectoryProjection" => self.prep_length = e.count(s)?,
            "trajectoryProjectionLength" => self.projection_length = e.count(s)?,
            "maxAngle4TrackletMatching" => {
                self.max_angle = Some(e.count(s)?)
                    .filter(|&degrees| degrees <= 180)
                    .ok_or_else(|| e.bad(s, "a whole number of degrees from 0 to 180"))?;
            }
            "minSpeedSimilarity4TrackletMatching" => self.min_speed_similarity = e.unit(s)?,
            "minBboxSizeSimilarity4TrackletMatching" => {
                self.min_bbox_size_similarity = e.unit(s)?;
            }
            "maxTrackletMatchingTimeSearchRange" => self.max_time_search_range = e.count(s)?,
            "trajectoryProjectionProcessNoiseScale" => self.process_noise_scale = e.variance(s)?,
            "trajectoryProjectionMeasurementNoiseScale" => {
                self.measurement_noise_scale = e.variance(s)?;
            }
            "trackletSpacialSearchRegionScale" => self.spatial_search_region_scale = e.weight(s)?,
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }

    /// Refuses a combination of keys that would have no effect or could match nothing, which a file can
    /// only ask for by mistake (the keys are read one by one, so the combination is known at the end).
    pub(super) fn check(&self, reid: &ReidConfig) -> Result<(), ConfigError> {
        let s = "TrajectoryManagement";
        if reid.reid_type.reassociates() && !self.enable_reassoc {
            return Err(refusal(
                "ReID",
                "reidType",
                if reid.reid_type == ReidType::Both {
                    "3"
                } else {
                    "2"
                },
                "appearance in re-association needs enableReAssoc: 1 in TrajectoryManagement",
            ));
        }
        if self.weight_reid > 0.0 && !reid.reid_type.reassociates() {
            return Err(refusal(
                s,
                "matchingScoreWeight4ReidSimilarity",
                &self.weight_reid.to_string(),
                "the ReID term of re-association needs reidType 2 or 3",
            ));
        }
        if self.enable_reassoc && self.weight_tracklet <= 0.0 && self.weight_reid <= 0.0 {
            return Err(refusal(
                s,
                "matchingScoreWeight4TrackletSimilarity",
                &self.weight_tracklet.to_string(),
                "both weights of the re-association score are 0, so no pair could score",
            ));
        }
        Ok(())
    }

    /// Detector frames a target that ended stays held for re-association: 0 when the switch is off.
    #[must_use]
    pub fn hold_frames(&self) -> u32 {
        if self.enable_reassoc {
            self.max_time_search_range
        } else {
            0
        }
    }
}
