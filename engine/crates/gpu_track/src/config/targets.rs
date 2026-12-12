//! The `TargetManagement` group, and the recovery stage's switches (not file keys).

use super::ConfigError;
use super::entry::Entry;

/// The `TargetManagement` group.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetManagement {
    /// `enableBboxUnClipping`. Read and kept; the `NvSORT`-equivalent does not apply it.
    pub enable_bbox_unclipping: bool,
    /// `maxTargetsPerStream`: a new detection is discarded at the cap, shadow targets included.
    pub max_targets_per_stream: u32,
    /// `minIouDiff4NewTarget`: a new detection overlapping a target at least this much is discarded.
    pub min_iou_diff_for_new_target: f32,
    /// `minTrackerConfidence`: below it a visually tracked target goes to shadow mode.
    pub min_tracker_confidence: f32,
    /// `probationAge`.
    pub probation_age: u32,
    /// `maxShadowTrackingAge`.
    pub max_shadow_tracking_age: u32,
    /// `earlyTerminationAge`.
    pub early_termination_age: u32,
    /// `searchRegionPaddingScale`: the visual tracker's search region is the box grown by this
    /// multiple of `sqrt(w * h)` in each direction of size.
    pub search_region_padding_scale: u32,
    /// Whether a frame the detector skipped counts toward a target's age (not a file key).
    pub age_skipped_frames: bool,
    /// The recovery stage after the cascade (not file keys; see `sort`).
    pub recovery: Recovery,
}

/// The tracker's recovery stage (`sort`): what may give a confirmed detection the cascade left over
/// to a validated target before it may start a new one. Not file keys; both rules off by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Recovery {
    /// A target it overlaps at `minMatchingScore4TentativeIou`, on overlap alone.
    pub by_overlap: bool,
    /// A target the detector missed, where the target was last seen: overlap at
    /// `minMatchingScore4Iou` with the size-similarity floor.
    pub where_last_seen: bool,
    /// The most detector frames a target may have gone without a detection and still be
    /// recovered; one missed for longer is left to the cascade's visual floor, as another object
    /// at the same place is then likelier than the target.
    pub max_age: u32,
}

/// [`Recovery::max_age`] by default: 15 detector frames, `ByteTrack`'s lost-track buffer of 30 frames
/// at detector interval 1.
pub const RECOVERY_MAX_AGE: u32 = 15;

impl Default for Recovery {
    fn default() -> Self {
        Self {
            by_overlap: false,
            where_last_seen: false,
            max_age: RECOVERY_MAX_AGE,
        }
    }
}

impl Default for TargetManagement {
    fn default() -> Self {
        Self {
            enable_bbox_unclipping: false,
            max_targets_per_stream: 30,
            min_iou_diff_for_new_target: 0.5,
            min_tracker_confidence: 0.6,
            probation_age: 5,
            max_shadow_tracking_age: 38,
            early_termination_age: 2,
            search_region_padding_scale: 1,
            age_skipped_frames: false,
            recovery: Recovery::default(),
        }
    }
}

impl TargetManagement {
    pub(super) fn apply(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "TargetManagement";
        let t = self;
        match e.key.as_str() {
            "enableBboxUnClipping" => t.enable_bbox_unclipping = e.flag(s)?,
            "maxTargetsPerStream" => {
                t.max_targets_per_stream = e.count(s)?;
                if t.max_targets_per_stream == 0 {
                    return Err(e.bad(s, "a whole number from 1"));
                }
            }
            "minIouDiff4NewTarget" => t.min_iou_diff_for_new_target = e.unit(s)?,
            "minTrackerConfidence" => t.min_tracker_confidence = e.unit(s)?,
            "probationAge" => t.probation_age = e.count(s)?,
            "maxShadowTrackingAge" => t.max_shadow_tracking_age = e.count(s)?,
            "earlyTerminationAge" => t.early_termination_age = e.count(s)?,
            "searchRegionPaddingScale" => {
                t.search_region_padding_scale = e.count(s)?;
                if !(1..=3).contains(&t.search_region_padding_scale) {
                    return Err(e.bad(s, "a whole number from 1 to 3"));
                }
            }
            // Ids are deterministic here, and the output options are debugging aids.
            "preserveStreamUpdateOrder"
            | "outputTerminatedTracks"
            | "outputShadowTracks"
            | "outputVisibility"
            | "terminatedTrackFilename" => {}
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }
}
