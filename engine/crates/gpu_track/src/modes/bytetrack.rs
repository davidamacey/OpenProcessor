//! The `ByteTrack` mode: every detection above a low floor is used, the confident ones first and the
//! weak ones for the targets they left unmatched (plan 14 section 4.5).
//!
//! Ported from `ByteTrack` (Zhang, Sun, Jiang, Yu, Weng, Yuan, Luo, Liu and Wang, "`ByteTrack`:
//! Multi-Object Tracking by Associating Every Detection Box", ECCV 2022, arXiv 2110.06864), repository
//! <https://github.com/ifzhang/ByteTrack>, MIT, Copyright (c) 2021 Yifu Zhang, commit
//! `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99`: `yolox/tracker/byte_tracker.py` (`BYTETracker.update`),
//! `matching.py` (`fuse_score`, `linear_assignment`) and the defaults of `tools/demo_track.py`
//! (`track_thresh` 0.5, `track_buffer` 30, `match_thresh` 0.8). Changes: the association is in
//! `modes/two_stage.rs` so `BoT-SORT` shares it; the filter is [`crate::kalman`]'s aspect-ratio filter
//! with the same constants (the reference zeroes the height velocity of a target in shadow tracking
//! before predicting, which the filter's interface has no way to do); the lifecycle is
//! [`crate::lifecycle`] (probation of one match, the lost-track buffer is `max_shadow_tracking_age`);
//! the boundary of the thresholds is stated at [`ByteTrackParams`].

use std::sync::Arc;

use crate::ids::IdSource;
use crate::kalman::{EstimatorKind, NoiseParams};
use crate::lifecycle::LifecycleParams;
use crate::sort::{Detection, FrameResult};

use super::ModeError;
use super::core::{Core, HEIGHT_NOISE, Settings};
use super::two_stage::{Thresholds, TwoStage, fused_iou_cost};

/// The settings of the mode; [`Default`] is the reference's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ByteTrackParams {
    /// `track_thresh`: a detection scoring at least this is confident. The reference's `scores >
    /// track_thresh` leaves a score of exactly this in neither pass; here it is confident.
    pub track_thresh: f32,
    /// The weak floor, 0.1 in the reference: a detection scoring over it and under `track_thresh` is weak.
    pub low_thresh: f32,
    /// A confident detection must score this to start a target (`track_thresh + 0.1` in the reference).
    pub new_track_thresh: f32,
    /// `match_thresh`: the limit of the first pass's cost, `1 - IoU * score`.
    pub match_thresh: f32,
    /// The limit of the weak pass's cost, `1 - IoU` (0.5, fixed in the reference).
    pub second_match_thresh: f32,
    /// The limit of the cost for a target on probation (0.7, fixed in the reference).
    pub unconfirmed_match_thresh: f32,
    /// The lifecycle: a target is confirmed by its second sighting (`probation_age` 1), ends at once
    /// when it misses its second frame (`early_termination_age` 1) and is kept `track_buffer`
    /// (`max_shadow_tracking_age`, 30) frames after its last sighting.
    pub lifecycle: LifecycleParams,
    /// Targets held at most (`maxTargetsPerStream`).
    pub max_targets: usize,
    /// `checkClassMatch`: a target and a detection of two classes never match.
    pub check_class_match: bool,
}

impl Default for ByteTrackParams {
    fn default() -> Self {
        Self {
            track_thresh: 0.5,
            low_thresh: 0.1,
            new_track_thresh: 0.6,
            match_thresh: 0.8,
            second_match_thresh: 0.5,
            unconfirmed_match_thresh: 0.7,
            lifecycle: LifecycleParams {
                probation_age: 1,
                early_termination_age: 1,
                max_shadow_tracking_age: 30,
                min_tracker_confidence: 0.0,
                age_skipped_frames: false,
            },
            max_targets: 512,
            check_class_match: true,
        }
    }
}

/// The tracker of one stream (or one class group of it).
#[derive(Debug)]
pub struct ByteTrack {
    inner: TwoStage,
}

impl ByteTrack {
    /// A tracker with no targets.
    ///
    /// # Errors
    /// [`ModeError::Setting`] for thresholds that are not scores in order, or no room for a target.
    pub fn new(params: ByteTrackParams, ids: Arc<IdSource>) -> Result<Self, ModeError> {
        let thresholds = Thresholds {
            high: params.track_thresh,
            low: params.low_thresh,
            new_track: params.new_track_thresh,
            first_match: params.match_thresh,
            second_match: params.second_match_thresh,
            unconfirmed_match: params.unconfirmed_match_thresh,
        };
        thresholds.check()?;
        if params.max_targets == 0 {
            return Err(ModeError::Setting("max_targets must be at least 1"));
        }
        let settings = Settings {
            noise: NoiseParams {
                kind: EstimatorKind::RegularAspect,
                process_loc: 0.0,
                process_size: 0.0,
                process_vel: 0.0,
                height: Some(HEIGHT_NOISE),
            },
            measurement_var: 0.0,
            lifecycle: params.lifecycle,
            max_targets: params.max_targets,
            check_class_match: params.check_class_match,
            gallery: None,
            confirm_first_frame: true,
            output_tensor: false,
        };
        Ok(Self {
            inner: TwoStage {
                core: Core::new(settings, ids),
                thresholds,
            },
        })
    }

    /// Targets held, those in shadow tracking and on probation included.
    #[must_use]
    pub fn live(&self) -> usize {
        self.inner.core.live()
    }

    /// One frame the detector ran on.
    ///
    /// # Errors
    /// [`ModeError::Assignment`] when the assignment refuses its costs (a defect).
    pub fn step(&mut self, detections: &[Detection]) -> Result<FrameResult, ModeError> {
        self.step_classes(detections, |_| true)
    }

    /// As [`Self::step`] on a frame only some detectors ran on: a target of a class none ran on is
    /// handled as on a skipped frame.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_classes(
        &mut self,
        detections: &[Detection],
        ran: impl Fn(i32) -> bool,
    ) -> Result<FrameResult, ModeError> {
        let features = vec![None; detections.len()];
        self.inner
            .step_classes(detections, &features, ran, &|track, det, _| {
                fused_iou_cost(track, det)
            })
    }

    /// One frame the detector skipped: every target moves by its velocity, nothing is associated.
    pub fn step_predict_only(&mut self) -> FrameResult {
        self.inner.core.step_predict_only()
    }
}
