//! The `BoT-SORT` mode: `ByteTrack`'s two passes with a cost that fuses overlap and appearance
//! (plan 14 section 4.5).
//!
//! Ported from `BoT-SORT` (Aharon, Orfaig and Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian
//! Tracking", arXiv 2206.14651), repository <https://github.com/NirAharon/BoT-SORT>, MIT, Copyright (c)
//! 2022 Nir Aharon, commit `251985436d6712aaf682aaaf5f71edb4987224bd`: `tracker/bot_sort.py`
//! (`BoTSORT.update`, `STrack.update_features`), `tracker/matching.py` (`embedding_distance`,
//! `fuse_score`) and the defaults of `tools/track.py` (`track_high_thresh` 0.6, `track_low_thresh` 0.1,
//! `new_track_thresh` 0.7, `match_thresh` 0.8, `proximity_thresh` 0.5, `appearance_thresh` 0.25,
//! `track_buffer` 30). Changes from the reference:
//!
//! - the filter is [`crate::kalman`]'s eight-state `REGULAR` filter, `{x, y, w, h, dx, dy, dw, dh}`
//!   with `(x, y)` the corner and the noise proportional to the box height; the reference keeps the
//!   centre and scales the noise of `x` and `w` by the width, and zeroes the size velocities of a
//!   target in shadow tracking before predicting;
//! - camera motion compensation is not built (plan 14 gap G11), which is the reference's `none` method;
//! - a target is reported once its second sighting has confirmed it, as in `ByteTrack` and as the
//!   commented-out filter in the reference's `update` has it (its live line reports a new target at
//!   once);
//! - the pass thresholds and lifecycle are those of [`super::bytetrack`].
//!
//! The cost of the first and third passes is `min(1 - IoU * score, appearance)` where the appearance
//! cost is half the cosine distance between the target's smoothed feature and the detection's
//! feature, forced to 1 when it is over `appearance_thresh` or when the pair's `1 - IoU` is over
//! `proximity_thresh`. A pair without a feature on either side has the overlap cost alone.

use std::sync::Arc;

use crate::appearance::{BOT_SORT_ALPHA, Feature, GalleryRule};
use crate::ids::IdSource;
use crate::kalman::{EstimatorKind, NoiseParams};
use crate::lifecycle::LifecycleParams;
use crate::sort::{Detection, FrameResult};

use super::core::{Core, GallerySpec, HEIGHT_NOISE, Settings, Track};
use super::two_stage::{Thresholds, TwoStage, fused_iou_cost, iou_distance};
use super::{FeatureTracker, ModeError, check_features};

/// The settings of the mode; [`Default`] is the reference's, without appearance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BotSortParams {
    /// `track_high_thresh`: a detection scoring at least this is confident.
    pub track_high_thresh: f32,
    /// `track_low_thresh`: a detection over this and under `track_high_thresh` is weak.
    pub track_low_thresh: f32,
    /// `new_track_thresh`: a confident detection must score this to start a target.
    pub new_track_thresh: f32,
    /// `match_thresh`: the limit of the first pass's cost.
    pub match_thresh: f32,
    /// The limit of the weak pass's cost, `1 - IoU` (0.5, fixed in the reference).
    pub second_match_thresh: f32,
    /// The limit of the cost for a target on probation (0.7, fixed in the reference).
    pub unconfirmed_match_thresh: f32,
    /// `proximity_thresh`: appearance counts only for a pair whose `1 - IoU` is at most this.
    pub proximity_thresh: f32,
    /// `appearance_thresh`: appearance counts only for a pair whose cost, half the cosine distance, is at most this.
    pub appearance_thresh: f32,
    /// The smoothing of a target's feature, `alpha` of the paper's moving average.
    pub alpha: f32,
    /// The feature size when appearance is used (`with_reid`); `None` runs on overlap alone and then
    /// no detection may come with a feature.
    pub feature_dim: Option<usize>,
    /// The lifecycle, as [`super::bytetrack::ByteTrackParams::lifecycle`].
    pub lifecycle: LifecycleParams,
    /// Targets held at most.
    pub max_targets: usize,
    /// `checkClassMatch`: a target and a detection of two classes never match.
    pub check_class_match: bool,
    /// `outputReidTensor`: a frame reports each target's feature and an ended target's gallery summary.
    pub output_tensor: bool,
}

impl Default for BotSortParams {
    fn default() -> Self {
        Self {
            track_high_thresh: 0.6,
            track_low_thresh: 0.1,
            new_track_thresh: 0.7,
            match_thresh: 0.8,
            second_match_thresh: 0.5,
            unconfirmed_match_thresh: 0.7,
            proximity_thresh: 0.5,
            appearance_thresh: 0.25,
            alpha: BOT_SORT_ALPHA,
            feature_dim: None,
            lifecycle: super::bytetrack::ByteTrackParams::default().lifecycle,
            max_targets: 512,
            check_class_match: true,
            output_tensor: false,
        }
    }
}

/// The tracker of one stream (or one class group of it).
#[derive(Debug)]
pub struct BotSort {
    inner: TwoStage,
    params: BotSortParams,
}

impl BotSort {
    /// A tracker with no targets.
    ///
    /// # Errors
    /// [`ModeError::Setting`] for thresholds that are not scores in order, an `alpha` outside `[0, 1)`
    /// or no room for a target.
    pub fn new(params: BotSortParams, ids: Arc<IdSource>) -> Result<Self, ModeError> {
        let thresholds = Thresholds {
            high: params.track_high_thresh,
            low: params.track_low_thresh,
            new_track: params.new_track_thresh,
            first_match: params.match_thresh,
            second_match: params.second_match_thresh,
            unconfirmed_match: params.unconfirmed_match_thresh,
        };
        thresholds.check()?;
        for value in [params.proximity_thresh, params.appearance_thresh] {
            if !(0.0..=1.0).contains(&value) {
                return Err(ModeError::Setting(
                    "a proximity or appearance threshold is not in [0, 1]",
                ));
            }
        }
        if params.max_targets == 0 {
            return Err(ModeError::Setting("max_targets must be at least 1"));
        }
        let gallery = params.feature_dim.map(|dim| GallerySpec {
            rule: GalleryRule::Ema {
                alpha: params.alpha,
            },
            capacity: 1,
            dim,
            interval: 0,
        });
        let settings = Settings {
            noise: NoiseParams {
                kind: EstimatorKind::Regular,
                process_loc: 0.0,
                process_size: 0.0,
                process_vel: 0.0,
                height: Some(HEIGHT_NOISE),
            },
            measurement_var: 0.0,
            lifecycle: params.lifecycle,
            max_targets: params.max_targets,
            check_class_match: params.check_class_match,
            gallery,
            confirm_first_frame: true,
            output_tensor: params.output_tensor,
        };
        let mode = Self {
            inner: TwoStage {
                core: Core::new(settings, ids),
                thresholds,
            },
            params,
        };
        // A smoothing outside [0, 1) is the gallery's refusal; surface it now, not on the first feature.
        if let Some(dim) = params.feature_dim {
            crate::appearance::Gallery::new(
                GalleryRule::Ema {
                    alpha: params.alpha,
                },
                1,
                dim,
            )
            .map_err(ModeError::Feature)?;
        }
        Ok(mode)
    }

    /// Targets held, those in shadow tracking and on probation included.
    #[must_use]
    pub fn live(&self) -> usize {
        self.inner.core.live()
    }

    /// One frame the detector skipped: every target moves by its velocity, nothing is associated.
    pub fn step_predict_only(&mut self) -> FrameResult {
        self.inner.core.step_predict_only()
    }
}

impl FeatureTracker for BotSort {
    fn step_classes(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: impl Fn(i32) -> bool,
    ) -> Result<FrameResult, ModeError> {
        check_features(detections, features)?;
        if self.params.feature_dim.is_none() && features.iter().any(Option::is_some) {
            return Err(ModeError::UnexpectedFeature);
        }
        let (proximity, floor) = (self.params.proximity_thresh, self.params.appearance_thresh);
        self.inner
            .step_classes(detections, features, ran, &|track, det, feature| {
                fused_cost(track, det, feature, proximity, floor)
            })
    }
}

/// `min(fused overlap cost, appearance cost)` of the module notes.
fn fused_cost(
    track: &Track,
    det: &Detection,
    feature: Option<&Feature>,
    proximity: f32,
    floor: f32,
) -> f32 {
    let overlap = fused_iou_cost(track, det);
    let near = iou_distance(&track.kalman.bbox(), &det.bbox) <= proximity;
    let appearance = feature
        .zip(track.gallery.as_ref())
        .and_then(|(f, gallery)| gallery.similarity(f))
        .map(|cosine| (1.0 - cosine).max(0.0) / 2.0)
        .filter(|&cost| near && cost <= floor);
    appearance.map_or(overlap, |cost| overlap.min(cost))
}
