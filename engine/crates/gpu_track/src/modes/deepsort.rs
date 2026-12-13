//! The `DeepSORT`-equivalent mode: the `NvSORT` cascade with a Mahalanobis gate, an appearance term in the
//! pair score and the aspect-ratio filter with height-proportional noise (plan 14 section 4.5).
//!
//! Written from NVIDIA's Gst-nvtracker documentation (`NvDeepSORT`: "the detection-target pair is gated
//! by the Mahalanobis distance of the detection to the target's predicted state and uncertainty
//! (`thresholdMahalanobis`)", the `ReID` similarity "the maximum cosine similarity between the
//! detection's feature and the target's gallery", the pair score "the weighted sum of `IoU`, size
//! similarity and `ReID` similarity", `DeepStream` 9.2) and the `DeepSORT` paper (Wojke, Bewley and
//! Paulus, ICIP 2017, arXiv 1703.07402, sections 2.2 and 2.3: the squared Mahalanobis distance and its
//! 95 % chi-square bound of 9.4877 for four degrees of freedom, the gallery of the last `budget`
//! features). The `DeepSORT` reference code (GPL-3.0) is not read or copied.
//!
//! The pair score is [`crate::assoc::ScoreRule`] with the appearance similarity in the slot the
//! visual tracker's similarity has in [`crate::sort::SortTracker`]: this mode has no visual tracker,
//! so the slot is free, and its weight and floor are `matchingScoreWeight4ReidSimilarity` and
//! `minMatchingScore4ReidSimilarity`. As in `DeepSORT`, only the first stage (confirmed detections
//! against validated targets) is gated and scored on appearance; the overlap-only stages that follow
//! are those of the cascade. There is no recovery stage and no visual tracker.

use std::sync::Arc;

use crate::BBox;
use crate::appearance::{Feature, GalleryRule};
use crate::assoc::{ScoreRule, iou, match_boxes, match_boxes_visual};
use crate::config::{MatcherType, TrackerConfig};
use crate::ids::IdSource;
use crate::kalman::EstimatorKind;
use crate::lifecycle::TargetState;
use crate::sort::{Detection, FrameResult};

use super::core::{Core, GallerySpec, Settings};
use super::{FeatureTracker, ModeError, check_features};

/// `DeepSORT`'s gate: the 95 % chi-square quantile for four degrees of freedom (paper, section 2.2;
/// Gst-nvtracker recalls it as the original value).
pub const DEEPSORT_GATE: f64 = 9.4877;

/// The settings of the mode beyond the tracker file's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeepSortParams {
    /// `reidFeatureSize`.
    pub feature_dim: usize,
    /// `reidHistorySize`: features kept per target.
    pub history: usize,
    /// `matchingScoreWeight4ReidSimilarity`: above zero, the mode being about appearance.
    pub weight_reid: f32,
    /// `minMatchingScore4ReidSimilarity`: a pair under it is refused.
    pub min_reid: f32,
    /// `thresholdMahalanobis`: a pair whose squared distance is over it is refused; `None` is off.
    pub mahalanobis: Option<f64>,
    /// `reidExtractionInterval`: a feature joins a target's gallery at most every this many frames
    /// plus one (0: every matched frame).
    pub gallery_interval: u32,
    /// `outputReidTensor`: a frame reports each target's feature and an ended target's gallery summary.
    pub output_tensor: bool,
}

impl DeepSortParams {
    /// Settings of a feature size and the appearance weight and floor, with `DeepSORT`'s gate and the
    /// documentation's default history (100) and interval (0).
    #[must_use]
    pub fn new(feature_dim: usize, weight_reid: f32, min_reid: f32) -> Self {
        Self {
            feature_dim,
            history: 100,
            weight_reid,
            min_reid,
            mahalanobis: Some(DEEPSORT_GATE),
            gallery_interval: 0,
            output_tensor: false,
        }
    }

    fn check(&self) -> Result<(), ModeError> {
        if self.feature_dim == 0 || self.history == 0 {
            return Err(ModeError::Setting(
                "feature size and history must be at least 1",
            ));
        }
        if !(self.weight_reid.is_finite() && self.weight_reid > 0.0) {
            return Err(ModeError::Setting("the appearance weight must be above 0"));
        }
        if !(0.0..=1.0).contains(&self.min_reid) {
            return Err(ModeError::Setting("the appearance floor is not in [0, 1]"));
        }
        if self
            .mahalanobis
            .is_some_and(|g| !(g.is_finite() && g > 0.0))
        {
            return Err(ModeError::Setting("the Mahalanobis gate must be above 0"));
        }
        Ok(())
    }
}

/// The tracker of one stream (or one class group of it).
#[derive(Debug)]
pub struct DeepSort {
    core: Core,
    params: DeepSortParams,
    /// The first stage's score, appearance in the visual slot.
    rule: ScoreRule,
    min_detector_confidence: f32,
    tentative_confidence: f32,
    min_tentative_iou: f32,
    min_iou: f32,
    min_iou_diff_for_new_target: f32,
}

/// The detections of a frame split by how the cascade uses them, and which have been taken.
struct Frame<'a> {
    detections: &'a [Detection],
    features: &'a [Option<Feature>],
    taken: Vec<bool>,
    matched: Vec<bool>,
}

impl DeepSort {
    /// A tracker with no targets, over the cascade's keys of `config`.
    ///
    /// # Errors
    /// [`ModeError::Setting`] for a file that does not ask for the cascade and the aspect-ratio filter
    /// (`associationMatcherType: 1`, `stateEstimatorType: 2` with `useAspectRatio: 1`) or for
    /// settings out of range.
    pub fn new(
        config: &TrackerConfig,
        params: DeepSortParams,
        ids: Arc<IdSource>,
    ) -> Result<Self, ModeError> {
        params.check()?;
        if config.association.matcher != MatcherType::Cascaded {
            return Err(ModeError::Setting(
                "the DeepSORT mode is the cascade: associationMatcherType 1",
            ));
        }
        let noise = config.noise_params();
        if noise.kind != EstimatorKind::RegularAspect {
            return Err(ModeError::Setting(
                "the DeepSORT mode needs the aspect-ratio filter: stateEstimatorType 2 with useAspectRatio 1",
            ));
        }
        if config.targets.max_targets_per_stream == 0 {
            return Err(ModeError::Setting("maxTargetsPerStream must be at least 1"));
        }
        let settings = Settings {
            noise,
            measurement_var: config.estimator.measurement_noise_detector,
            lifecycle: config.lifecycle_params(),
            max_targets: config.targets.max_targets_per_stream as usize,
            check_class_match: config.base.check_class_match,
            gallery: Some(GallerySpec {
                rule: GalleryRule::Max,
                capacity: params.history,
                dim: params.feature_dim,
                interval: params.gallery_interval,
            }),
            confirm_first_frame: false,
            output_tensor: params.output_tensor,
        };
        let a = &config.association;
        Ok(Self {
            core: Core::new(settings, ids),
            params,
            rule: ScoreRule {
                weight_visual: params.weight_reid,
                min_visual: params.min_reid,
                ..config.score_rule()
            },
            min_detector_confidence: config.base.min_detector_confidence,
            tentative_confidence: a.tentative_detector_confidence,
            min_tentative_iou: a.min_tentative_iou,
            min_iou: a.min_iou,
            min_iou_diff_for_new_target: config.targets.min_iou_diff_for_new_target,
        })
    }

    /// Targets held, those in shadow tracking and on probation included.
    #[must_use]
    pub fn live(&self) -> usize {
        self.core.live()
    }

    /// One frame the detector skipped: every target moves by its velocity, nothing is associated.
    pub fn step_predict_only(&mut self) -> FrameResult {
        self.core.step_predict_only()
    }

    /// The three stages of the cascade (`NvSORT`'s, with the first one's appearance and gate).
    fn cascade(&mut self, frame: &mut Frame<'_>) -> Result<(), ModeError> {
        let (floor, tentative) = (self.min_detector_confidence, self.tentative_confidence);
        let eligible = move |d: &Detection| d.confidence >= floor;
        let confirmed = move |d: &Detection| eligible(d) && d.confidence >= tentative;
        let columns = |frame: &Frame<'_>, keep: &dyn Fn(&Detection) -> bool| -> Vec<usize> {
            (0..frame.detections.len())
                .filter(|&j| !frame.taken[j] && keep(&frame.detections[j]))
                .collect()
        };
        let validated = self
            .core
            .in_state(|s| matches!(s, TargetState::Active | TargetState::Inactive));
        let cols = columns(frame, &confirmed);
        let pairs = self.first_stage(&validated, &cols, frame);
        self.apply(&pairs, frame)?;

        let active: Vec<usize> = self
            .core
            .in_state(|s| s == TargetState::Active)
            .into_iter()
            .filter(|&t| !frame.matched[t])
            .collect();
        let cols = columns(frame, &|d| eligible(d) && !confirmed(d));
        let pairs = self.overlap_stage(&active, &cols, self.min_tentative_iou, frame);
        self.apply(&pairs, frame)?;

        let probation: Vec<usize> = self
            .core
            .in_state(|s| s == TargetState::Tentative)
            .into_iter()
            .filter(|&t| !frame.matched[t])
            .collect();
        let cols = columns(frame, &confirmed);
        let pairs = self.overlap_stage(&probation, &cols, self.min_iou, frame);
        self.apply(&pairs, frame)
    }

    /// Validated targets against confirmed detections: overlap, size and appearance, gated.
    fn first_stage(
        &self,
        rows: &[usize],
        cols: &[usize],
        frame: &Frame<'_>,
    ) -> Vec<(usize, usize)> {
        let boxes = |idx: &[usize], of: &dyn Fn(usize) -> BBox| {
            idx.iter().map(|&i| of(i)).collect::<Vec<_>>()
        };
        let row_boxes = boxes(rows, &|t| self.core.tracks[t].kalman.bbox());
        let col_boxes = boxes(cols, &|j| frame.detections[j].bbox);
        let check = self.core.settings.check_class_match;
        let var = self.core.settings.measurement_var;
        let matching = match_boxes_visual(
            &self.rule,
            &row_boxes,
            &col_boxes,
            |r, c| {
                let track = &self.core.tracks[rows[r]];
                let det = &frame.detections[cols[c]];
                (!check || track.class_id == det.class_id)
                    && self.params.mahalanobis.is_none_or(|gate| {
                        track
                            .kalman
                            .gating_distance(det.bbox, var)
                            .is_some_and(|d| d <= gate)
                    })
            },
            |r, c| {
                let feature = frame.features[cols[c]].as_ref()?;
                self.core.tracks[rows[r]]
                    .gallery
                    .as_ref()?
                    .similarity(feature)
            },
        );
        matching
            .pairs
            .into_iter()
            .map(|(r, c)| (rows[r], cols[c]))
            .collect()
    }

    /// Targets against detections by overlap alone, at least `min_iou`.
    fn overlap_stage(
        &self,
        rows: &[usize],
        cols: &[usize],
        min_iou: f32,
        frame: &Frame<'_>,
    ) -> Vec<(usize, usize)> {
        let row_boxes: Vec<BBox> = rows
            .iter()
            .map(|&t| self.core.tracks[t].kalman.bbox())
            .collect();
        let col_boxes: Vec<BBox> = cols.iter().map(|&j| frame.detections[j].bbox).collect();
        let check = self.core.settings.check_class_match;
        let matching = match_boxes(
            &ScoreRule::iou_only(min_iou),
            &row_boxes,
            &col_boxes,
            |r, c| {
                !check || self.core.tracks[rows[r]].class_id == frame.detections[cols[c]].class_id
            },
        );
        matching
            .pairs
            .into_iter()
            .map(|(r, c)| (rows[r], cols[c]))
            .collect()
    }

    fn apply(&mut self, pairs: &[(usize, usize)], frame: &mut Frame<'_>) -> Result<(), ModeError> {
        for &(t, j) in pairs {
            self.core
                .matched(t, (j, &frame.detections[j]), frame.features[j].as_ref())?;
            frame.matched[t] = true;
            frame.taken[j] = true;
        }
        Ok(())
    }

    /// A detection the cascade left starts a target when it is confident and no existing target of
    /// its class overlaps it at `minIouDiff4NewTarget`.
    fn spawn(&mut self, frame: &Frame<'_>) -> Result<(), ModeError> {
        let floor = self.min_detector_confidence.max(self.tentative_confidence);
        let check = self.core.settings.check_class_match;
        for (j, det) in frame.detections.iter().enumerate() {
            if frame.taken[j] || det.confidence < floor {
                continue;
            }
            let overlaps = self
                .core
                .tracks
                .iter()
                .filter(|t| !check || t.class_id == det.class_id)
                .any(|t| iou(&t.kalman.bbox(), &det.bbox) >= self.min_iou_diff_for_new_target);
            if !overlaps && !self.core.create((j, det), frame.features[j].as_ref())? {
                break;
            }
        }
        Ok(())
    }
}

impl FeatureTracker for DeepSort {
    fn step_classes(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: impl Fn(i32) -> bool,
    ) -> Result<FrameResult, ModeError> {
        check_features(detections, features)?;
        self.core.begin_frame(ran);
        let mut frame = Frame {
            detections,
            features,
            taken: vec![false; detections.len()],
            matched: vec![false; self.core.tracks.len()],
        };
        self.cascade(&mut frame)?;
        let unmatched: Vec<usize> = (0..self.core.tracks.len())
            .filter(|&t| self.core.in_play[t] && !frame.matched[t])
            .collect();
        for t in unmatched {
            self.core.missed(t);
        }
        self.core.skip_out_of_play();
        self.spawn(&frame)?;
        Ok(self.core.finish())
    }
}
