//! The `NvSORT`-equivalent tracker: Kalman prediction, cascaded greedy association on box proximity,
//! and the target lifecycle, one call per frame.
//!
//! Written from the Gst-nvtracker documentation (`NvSORT`; Data Association, "cascaded"; Target
//! Management) and the SORT paper (Bewley et al. 2016). Where the documentation is silent the
//! choice is stated at the item and is a point for the black-box comparison on captured tracks
//! (plan section 9.3): a new target comes only from a confirmed detection; frames the detector
//! skipped only predict (no association, no ageing).

use crate::BBox;
use crate::assoc::{ScoreRule, iou, match_boxes};
use crate::config::{MatcherType, TrackerConfig};
use crate::kalman::BboxKalman;
use crate::lifecycle::{Lifecycle, Observation, TargetState};

/// One detection entering the tracker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// The box, in pixels of the displayed frame.
    pub bbox: BBox,
    /// The detector's class id.
    pub class_id: i32,
    /// The detector's confidence.
    pub confidence: f32,
}

/// An active target in one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetReport {
    /// The target id, from 1 in order of creation; never reused.
    pub id: u64,
    /// The class of the detection that created it.
    pub class_id: i32,
    /// The filter's box.
    pub bbox: BBox,
    /// The confidence of the last detection associated with it.
    pub confidence: f32,
    /// Frames since creation that carried detections.
    pub age: u32,
    /// The index (in the `step` call's slice) of the detection associated with it this frame;
    /// `None` on a frame without detections.
    pub detection: Option<usize>,
}

/// What a frame produced.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameResult {
    /// Every active target, in order of creation.
    pub reports: Vec<TargetReport>,
    /// Ids of targets that had been reported and ended in this frame, in order of creation.
    pub terminated: Vec<u64>,
}

#[derive(Debug)]
struct Target {
    id: u64,
    class_id: i32,
    confidence: f32,
    reported: bool,
    kalman: BboxKalman,
    lifecycle: Lifecycle,
}

/// The tracker of one stream.
#[derive(Debug)]
pub struct SortTracker {
    config: TrackerConfig,
    targets: Vec<Target>,
    matched_detection: Vec<Option<usize>>,
    next_id: u64,
}

impl SortTracker {
    /// A tracker with no targets.
    #[must_use]
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            targets: Vec::new(),
            matched_detection: Vec::new(),
            next_id: 1,
        }
    }

    /// Targets held, shadow-tracked ones included.
    #[must_use]
    pub fn live(&self) -> usize {
        self.targets.len()
    }

    /// One frame the detector ran on.
    pub fn step(&mut self, detections: &[Detection]) -> FrameResult {
        for t in &mut self.targets {
            t.kalman.predict();
        }
        self.matched_detection = self.associate(detections);
        let var = self.config.estimator.measurement_noise_detector;
        for (t, matched) in self.targets.iter_mut().zip(&self.matched_detection) {
            if let Some(d) = matched.and_then(|i| detections.get(i)) {
                t.kalman.update(d.bbox, var);
                t.confidence = d.confidence;
                t.lifecycle.step(Observation::Matched, None);
            } else {
                t.lifecycle.step(Observation::Missed, None);
            }
        }
        let terminated = self.remove_terminated();
        self.spawn(detections);
        self.report(terminated)
    }

    /// One frame the detector skipped: every target moves by its velocity, nothing is associated.
    pub fn step_predict_only(&mut self) -> FrameResult {
        for t in &mut self.targets {
            t.kalman.predict();
        }
        self.matched_detection = vec![None; self.targets.len()];
        self.report(Vec::new())
    }

    fn associate(&self, detections: &[Detection]) -> Vec<Option<usize>> {
        let mut matched = vec![None; self.targets.len()];
        let mut det_used = vec![false; detections.len()];
        let floor = self.config.base.min_detector_confidence;
        let tentative_below = self.config.association.tentative_detector_confidence;
        let eligible = |d: &Detection| d.confidence >= floor;
        let confirmed = |d: &Detection| eligible(d) && d.confidence >= tentative_below;
        let all_targets: Vec<usize> = (0..self.targets.len()).collect();
        let full = self.config.score_rule();
        match self.config.association.matcher {
            MatcherType::Greedy => {
                let cols: Vec<usize> = (0..detections.len())
                    .filter(|&i| eligible(&detections[i]))
                    .collect();
                self.run_stage(
                    &full,
                    &all_targets,
                    &cols,
                    detections,
                    &mut matched,
                    &mut det_used,
                );
            }
            MatcherType::Cascaded => {
                let cols = |pred: &dyn Fn(&Detection) -> bool, used: &[bool]| -> Vec<usize> {
                    (0..detections.len())
                        .filter(|&i| !used[i] && pred(&detections[i]))
                        .collect()
                };
                let validated: Vec<usize> =
                    self.targets_in(|s| matches!(s, TargetState::Active | TargetState::Inactive));
                self.run_stage(
                    &full,
                    &validated,
                    &cols(&confirmed, &det_used),
                    detections,
                    &mut matched,
                    &mut det_used,
                );
                let tentative = |d: &Detection| eligible(d) && !confirmed(d);
                let active: Vec<usize> = self
                    .targets_in(|s| s == TargetState::Active)
                    .into_iter()
                    .filter(|&i| matched[i].is_none())
                    .collect();
                let rule = ScoreRule::iou_only(self.config.association.min_tentative_iou);
                self.run_stage(
                    &rule,
                    &active,
                    &cols(&tentative, &det_used),
                    detections,
                    &mut matched,
                    &mut det_used,
                );
                let probation: Vec<usize> = self
                    .targets_in(|s| s == TargetState::Tentative)
                    .into_iter()
                    .filter(|&i| matched[i].is_none())
                    .collect();
                let rule = ScoreRule::iou_only(self.config.association.min_iou);
                self.run_stage(
                    &rule,
                    &probation,
                    &cols(&confirmed, &det_used),
                    detections,
                    &mut matched,
                    &mut det_used,
                );
            }
        }
        matched
    }

    fn targets_in(&self, pred: impl Fn(TargetState) -> bool) -> Vec<usize> {
        (0..self.targets.len())
            .filter(|&i| pred(self.targets[i].lifecycle.state()))
            .collect()
    }

    fn run_stage(
        &self,
        rule: &ScoreRule,
        rows: &[usize],
        cols: &[usize],
        detections: &[Detection],
        matched: &mut [Option<usize>],
        det_used: &mut [bool],
    ) {
        let target_boxes: Vec<BBox> = rows
            .iter()
            .map(|&i| self.targets[i].kalman.bbox())
            .collect();
        let det_boxes: Vec<BBox> = cols.iter().map(|&j| detections[j].bbox).collect();
        let check = self.config.base.check_class_match;
        let result = match_boxes(rule, &target_boxes, &det_boxes, |r, c| {
            !check || self.targets[rows[r]].class_id == detections[cols[c]].class_id
        });
        for (r, c) in result.pairs {
            matched[rows[r]] = Some(cols[c]);
            det_used[cols[c]] = true;
        }
    }

    fn remove_terminated(&mut self) -> Vec<u64> {
        let mut ended = Vec::new();
        let mut keep = Vec::with_capacity(self.targets.len());
        self.targets.retain(|t| {
            let gone = t.lifecycle.state() == TargetState::Terminated;
            if gone && t.reported {
                ended.push(t.id);
            }
            keep.push(!gone);
            !gone
        });
        let mut flags = keep.into_iter();
        self.matched_detection
            .retain(|_| flags.next().unwrap_or(false));
        ended
    }

    fn spawn(&mut self, detections: &[Detection]) {
        let floor = self
            .config
            .base
            .min_detector_confidence
            .max(self.config.association.tentative_detector_confidence);
        let used: Vec<usize> = self.matched_detection.iter().flatten().copied().collect();
        for (i, d) in detections.iter().enumerate() {
            if d.confidence < floor || used.contains(&i) {
                continue;
            }
            if self.targets.len() >= self.config.targets.max_targets_per_stream as usize {
                break;
            }
            if self.overlaps_existing(d) {
                continue;
            }
            self.create(d, i);
        }
    }

    fn overlaps_existing(&self, d: &Detection) -> bool {
        let check = self.config.base.check_class_match;
        let limit = self.config.targets.min_iou_diff_for_new_target;
        self.targets
            .iter()
            .filter(|t| !check || t.class_id == d.class_id)
            .any(|t| iou(&t.kalman.bbox(), &d.bbox) >= limit)
    }

    fn create(&mut self, d: &Detection, index: usize) {
        let noise = self.config.noise_params();
        let var = self.config.estimator.measurement_noise_detector;
        let lifecycle = Lifecycle::new(self.config.lifecycle_params());
        self.targets.push(Target {
            id: self.next_id,
            class_id: d.class_id,
            confidence: d.confidence,
            reported: false,
            kalman: BboxKalman::initiate(d.bbox, noise, var),
            lifecycle,
        });
        self.matched_detection.push(Some(index));
        self.next_id += 1;
    }

    fn report(&mut self, terminated: Vec<u64>) -> FrameResult {
        let mut reports = Vec::new();
        for (t, detection) in self.targets.iter_mut().zip(&self.matched_detection) {
            if t.lifecycle.state() == TargetState::Active {
                t.reported = true;
                reports.push(TargetReport {
                    id: t.id,
                    class_id: t.class_id,
                    bbox: t.kalman.bbox(),
                    confidence: t.confidence,
                    age: t.lifecycle.age(),
                    detection: *detection,
                });
            }
        }
        FrameResult {
            reports,
            terminated,
        }
    }
}
