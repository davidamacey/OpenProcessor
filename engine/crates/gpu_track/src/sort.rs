//! The tracker: Kalman prediction, cascaded greedy association, and the target lifecycle, one call
//! per frame; the `NvSORT`-equivalent with no visual tracker, the `NvDCF`-equivalent with one.
//!
//! Written from the Gst-nvtracker documentation (`NvSORT` and `NvDCF`; Data Association,
//! "cascaded"; State Estimation; Target Management) and the SORT paper (Bewley et al. 2016). Where
//! the documentation is silent the choice is stated at the item and is a point for the black-box
//! comparison on captured tracks (plan section 9.3): a new target comes only from a confirmed
//! detection; frames the detector skipped only predict (no association, no ageing).
//!
//! With a [`Visual`] tracker ([`SortTracker::step_with`]) every frame also localizes each target
//! visually: the answer is a second measurement for the Kalman filter (variance
//! `measurementNoiseVar4Tracker`, used when the confidence reaches `minTrackerConfidence`), the
//! response at a detection is the visual similarity of a target-detection pair, and a target the
//! detector missed stays active while the visual tracker is confident, going inactive (shadow
//! mode) when it is not. The filters learn on the box the frame settled on, for targets matched to
//! a detection or tracked with confidence.
//!
//! Two rules of this tracker's own, each a `TargetManagement` field and not a file key (the
//! documentation names no such rule; the face-track splits of the video gate's dumps show the need,
//! plan 05 section 3.5):
//!
//! - **Recovery by overlap** (`recovery.by_overlap`): after the cascade, a confirmed detection left
//!   over goes to a validated (active or inactive) target it overlaps at
//!   `minMatchingScore4TentativeIou`, on overlap alone, before it may start a new target. The
//!   cascade's first stage refuses a pair whose visual similarity is under its floor however much
//!   the boxes overlap; under `minIouDiff4NewTarget` the detection then started a second target
//!   on the same object while the first went on, reported on its visual confidence alone.
//! - **Recovery where last seen** (`recovery.where_last_seen`): the same stage also scores a
//!   target the detector missed on the box it was last matched to, at `minMatchingScore4Iou` with the size
//!   similarity floor, the observation-centric recovery of OC-SORT (Cao et al., CVPR 2023): the
//!   prediction of a target in shadow tracking runs on at its last velocity and leaves the object,
//!   which reappears where it was. A target recovered so has its filter started again at the
//!   detection, as the drifted state is not a prediction of it.
//!
//! The recovery stage takes only targets the detector missed for at most `recovery.max_age`
//! detector frames (`ByteTrack`'s lost-track buffer, Zhang et al., ECCV 2022: 30 frames): later,
//! another person at the same place is likelier than the target, and the first stage's visual
//! floor is left to decide.
//!
//! With appearance on (`reidType` 1 or 3, `SortTracker::step_features`) every target keeps a gallery of
//! the features of its matched detections (`reidHistorySize`, one every `reidExtractionInterval + 1`
//! detector frames), the maximum cosine similarity to it is a term of the full-score stage's pair score
//! (`NvDeepSORT`'s, Gst-nvtracker documentation), and with `outputReidTensor` each reported target's
//! feature and each ended target's gallery summary come back in the [`FrameResult`]. A group with no
//! appearance feature runs exactly the code above.
//!
//! With `enableReAssoc` (`crate::reassoc`, plan 14 section 4.2a) a reported target the detector loses
//! leaves a tracklet, its projected path; a target validated later is checked against the tracklets and,
//! where one matches, takes its id (the new target's own id was never reported) and the galleries merge.
//! A target that ends while a tracklet holds it is reported ended only when the tracklet is released,
//! `maxTrackletMatchingTimeSearchRange` detector frames after the end, so a reappearing target never
//! finds its id already closed. The recovery stage runs first, and re-association sees what it left.

mod reid;

pub use reid::{ReidInputError, StepError};

use crate::BBox;
use crate::appearance::Feature;
use crate::assoc::{Candidate, ScoreRule, greedy_match, iou, match_boxes_reid, size_similarity};
use crate::config::{MatcherType, TrackerConfig};
use crate::ids::IdSource;
use crate::kalman::BboxKalman;
use crate::lifecycle::{Lifecycle, Observation, TargetState};
use crate::reassoc::{Lost, Newcomer, Params, Tracklet, Tracklets, Trail};
use crate::visual::{Localization, NoVisual, Visual};
use reid::{TargetReid, check_features};
use std::sync::Arc;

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
    /// The target id, increasing in order of creation across the trackers of one id source; never reused.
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
    /// `None` on a frame without detections or one the target was not matched in.
    pub detection: Option<usize>,
    /// The visual tracker's confidence in it this frame; `None` without a visual tracker or a
    /// localization.
    pub tracker_confidence: Option<f32>,
}

/// What a frame produced.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameResult {
    /// Every active target, in order of creation.
    pub reports: Vec<TargetReport>,
    /// Ids of targets that had been reported and ended in this frame, in order of creation.
    pub terminated: Vec<u64>,
    /// With `outputReidTensor: 1`: each reported target that took a feature this frame, with that
    /// feature (NVIDIA's per-object `ReID` output), in order of creation.
    pub features: Vec<(u64, Feature)>,
    /// With `outputReidTensor: 1`: each id of `terminated` with the summary of its gallery (the track
    /// vector, `Gallery::summary`); a target that never took a feature has none.
    pub ended_appearance: Vec<(u64, Feature)>,
}

#[derive(Debug)]
struct Target {
    /// The id the target is reported under; a re-associated target takes the id of its tracklet.
    id: u64,
    /// The id the target was created with: what the visual tracker knows it by, never changed.
    key: u64,
    class_id: i32,
    confidence: f32,
    reported: bool,
    tracker_confidence: Option<f32>,
    /// Whether the visual tracker learns from the target's box after this frame.
    learn: bool,
    /// The box of the last detection matched to it.
    last_seen: BBox,
    kalman: BboxKalman,
    lifecycle: Lifecycle,
    /// The appearance memory; `None` when the configuration has no appearance feature.
    reid: Option<TargetReid>,
    /// What re-association keeps of the target.
    course: Course,
}

/// What re-association keeps of a target.
#[derive(Debug, Default)]
struct Course {
    /// With re-association on: the boxes of the last matched detections, for the projection and the matching.
    trail: Trail,
    /// Detector frames the target has lived, the missed ones included (`minTrajectoryLength4Projection`).
    length: u32,
    /// Lost since it was last matched to a detection.
    lost: bool,
    /// Whether re-association has looked at the target since it was validated.
    acquired: bool,
}

/// What a frame's association reads: the detections, the visual tracker's answers and the features.
#[derive(Clone, Copy)]
struct FrameInput<'a> {
    detections: &'a [Detection],
    locs: &'a [Option<Localization>],
    /// One entry per detection, or empty when the frame has none.
    features: &'a [Option<Feature>],
}

/// What association decided: per target, the detection it takes, and whether that pair came from
/// where the target was last seen rather than from its prediction.
struct Association {
    matched: Vec<Option<usize>>,
    restart: Vec<bool>,
}

/// The targets a frame ended.
#[derive(Default)]
struct Removed {
    /// Every target removed (the visual tracker forgets them).
    all: Vec<u64>,
    /// Those that had been reported.
    ended: Vec<u64>,
    /// With `outputReidTensor`, the gallery summary of each of those.
    appearance: Vec<(u64, Feature)>,
}

impl Removed {
    /// A target the tracklets held is reported ended once its tracklet is released.
    fn release(&mut self, tracklet: &Tracklet, output: bool) {
        self.ended.push(tracklet.id);
        if let Some(summary) = tracklet.summary().filter(|_| output) {
            self.appearance.push((tracklet.id, summary));
        }
    }
}

/// The tracker of one stream.
#[derive(Debug)]
pub struct SortTracker {
    config: TrackerConfig,
    targets: Vec<Target>,
    matched_detection: Vec<Option<usize>>,
    /// Per target, whether its class had a detector run on the frame being stepped.
    in_play: Vec<bool>,
    ids: Arc<IdSource>,
    /// Detector frames stepped so far; the clock of the galleries' extraction interval.
    frame: u64,
    /// The projected paths of lost targets (always empty without `enableReAssoc`).
    tracklets: Tracklets,
}

impl SortTracker {
    /// A tracker with no targets, drawing its ids from a source of its own.
    #[must_use]
    pub fn new(config: TrackerConfig) -> Self {
        Self::with_ids(config, Arc::new(IdSource::new()))
    }

    /// A tracker with no targets drawing its ids from `ids`, which the trackers of one video share so
    /// that no two targets of the video have the same id.
    #[must_use]
    pub fn with_ids(config: TrackerConfig, ids: Arc<IdSource>) -> Self {
        Self {
            config,
            targets: Vec::new(),
            matched_detection: Vec::new(),
            in_play: Vec::new(),
            ids,
            frame: 0,
            tracklets: Tracklets::default(),
        }
    }

    /// Whether `features` would be accepted for `detections` detections by
    /// [`Self::step_features_with`]; nothing is changed. Lets a caller that steps several trackers
    /// refuse a frame before any of them moves.
    ///
    /// # Errors
    /// As `Self::step_features`.
    pub fn check_input(
        &self,
        detections: usize,
        features: &[Option<Feature>],
    ) -> Result<(), ReidInputError> {
        check_features(&self.config.reid, detections, features)
    }

    /// The configuration the tracker runs on.
    #[must_use]
    pub fn config(&self) -> &TrackerConfig {
        &self.config
    }

    /// Targets held, shadow-tracked ones included.
    #[must_use]
    pub fn live(&self) -> usize {
        self.targets.len()
    }

    /// One frame the detector ran on, with no visual tracker: a target the detector misses goes
    /// to shadow mode at once.
    pub fn step(&mut self, detections: &[Detection]) -> FrameResult {
        match self.step_with(detections, &mut NoVisual) {
            Ok(result) => result,
            Err(never) => match never {},
        }
    }

    /// As [`Self::step`] on a frame only some detectors ran on: `ran` says, per class, whether a
    /// detector of that class ran. A target of a class none ran on is handled as on a skipped
    /// frame (nothing is associated, nothing ages).
    pub fn step_classes(
        &mut self,
        detections: &[Detection],
        ran: impl Fn(i32) -> bool,
    ) -> FrameResult {
        match self.step_with_classes(detections, ran, &mut NoVisual) {
            Ok(result) => result,
            Err(never) => match never {},
        }
    }

    /// One frame the detector ran on, with `visual` localizing every target before association and
    /// learning from the boxes the frame settles on.
    ///
    /// # Errors
    /// The visual tracker's own; the tracker's targets are then in an unspecified frame state, so
    /// the stream should be restarted.
    pub fn step_with<V: Visual>(
        &mut self,
        detections: &[Detection],
        visual: &mut V,
    ) -> Result<FrameResult, V::Error> {
        self.step_with_classes(detections, |_| true, visual)
    }

    /// As [`Self::step_with`] on a frame only some detectors ran on, see [`Self::step_classes`].
    ///
    /// # Errors
    /// As [`Self::step_with`].
    pub fn step_with_classes<V: Visual>(
        &mut self,
        detections: &[Detection],
        ran: impl Fn(i32) -> bool,
        visual: &mut V,
    ) -> Result<FrameResult, V::Error> {
        self.step_inner(detections, &[], ran, visual)
    }

    /// One frame the detector ran on, with `features` (one entry per detection, `None` where a detection
    /// has no feature) and no visual tracker.
    ///
    /// # Errors
    /// [`ReidInputError`] when the entries are not one per detection, a feature has another size than
    /// `reidFeatureSize`, or one is given with `reidType` 0; the tracker is left as it was.
    #[cfg(any(test, feature = "test-support"))]
    pub fn step_features(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
    ) -> Result<FrameResult, ReidInputError> {
        match self.step_features_with(detections, features, |_| true, &mut NoVisual) {
            Ok(result) => Ok(result),
            Err(StepError::Input(error)) => Err(error),
            Err(StepError::Visual(never)) => match never {},
        }
    }

    /// As `Self::step_features` on a frame only some detectors ran on, with `visual`, see
    /// [`Self::step_with_classes`].
    ///
    /// # Errors
    /// [`StepError::Input`] for features the tracker refuses (nothing was stepped), otherwise
    /// [`StepError::Visual`] as [`Self::step_with`].
    pub fn step_features_with<V: Visual>(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: impl Fn(i32) -> bool,
        visual: &mut V,
    ) -> Result<FrameResult, StepError<V::Error>> {
        check_features(&self.config.reid, detections.len(), features).map_err(StepError::Input)?;
        self.step_inner(detections, features, ran, visual)
            .map_err(StepError::Visual)
    }

    fn step_inner<V: Visual>(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: impl Fn(i32) -> bool,
        visual: &mut V,
    ) -> Result<FrameResult, V::Error> {
        for t in &mut self.targets {
            t.kalman.predict();
            if let Some(reid) = &mut t.reid {
                reid.begin_frame();
            }
        }
        let locs = self.localize(visual)?;
        self.in_play = self.targets.iter().map(|t| ran(t.class_id)).collect();
        let input = FrameInput {
            detections,
            locs: &locs,
            features,
        };
        let Association { matched, restart } = self.associate(input);
        self.matched_detection = matched;
        let est = &self.config.estimator;
        let (var_det, var_trk) = (
            est.measurement_noise_detector,
            est.measurement_noise_tracker,
        );
        let noise = self.config.noise_params();
        let min_conf = self.config.targets.min_tracker_confidence;
        let reassoc = self.config.trajectory.enable_reassoc;
        let (now, trail_cap) = (self.frame, self.trail_cap());
        let (mut lost, mut found) = (Vec::new(), Vec::new());
        for (index, ((((t, matched), loc), &play), &restart)) in self
            .targets
            .iter_mut()
            .zip(&self.matched_detection)
            .zip(&locs)
            .zip(&self.in_play)
            .zip(&restart)
            .enumerate()
        {
            let confident = loc.as_ref().filter(|l| l.confidence >= min_conf);
            if let Some(l) = confident {
                t.kalman.update(shifted(&t.kalman.bbox(), l), var_trk);
            }
            t.tracker_confidence = loc.as_ref().map(|l| l.confidence);
            if !play {
                t.lifecycle.step_skipped(t.tracker_confidence);
                t.learn = confident.is_some();
                continue;
            }
            t.course.length = t.course.length.saturating_add(1);
            if let Some(d) = matched.and_then(|i| detections.get(i)) {
                if reassoc {
                    t.course.trail.push_back((now, d.bbox));
                    while t.course.trail.len() > trail_cap {
                        t.course.trail.pop_front();
                    }
                    if std::mem::take(&mut t.course.lost) {
                        found.push(t.key);
                    }
                }
                if restart {
                    t.kalman = BboxKalman::initiate(d.bbox, noise, var_det);
                } else {
                    t.kalman.update(d.bbox, var_det);
                }
                t.last_seen = d.bbox;
                t.confidence = d.confidence;
                t.lifecycle.step(Observation::Matched, None);
            } else {
                t.lifecycle.step(Observation::Missed, t.tracker_confidence);
                if reassoc && t.reported && !t.course.lost {
                    t.course.lost = true;
                    lost.push(index);
                }
            }
            t.learn = matched.is_some() || confident.is_some();
        }
        self.take_features(features);
        self.store_tracklets(&lost, &found);
        let mut removed = self.remove_terminated();
        visual.forget(&removed.all);
        self.spawn(detections, features);
        if reassoc {
            visual.forget(&self.acquire());
            let output = self.config.reid.output_tensor;
            let hold = self.config.trajectory.hold_frames();
            for tracklet in self.tracklets.release(now, hold) {
                removed.release(&tracklet, output);
            }
        }
        self.learn(visual)?;
        self.frame += 1;
        Ok(self.report(removed.ended, removed.appearance))
    }

    /// One frame the detector skipped, with no visual tracker: every target moves by its velocity,
    /// nothing is associated.
    pub fn step_predict_only(&mut self) -> FrameResult {
        match self.step_predict_only_with(&mut NoVisual) {
            Ok(result) => result,
            Err(never) => match never {},
        }
    }

    /// One frame the detector skipped, with `visual`: every target moves by its velocity and, where
    /// the visual tracker is confident, by what it saw; nothing is associated and no target ages,
    /// but a target the visual tracker has lost (confidence under `minTrackerConfidence`) goes
    /// inactive and is not reported until it is found again.
    ///
    /// # Errors
    /// As [`Self::step_with`].
    pub fn step_predict_only_with<V: Visual>(
        &mut self,
        visual: &mut V,
    ) -> Result<FrameResult, V::Error> {
        for t in &mut self.targets {
            t.kalman.predict();
            if let Some(reid) = &mut t.reid {
                reid.begin_frame();
            }
        }
        let locs = self.localize(visual)?;
        let var_trk = self.config.estimator.measurement_noise_tracker;
        let min_conf = self.config.targets.min_tracker_confidence;
        for (t, loc) in self.targets.iter_mut().zip(&locs) {
            let confident = loc.as_ref().filter(|l| l.confidence >= min_conf);
            if let Some(l) = confident {
                t.kalman.update(shifted(&t.kalman.bbox(), l), var_trk);
            }
            t.tracker_confidence = loc.as_ref().map(|l| l.confidence);
            t.lifecycle.step_skipped(t.tracker_confidence);
            t.learn = confident.is_some();
        }
        self.matched_detection = vec![None; self.targets.len()];
        self.learn(visual)?;
        Ok(self.report(Vec::new(), Vec::new()))
    }

    /// The visual tracker's answer for every target at its predicted box, one entry per target.
    fn localize<V: Visual>(&self, visual: &mut V) -> Result<Vec<Option<Localization>>, V::Error> {
        if self.targets.is_empty() {
            return Ok(Vec::new());
        }
        let boxes: Vec<(u64, BBox)> = self
            .targets
            .iter()
            .map(|t| (t.key, t.kalman.bbox()))
            .collect();
        let mut locs = visual.localize(&boxes)?;
        locs.resize(self.targets.len(), None);
        Ok(locs)
    }

    /// Shows the visual tracker the settled box of every target flagged to learn.
    fn learn<V: Visual>(&self, visual: &mut V) -> Result<(), V::Error> {
        let learn: Vec<(u64, BBox)> = self
            .targets
            .iter()
            .filter(|t| t.learn)
            .map(|t| (t.key, t.kalman.bbox()))
            .collect();
        if learn.is_empty() {
            return Ok(());
        }
        visual.learn(&learn)
    }

    fn associate(&self, input: FrameInput<'_>) -> Association {
        let detections = input.detections;
        let mut matched = vec![None; self.targets.len()];
        let mut det_used = vec![false; detections.len()];
        let floor = self.config.base.min_detector_confidence;
        let tentative_below = self.config.association.tentative_detector_confidence;
        let eligible = |d: &Detection| d.confidence >= floor;
        let confirmed = |d: &Detection| eligible(d) && d.confidence >= tentative_below;
        let all_targets: Vec<usize> = (0..self.targets.len())
            .filter(|&i| self.in_play[i])
            .collect();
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
                    input,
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
                    input,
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
                    input,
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
                    input,
                    &mut matched,
                    &mut det_used,
                );
            }
        }
        let mut restart = vec![false; self.targets.len()];
        let rules = &self.config.targets;
        if rules.recovery.by_overlap || rules.recovery.where_last_seen {
            let left: Vec<usize> = (0..detections.len())
                .filter(|&j| !det_used[j] && confirmed(&detections[j]))
                .collect();
            self.recover(detections, &left, &mut matched, &mut restart);
        }
        Association { matched, restart }
    }

    /// The recovery stage (module notes): validated targets without a detection against the
    /// confirmed detections `cols` left over, scored by overlap with the prediction, or with the
    /// last matched box for a target the detector missed, best overlap first.
    fn recover(
        &self,
        detections: &[Detection],
        cols: &[usize],
        matched: &mut [Option<usize>],
        restart: &mut [bool],
    ) {
        let max_age = self.config.targets.recovery.max_age;
        let rows: Vec<usize> = self
            .targets_in(|s| matches!(s, TargetState::Active | TargetState::Inactive))
            .into_iter()
            .filter(|&i| matched[i].is_none() && self.targets[i].lifecycle.shadow_age() <= max_age)
            .collect();
        let check = self.config.base.check_class_match;
        let mut candidates = Vec::new();
        let mut from_last_seen = Vec::new();
        for (row, &i) in rows.iter().enumerate() {
            let target = &self.targets[i];
            for (col, &j) in cols.iter().enumerate() {
                let d = &detections[j];
                if check && target.class_id != d.class_id {
                    continue;
                }
                if let Some((score, last_seen)) = self.recovery_score(target, &d.bbox) {
                    candidates.push(Candidate { row, col, score });
                    from_last_seen.push(((row, col), last_seen));
                }
            }
        }
        for (row, col) in greedy_match(candidates, rows.len(), cols.len()).pairs {
            matched[rows[row]] = Some(cols[col]);
            restart[rows[row]] = from_last_seen
                .iter()
                .any(|&(pair, last_seen)| pair == (row, col) && last_seen);
        }
    }

    /// The recovery score of a pair: the better of the overlap with the prediction (at
    /// `minMatchingScore4TentativeIou`) and, for a target the detector missed, the overlap with its
    /// last matched box (at `minMatchingScore4Iou`, size similarity at its floor); with whether it
    /// came from the last matched box.
    fn recovery_score(&self, target: &Target, det: &BBox) -> Option<(f32, bool)> {
        let rules = &self.config.targets.recovery;
        let a = &self.config.association;
        let predicted = rules
            .by_overlap
            .then(|| iou(&target.kalman.bbox(), det))
            .filter(|&v| v > 0.0 && v >= a.min_tentative_iou);
        let seen = (rules.where_last_seen && target.lifecycle.shadow_age() > 0)
            .then(|| iou(&target.last_seen, det))
            .filter(|&v| {
                v > 0.0
                    && v >= a.min_iou
                    && size_similarity(&target.last_seen, det) >= a.min_size_similarity
            });
        match (predicted, seen) {
            (Some(p), Some(s)) if s > p => Some((s, true)),
            (Some(p), _) => Some((p, false)),
            (None, Some(s)) => Some((s, true)),
            (None, None) => None,
        }
    }

    fn targets_in(&self, pred: impl Fn(TargetState) -> bool) -> Vec<usize> {
        (0..self.targets.len())
            .filter(|&i| self.in_play[i] && pred(self.targets[i].lifecycle.state()))
            .collect()
    }

    fn run_stage(
        &self,
        rule: &ScoreRule,
        rows: &[usize],
        cols: &[usize],
        input: FrameInput<'_>,
        matched: &mut [Option<usize>],
        det_used: &mut [bool],
    ) {
        let target_boxes: Vec<BBox> = rows
            .iter()
            .map(|&i| self.targets[i].kalman.bbox())
            .collect();
        let FrameInput {
            detections,
            locs,
            features,
        } = input;
        let det_boxes: Vec<BBox> = cols.iter().map(|&j| detections[j].bbox).collect();
        let check = self.config.base.check_class_match;
        let result = match_boxes_reid(
            rule,
            &target_boxes,
            &det_boxes,
            |r, c| !check || self.targets[rows[r]].class_id == detections[cols[c]].class_id,
            |r, c| {
                let loc = locs.get(rows[r])?.as_ref()?;
                let (tx, ty) = target_boxes[r].center();
                let (dx, dy) = det_boxes[c].center();
                Some(loc.response.similarity_at(dx - tx, dy - ty))
            },
            |r, c| {
                let gallery = self.targets[rows[r]].reid.as_ref()?;
                gallery.similarity(features.get(cols[c])?.as_ref()?)
            },
        );
        for (r, c) in result.pairs {
            matched[rows[r]] = Some(cols[c]);
            det_used[cols[c]] = true;
        }
    }

    /// Gives each target matched to a detection with a feature the chance to add it to its gallery.
    fn take_features(&mut self, features: &[Option<Feature>]) {
        let interval = self.config.trajectory.reid_extraction_interval;
        let frame = self.frame;
        for ((t, matched), &play) in self
            .targets
            .iter_mut()
            .zip(&self.matched_detection)
            .zip(&self.in_play)
        {
            let feature = matched
                .filter(|_| play)
                .and_then(|i| features.get(i)?.as_ref());
            if let (Some(reid), Some(feature)) = (&mut t.reid, feature) {
                reid.offer(frame, feature, interval);
            }
        }
    }

    /// Drops terminated targets: the ids of all of them, of those that had been reported, and with
    /// `outputReidTensor` the gallery summary of each reported one.
    fn remove_terminated(&mut self) -> Removed {
        let output = self.config.reid.output_tensor;
        let (reassoc, now) = (self.config.trajectory.enable_reassoc, self.frame);
        let mut removed = Removed::default();
        let mut keep = Vec::with_capacity(self.targets.len());
        self.targets.retain(|t| {
            let gone = t.lifecycle.state() == TargetState::Terminated;
            if gone {
                removed.all.push(t.key);
                // A target its tracklet holds is reported ended when the tracklet is released.
                let held = reassoc && t.reported && self.tracklets.end(t.key, now);
                if t.reported && !held {
                    removed.ended.push(t.id);
                    let summary = t.reid.as_ref().and_then(TargetReid::summary);
                    if let Some(summary) = summary.filter(|_| output) {
                        removed.appearance.push((t.id, summary));
                    }
                }
            }
            keep.push(!gone);
            !gone
        });
        let mut flags = keep.into_iter();
        self.matched_detection
            .retain(|_| flags.next().unwrap_or(false));
        removed
    }

    fn spawn(&mut self, detections: &[Detection], features: &[Option<Feature>]) {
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
            self.create(d, i, features.get(i).and_then(Option::as_ref));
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

    fn create(&mut self, d: &Detection, index: usize, feature: Option<&Feature>) {
        let noise = self.config.noise_params();
        let var = self.config.estimator.measurement_noise_detector;
        let lifecycle = Lifecycle::new(self.config.lifecycle_params());
        let mut reid = TargetReid::new(&self.config.reid);
        let mut trail = Trail::new();
        if self.config.trajectory.enable_reassoc {
            trail.push_back((self.frame, d.bbox));
        }
        if let (Some(reid), Some(feature)) = (&mut reid, feature) {
            reid.offer(
                self.frame,
                feature,
                self.config.trajectory.reid_extraction_interval,
            );
        }
        let id = self.ids.next_id();
        self.targets.push(Target {
            id,
            key: id,
            class_id: d.class_id,
            confidence: d.confidence,
            reported: false,
            tracker_confidence: None,
            learn: true,
            last_seen: d.bbox,
            kalman: BboxKalman::initiate(d.bbox, noise, var),
            lifecycle,
            reid,
            course: Course {
                trail,
                length: 1,
                ..Course::default()
            },
        });
        self.matched_detection.push(Some(index));
    }

    /// Boxes a target's trail keeps: what the projection reads, and what a target on probation has shown.
    fn trail_cap(&self) -> usize {
        let cfg = &self.config.trajectory;
        (cfg.prep_length as usize)
            .max(self.config.targets.probation_age as usize + 2)
            .max(1)
    }

    /// Tracklet prediction: stores the path of each target lost in this frame, and drops those of
    /// targets the detector found again.
    fn store_tracklets(&mut self, lost: &[usize], found: &[u64]) {
        let params = Params::of(&self.config);
        for &key in found {
            self.tracklets.found(key);
        }
        for &index in lost {
            let t = &self.targets[index];
            self.tracklets.lose(
                &Lost {
                    key: t.key,
                    id: t.id,
                    class_id: t.class_id,
                    trail: &t.course.trail,
                    length: t.course.length,
                    gallery: t.reid.as_ref().map(TargetReid::gallery),
                },
                &params,
            );
        }
    }

    /// Target id acquisition and tracklet fusion: each target validated in this frame is checked against
    /// the tracklets; one that matches takes the tracklet's id and its gallery, and the target the
    /// tracklet came from, when it is still tracked in shadow mode, is dropped. Returns the keys of the
    /// dropped targets.
    fn acquire(&mut self) -> Vec<u64> {
        let candidates: Vec<usize> = (0..self.targets.len())
            .filter(|&i| {
                let t = &self.targets[i];
                t.lifecycle.state() == TargetState::Active && !t.course.acquired
            })
            .collect();
        for &i in &candidates {
            self.targets[i].course.acquired = true;
        }
        let params = Params::of(&self.config);
        let newcomers: Vec<Newcomer<'_>> = candidates
            .iter()
            .map(|&i| {
                let t = &self.targets[i];
                Newcomer {
                    class_id: t.class_id,
                    trail: &t.course.trail,
                    gallery: t.reid.as_ref().map(TargetReid::gallery),
                }
            })
            .collect();
        let fusions = self.tracklets.acquire(&newcomers, &params);
        let cap = self.trail_cap();
        let mut dropped = Vec::with_capacity(fusions.len());
        for (row, tracklet) in fusions {
            dropped.push(tracklet.key);
            fuse(&mut self.targets[candidates[row]], tracklet, cap);
        }
        let mut keep = Vec::with_capacity(self.targets.len());
        self.targets.retain(|t| {
            let stays = !dropped.contains(&t.key);
            keep.push(stays);
            stays
        });
        let mut flags = keep.into_iter();
        self.matched_detection
            .retain(|_| flags.next().unwrap_or(false));
        dropped
    }

    fn report(
        &mut self,
        terminated: Vec<u64>,
        ended_appearance: Vec<(u64, Feature)>,
    ) -> FrameResult {
        let output = self.config.reid.output_tensor;
        let mut reports = Vec::new();
        let mut features = Vec::new();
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
                    tracker_confidence: t.tracker_confidence,
                });
                let extracted = t.reid.as_ref().and_then(TargetReid::extracted);
                if let Some(feature) = extracted.filter(|_| output) {
                    features.push((t.id, feature.clone()));
                }
            }
        }
        FrameResult {
            reports,
            terminated,
            features,
            ended_appearance,
        }
    }
}

/// The target takes over the tracklet it matched: its id, its life so far, its trail and its gallery.
fn fuse(target: &mut Target, tracklet: Tracklet, trail_cap: usize) {
    target.id = tracklet.id;
    // The id was reported before, so the target is reported ended when it ends.
    target.reported = true;
    target.course.length = target.course.length.saturating_add(tracklet.length);
    let mut trail = tracklet.trail;
    trail.append(&mut target.course.trail);
    while trail.len() > trail_cap {
        trail.pop_front();
    }
    target.course.trail = trail;
    if let (Some(reid), Some(gallery)) = (&mut target.reid, tracklet.gallery) {
        reid.absorb(gallery);
    }
}

/// The box moved by the visual tracker's shift.
fn shifted(bbox: &BBox, loc: &Localization) -> BBox {
    BBox::new(
        bbox.left + loc.shift.0,
        bbox.top + loc.shift.1,
        bbox.width,
        bbox.height,
    )
}
