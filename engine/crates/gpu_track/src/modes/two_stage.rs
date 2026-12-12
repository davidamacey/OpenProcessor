//! `ByteTrack`'s association, which `BoT-SORT` reuses with another cost: two passes per frame, the
//! confident detections against every target and then the weak ones against the targets still unmatched.
//!
//! Written from the `ByteTrack` paper (Zhang et al., ECCV 2022, arXiv 2110.06864, algorithm 1) and its
//! `BYTETracker.update` (`yolox/tracker/byte_tracker.py`, MIT, commit
//! `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99`), which `BoT-SORT`'s `update` (`tracker/bot_sort.py`, MIT,
//! commit `251985436d6712aaf682aaaf5f71edb4987224bd`) follows. In a frame:
//!
//! 1. the detections scoring at least `high` against every confirmed target, tracked or in shadow
//!    tracking, by the mode's cost, at most `first_match`;
//! 2. the detections scoring between `low` and `high` against the confirmed targets that were matched
//!    last frame and are still unmatched, by `1 - IoU`, at most `second_match`;
//! 3. the high detections left against the targets still on probation, by the mode's cost, at most
//!    `unconfirmed_match`; a target on probation that is not matched ends;
//! 4. a high detection left starts a target when it scores at least `new_track`.
//!
//! A target in shadow tracking is matched in stage 1 only. Each stage is an optimal assignment
//! ([`crate::lap::assign`]), not the cascade's greedy matching.

use crate::BBox;
use crate::appearance::Feature;
use crate::assoc::iou;
use crate::lap::assign;
use crate::lifecycle::TargetState;
use crate::sort::{Detection, FrameResult};

use super::ModeError;
use super::core::{Core, Track};

/// The thresholds of the two passes.
#[derive(Debug, Clone, Copy)]
pub(super) struct Thresholds {
    /// A detection at or over this score is confident.
    pub high: f32,
    /// A detection over this score and under `high` is weak; under it, ignored.
    pub low: f32,
    /// A confident detection must score this to start a target.
    pub new_track: f32,
    /// Cost limit of stage 1.
    pub first_match: f32,
    /// Cost limit of stage 2.
    pub second_match: f32,
    /// Cost limit of stage 3.
    pub unconfirmed_match: f32,
}

impl Thresholds {
    /// Refuses thresholds that are not scores or are out of order.
    pub fn check(&self) -> Result<(), ModeError> {
        let scores = [self.high, self.low, self.new_track];
        if scores.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(ModeError::Setting("a detection threshold is not in [0, 1]"));
        }
        if self.low >= self.high || self.new_track < self.high {
            return Err(ModeError::Setting(
                "the thresholds must satisfy low < high <= new track",
            ));
        }
        let limits = [self.first_match, self.second_match, self.unconfirmed_match];
        if limits.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(ModeError::Setting("a match threshold is not in [0, 1]"));
        }
        Ok(())
    }
}

/// `1 - IoU`: the cost of the second pass and the overlap part of the others.
pub(super) fn iou_distance(a: &BBox, b: &BBox) -> f32 {
    1.0 - iou(a, b)
}

/// `ByteTrack`'s and `BoT-SORT`'s `fuse_score`: `1 - IoU * score`, so a confident detection pulls
/// harder than a weak one.
pub(super) fn fused_iou_cost(track: &Track, det: &Detection) -> f32 {
    1.0 - iou(&track.kalman.bbox(), &det.bbox) * det.confidence
}

/// The pass of one frame, over `core`.
#[derive(Debug)]
pub(super) struct TwoStage {
    pub core: Core,
    pub thresholds: Thresholds,
}

impl TwoStage {
    pub fn step_classes(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: impl Fn(i32) -> bool,
        cost: &impl Fn(&Track, &Detection, Option<&Feature>) -> f32,
    ) -> Result<FrameResult, ModeError> {
        let th = self.thresholds;
        self.core.begin_frame(ran);
        let high: Vec<usize> = (0..detections.len())
            .filter(|&j| detections[j].confidence >= th.high)
            .collect();
        let confirmed = self
            .core
            .in_state(|s| matches!(s, TargetState::Active | TargetState::Inactive));
        let probation = self.core.in_state(|s| s == TargetState::Tentative);
        let mut used = Used {
            track: vec![false; self.core.tracks.len()],
            det: vec![false; detections.len()],
        };
        let by_cost = |t: &Track, j: usize| cost(t, &detections[j], features[j].as_ref());

        let pairs = self.stage(&confirmed, &high, detections, th.first_match, by_cost)?;
        self.apply(&pairs, detections, features, &mut used)?;

        // Only a target matched last frame (tracked, not in shadow tracking) meets the weak detections.
        let tracked: Vec<usize> = confirmed
            .iter()
            .copied()
            .filter(|&t| {
                !used.track[t] && self.core.tracks[t].lifecycle.state() == TargetState::Active
            })
            .collect();
        let weak: Vec<usize> = (0..detections.len())
            .filter(|&j| !used.det[j])
            .filter(|&j| detections[j].confidence > th.low && detections[j].confidence < th.high)
            .collect();
        let pairs = self.stage(&tracked, &weak, detections, th.second_match, |t, j| {
            iou_distance(&t.kalman.bbox(), &detections[j].bbox)
        })?;
        self.apply(&pairs, detections, &[], &mut used)?;

        let high: Vec<usize> = high.into_iter().filter(|&j| !used.det[j]).collect();
        let pairs = self.stage(&probation, &high, detections, th.unconfirmed_match, by_cost)?;
        self.apply(&pairs, detections, features, &mut used)?;

        for &t in confirmed.iter().chain(&probation) {
            if !used.track[t] {
                self.core.missed(t);
            }
        }
        self.core.skip_out_of_play();
        for j in high.into_iter().filter(|&j| !used.det[j]) {
            let starts = detections[j].confidence >= th.new_track;
            if starts
                && !self
                    .core
                    .create((j, &detections[j]), features[j].as_ref())?
            {
                break;
            }
        }
        let mut dropped = self.core.drop_duplicates();
        let mut result = self.core.finish();
        dropped.extend(result.terminated);
        result.terminated = dropped;
        Ok(result)
    }

    /// The optimal assignment of `rows` (targets) to `cols` (detections) under `limit`, as pairs of
    /// target and detection indices; a pair of two classes is never made when the class is checked.
    fn stage(
        &self,
        rows: &[usize],
        cols: &[usize],
        detections: &[Detection],
        limit: f32,
        cost: impl Fn(&Track, usize) -> f32,
    ) -> Result<Vec<(usize, usize)>, ModeError> {
        let check = self.core.settings.check_class_match;
        let matching = assign(rows.len(), cols.len(), limit, |r, c| {
            let (t, j) = (rows[r], cols[c]);
            let same = self.core.tracks[t].class_id == detections[j].class_id;
            (!check || same).then(|| cost(&self.core.tracks[t], j))
        })?;
        Ok(matching
            .pairs
            .into_iter()
            .map(|(r, c)| (rows[r], cols[c]))
            .collect())
    }

    /// Applies matched pairs. `features` is empty for a pass whose detections carry no appearance.
    fn apply(
        &mut self,
        pairs: &[(usize, usize)],
        detections: &[Detection],
        features: &[Option<Feature>],
        used: &mut Used,
    ) -> Result<(), ModeError> {
        for &(t, j) in pairs {
            let feature = features.get(j).and_then(Option::as_ref);
            self.core.matched(t, (j, &detections[j]), feature)?;
            used.track[t] = true;
            used.det[j] = true;
        }
        Ok(())
    }
}

/// What the passes of a frame have taken so far.
struct Used {
    track: Vec<bool>,
    det: Vec<bool>,
}
