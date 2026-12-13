//! What the three association modes share: the target, its filter, lifecycle and appearance memory,
//! the frame bookkeeping and the report.
//!
//! Every mode steps the same way (predict, associate, update, start, report) and differs only in the
//! association, so this holds the rest once: a target is a [`Track`], a stream's targets and the
//! settings every mode has are a [`Core`].

use std::sync::Arc;

use crate::appearance::{AppearanceError, Feature, Gallery, GalleryRule};
use crate::assoc::iou;
use crate::ids::IdSource;
use crate::kalman::{BboxKalman, HeightNoise, NoiseParams};
use crate::lifecycle::{Lifecycle, LifecycleParams, Observation, TargetState};
use crate::sort::{Detection, FrameResult, TargetReport};

/// `DeepSORT`'s height weights (`_std_weight_position` 1/20, `_std_weight_velocity` 1/160), also the
/// constants of `ByteTrack`'s and `BoT-SORT`'s reference filters.
pub(super) const HEIGHT_NOISE: HeightNoise = HeightNoise {
    loc: 1.0 / 20.0,
    vel: 1.0 / 160.0,
};

/// Two targets whose boxes overlap at least this much (`1 - IoU` under 0.15 in `ByteTrack`'s and
/// `BoT-SORT`'s `remove_duplicate_stracks`) are one object tracked twice.
const DUPLICATE_IOU: f32 = 0.85;

/// How a mode's targets remember appearance.
#[derive(Debug, Clone, Copy)]
pub(super) struct GallerySpec {
    pub rule: GalleryRule,
    pub capacity: usize,
    pub dim: usize,
    /// A feature joins a gallery at most every `interval + 1` detector frames of a target.
    pub interval: u32,
}

/// One target.
#[derive(Debug)]
pub(super) struct Track {
    pub id: u64,
    pub class_id: i32,
    pub confidence: f32,
    pub reported: bool,
    pub kalman: BboxKalman,
    pub lifecycle: Lifecycle,
    pub gallery: Option<Gallery>,
    /// The detector frame it was created in.
    pub started: u64,
    /// The detector frame it was last matched in.
    pub last_matched: u64,
    last_pushed: Option<u64>,
    /// The feature the gallery took in the frame being stepped.
    extracted: Option<Feature>,
    /// The detection matched to it in the frame being stepped.
    detection: Option<usize>,
}

/// The settings every mode has.
#[derive(Debug, Clone, Copy)]
pub(super) struct Settings {
    pub noise: NoiseParams,
    pub measurement_var: f64,
    pub lifecycle: LifecycleParams,
    pub max_targets: usize,
    pub check_class_match: bool,
    pub gallery: Option<GallerySpec>,
    /// The first frame's targets are reported at once, as the references' `frame_id == 1` rule has it.
    pub confirm_first_frame: bool,
    /// `outputReidTensor`: report each target's feature of the frame and each ended target's
    /// gallery summary.
    pub output_tensor: bool,
}

/// A stream's targets.
#[derive(Debug)]
pub(super) struct Core {
    pub settings: Settings,
    ids: Arc<IdSource>,
    pub tracks: Vec<Track>,
    /// Per target, whether its class had a detector run on the frame being stepped.
    pub in_play: Vec<bool>,
    /// Detector frames stepped, the one being stepped included.
    pub frame: u64,
    /// The gallery summaries of the reported targets removed since the last report.
    ended_appearance: Vec<(u64, Feature)>,
}

impl Core {
    pub fn new(settings: Settings, ids: Arc<IdSource>) -> Self {
        Self {
            settings,
            ids,
            tracks: Vec::new(),
            in_play: Vec::new(),
            frame: 0,
            ended_appearance: Vec::new(),
        }
    }

    pub fn live(&self) -> usize {
        self.tracks.len()
    }

    /// Starts a detector frame: every target moves one step on and `ran` says which classes had a detector.
    pub fn begin_frame(&mut self, ran: impl Fn(i32) -> bool) {
        self.frame += 1;
        for t in &mut self.tracks {
            t.kalman.predict();
            t.detection = None;
            t.extracted = None;
        }
        self.in_play = self.tracks.iter().map(|t| ran(t.class_id)).collect();
    }

    /// The targets in play whose state satisfies `pred`, in order of creation.
    pub fn in_state(&self, pred: impl Fn(TargetState) -> bool) -> Vec<usize> {
        (0..self.tracks.len())
            .filter(|&i| self.in_play[i] && pred(self.tracks[i].lifecycle.state()))
            .collect()
    }

    /// The detection `index` is the target's this frame: the filter learns it, the lifecycle counts a
    /// match and the feature, when there is one, joins the gallery.
    ///
    /// # Errors
    /// [`AppearanceError::Dimension`] for a feature of another size than the gallery's.
    pub fn matched(
        &mut self,
        track: usize,
        (index, det): (usize, &Detection),
        feature: Option<&Feature>,
    ) -> Result<(), AppearanceError> {
        let (frame, var, spec) = (
            self.frame,
            self.settings.measurement_var,
            self.settings.gallery,
        );
        let t = &mut self.tracks[track];
        t.kalman.update(det.bbox, var);
        t.confidence = det.confidence;
        t.last_matched = frame;
        t.detection = Some(index);
        t.lifecycle.step(Observation::Matched, None);
        if let (Some(spec), Some(feature)) = (spec, feature) {
            t.remember(frame, feature, &spec)?;
        }
        Ok(())
    }

    /// The detector ran on the target's class and no detection is its.
    pub fn missed(&mut self, track: usize) {
        self.tracks[track].lifecycle.step(Observation::Missed, None);
    }

    /// Every target a detector did not run on is handled as on a skipped frame.
    pub fn skip_out_of_play(&mut self) {
        for (t, &play) in self.tracks.iter_mut().zip(&self.in_play) {
            if !play {
                t.lifecycle.step_skipped(None);
            }
        }
    }

    /// Starts a target on `det` (detection `index` of the frame); false when the cap is reached.
    ///
    /// # Errors
    /// [`AppearanceError::Dimension`] for a feature of another size than the gallery's.
    pub fn create(
        &mut self,
        (index, det): (usize, &Detection),
        feature: Option<&Feature>,
    ) -> Result<bool, AppearanceError> {
        if self.tracks.len() >= self.settings.max_targets {
            return Ok(false);
        }
        let mut params = self.settings.lifecycle;
        if self.settings.confirm_first_frame && self.frame == 1 {
            params.probation_age = 0;
        }
        let frame = self.frame;
        let mut track = Track {
            id: self.ids.next_id(),
            class_id: det.class_id,
            confidence: det.confidence,
            reported: false,
            kalman: BboxKalman::initiate(
                det.bbox,
                self.settings.noise,
                self.settings.measurement_var,
            ),
            lifecycle: Lifecycle::new(params),
            gallery: None,
            started: frame,
            last_matched: frame,
            last_pushed: None,
            extracted: None,
            detection: Some(index),
        };
        if let (Some(spec), Some(feature)) = (self.settings.gallery, feature) {
            track.remember(frame, feature, &spec)?;
        }
        self.tracks.push(track);
        self.in_play.push(true);
        Ok(true)
    }

    /// Drops one object tracked twice: of a target matched this frame and a target in shadow tracking
    /// that overlap, the one that lived shorter (`remove_duplicate_stracks` of the references; a tie
    /// drops the matched one). Returns the ids dropped that had been reported.
    pub fn drop_duplicates(&mut self) -> Vec<u64> {
        let live = |s: TargetState| matches!(s, TargetState::Tentative | TargetState::Active);
        let mut drop = vec![false; self.tracks.len()];
        for p in 0..self.tracks.len() {
            for q in 0..self.tracks.len() {
                let (a, b) = (&self.tracks[p], &self.tracks[q]);
                if !live(a.lifecycle.state()) || b.lifecycle.state() != TargetState::Inactive {
                    continue;
                }
                if iou(&a.kalman.bbox(), &b.kalman.bbox()) <= DUPLICATE_IOU {
                    continue;
                }
                let (lived_a, lived_b) = (self.frame - a.started, b.last_matched - b.started);
                drop[if lived_a > lived_b { q } else { p }] = true;
            }
        }
        self.remove(&drop)
    }

    /// Ends the targets whose lifecycle ended and reports the active ones.
    pub fn finish(&mut self) -> FrameResult {
        let gone: Vec<bool> = self
            .tracks
            .iter()
            .map(|t| t.lifecycle.state() == TargetState::Terminated)
            .collect();
        let terminated = self.remove(&gone);
        self.report(terminated)
    }

    /// One frame the detector skipped: every target moves by its velocity, nothing is associated and
    /// nothing ages.
    pub fn step_predict_only(&mut self) -> FrameResult {
        for t in &mut self.tracks {
            t.kalman.predict();
            t.detection = None;
            t.extracted = None;
            t.lifecycle.step_skipped(None);
        }
        self.report(Vec::new())
    }

    /// Removes the flagged targets; the ids among them that had been reported, in order of creation.
    fn remove(&mut self, flags: &[bool]) -> Vec<u64> {
        let mut ended = Vec::new();
        let output = self.settings.output_tensor;
        let appearance = &mut self.ended_appearance;
        let mut flags = flags.iter();
        self.tracks.retain(|t| {
            let gone = *flags.next().unwrap_or(&false);
            if gone && t.reported {
                ended.push(t.id);
                if let Some(summary) = t
                    .gallery
                    .as_ref()
                    .and_then(Gallery::summary)
                    .filter(|_| output)
                {
                    appearance.push((t.id, summary));
                }
            }
            !gone
        });
        self.in_play.truncate(self.tracks.len());
        ended
    }

    fn report(&mut self, terminated: Vec<u64>) -> FrameResult {
        let mut result = FrameResult::default();
        result.terminated.extend(terminated);
        result.ended_appearance = std::mem::take(&mut self.ended_appearance);
        let output = self.settings.output_tensor;
        for t in &mut self.tracks {
            if t.lifecycle.state() == TargetState::Active {
                t.reported = true;
                if let Some(feature) = t.extracted.as_ref().filter(|_| output) {
                    result.features.push((t.id, feature.clone()));
                }
                result.reports.push(TargetReport {
                    id: t.id,
                    class_id: t.class_id,
                    bbox: t.kalman.bbox(),
                    confidence: t.confidence,
                    age: t.lifecycle.age(),
                    detection: t.detection,
                    tracker_confidence: None,
                });
            }
        }
        result
    }
}

impl Track {
    /// Adds `feature` to the gallery (made on the first one) unless the target's extraction interval
    /// says it is too soon.
    fn remember(
        &mut self,
        frame: u64,
        feature: &Feature,
        spec: &GallerySpec,
    ) -> Result<(), AppearanceError> {
        if let Some(last) = self.last_pushed
            && frame < last + u64::from(spec.interval) + 1
        {
            return Ok(());
        }
        if self.gallery.is_none() {
            self.gallery = Some(Gallery::new(spec.rule, spec.capacity, spec.dim)?);
        }
        if let Some(gallery) = &mut self.gallery {
            gallery.push(frame, feature.clone())?;
        }
        self.last_pushed = Some(frame);
        self.extracted = Some(feature.clone());
        Ok(())
    }
}
