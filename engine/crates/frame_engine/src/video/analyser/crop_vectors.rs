//! The track vectors the crop encoder makes (plan 14 section 4.8): for a group whose appearance
//! encoder is not the library's crop encoder, a crop of the track's box goes to the crop encoder on
//! a detector frame where the track's best box improves, at most once every
//! `reidExtractionInterval + 1` detector frames, and the last one is kept.

use std::collections::HashMap;
use std::sync::Arc;

use gpu_track::appearance::Feature;
use gpu_track::sort::{Detection, FrameResult};

use super::appearance::Cutout;
use super::track::TrackHalf;
use super::{AnalyserConfig, TrackCard};
use crate::video::encoders::Subject;
use crate::video::ring::Lease;
use crate::video::sampling::{FrameSize, best_box_score};
use crate::video::stage::{Ran, StageError};
use crate::video::vectors::VectorSource;

/// What a video remembers of the targets it made track vectors for.
#[derive(Debug, Default)]
pub(super) struct CropVectors {
    /// Per group of the profile: its `reidExtractionInterval` when the crop encoder makes the
    /// vectors of its tracks.
    intervals: Vec<Option<i32>>,
    /// Detector frames seen, the unit of the interval.
    detector_frames: u64,
    /// The score of the box each target's last vector was made from.
    best: HashMap<u64, f32>,
    /// The detector frame each target's last vector was made on.
    last: HashMap<u64, u64>,
}

impl CropVectors {
    pub fn new(config: &AnalyserConfig) -> Self {
        let intervals = config
            .profile
            .groups()
            .iter()
            .enumerate()
            .map(|(index, group)| {
                config
                    .encoders
                    .vector_rule(index, group)
                    .filter(|rule| rule.source == VectorSource::CropEncoder)
                    .map(|_| group.tracker.trajectory.reid_extraction_interval)
            })
            .collect();
        Self {
            intervals,
            ..Self::default()
        }
    }

    /// Whether the crop encoder makes the vectors of any group's tracks.
    pub fn any(&self) -> bool {
        self.intervals.iter().any(Option::is_some)
    }

    /// Whether a vector is due for `target` of `group` whose box scores `score` now: the box is
    /// better than the one its last vector was made from, and the interval since has passed (an
    /// interval of -1 asks for the first only).
    fn due(&self, group: usize, target: u64, score: f32) -> bool {
        let Some(Some(interval)) = self.intervals.get(group) else {
            return false;
        };
        if self.best.get(&target).is_some_and(|best| score <= *best) {
            return false;
        }
        match self.last.get(&target) {
            None => true,
            Some(at) => {
                u64::try_from(*interval).is_ok_and(|every| self.detector_frames - at > every)
            }
        }
    }
}

impl<T: TrackCard> TrackHalf<T> {
    /// The vector of each target of a crop-encoder group whose best box improved on this detector
    /// frame, made by one call of the crop encoder from the held slot, by target id.
    ///
    /// # Errors
    ///
    /// [`StageError::Fault`] when the crops cannot be made or the encoder's answer is refused
    /// ([`TrackHalf::embedded`]).
    pub(super) fn crop_vectors(
        &mut self,
        from: Option<&mut Lease<T::Memory>>,
        found: &[Detection],
        cuts: &[Cutout],
        result: &FrameResult,
        size: FrameSize,
        ran: Ran,
    ) -> Result<Vec<(u64, Feature)>, StageError> {
        let config = Arc::clone(&self.config);
        let Some(encoder) = config.encoders.crop().filter(|_| self.crops.any()) else {
            return Ok(Vec::new());
        };
        for id in &result.terminated {
            self.crops.best.remove(id);
            self.crops.last.remove(id);
        }
        if !ran.any() {
            return Ok(Vec::new());
        }
        self.crops.detector_frames += 1;
        let (picked, subjects) = self.picked(found, cuts, result, size);
        if subjects.is_empty() {
            return Ok(Vec::new());
        }
        let crops = encoder
            .crops(&subjects)
            .map_err(|why| StageError::Fault(format!("the track vectors' crops: {why}")))?;
        let made = self.embedded(from, &[(encoder, crops)])?;
        let mut vectors = Vec::new();
        for (detection, feature) in made {
            let (target, score) = picked[&detection];
            if let Some(feature) = feature {
                self.crops.best.insert(target, score);
                self.crops.last.insert(target, self.crops.detector_frames);
                vectors.push((target, feature));
            }
        }
        Ok(vectors)
    }

    /// The reported targets of a crop-encoder group whose vector is due, by detection index: the
    /// target and the score of its box, and the crop of each.
    fn picked(
        &self,
        found: &[Detection],
        cuts: &[Cutout],
        result: &FrameResult,
        size: FrameSize,
    ) -> (HashMap<usize, (u64, f32)>, Vec<Subject>) {
        let mut picked = HashMap::new();
        let mut subjects = Vec::new();
        for report in &result.reports {
            let Some(index) = report.detection else {
                continue;
            };
            let (Some(d), Some(cut)) = (found.get(index), cuts.get(index)) else {
                continue;
            };
            if d.class_id == self.config.face_class() {
                continue;
            }
            let Some(group) = self.group_of(d.class_id) else {
                continue;
            };
            let score = best_box_score(
                d.bbox.left,
                d.bbox.top,
                d.bbox.width,
                d.bbox.height,
                d.confidence,
                size,
            );
            if score >= 0.0 && self.crops.due(group, report.id, score) {
                picked.insert(index, (report.id, score));
                subjects.push(Subject {
                    detection: index,
                    rect: cut.rect,
                    landmarks: cut.landmarks,
                });
            }
        }
        (picked, subjects)
    }
}
