//! The appearance features of a frame's detections (plan 14 section 4.3): which group takes each
//! detection, the crops of those whose group has an encoder, and the encoder calls made from the
//! held slot.

use std::sync::Arc;

use gpu_track::appearance::Feature;
use gpu_track::sort::Detection;

use super::track::TrackHalf;
use super::{EmbedCall, TrackCard};
use crate::branches::embed;
use crate::video::encoders::{Crops, GroupEncoder, Subject};
use crate::video::ring::Lease;
use crate::video::stage::{StageError, wait_answers};

/// The detections of a frame, each with what its appearance crop is cut from.
#[derive(Debug, Default)]
pub(super) struct Settled {
    pub found: Vec<Detection>,
    pub cuts: Vec<Cutout>,
}

impl Settled {
    pub fn push(&mut self, detection: Detection, cut: Cutout) {
        self.found.push(detection);
        self.cuts.push(cut);
    }
}

/// What a detection's crop is cut from: its rectangle of the frame (`x1, y1, x2, y2`, the photo
/// path's rectangle for an object) and, for a face, its five landmarks.
#[derive(Debug, Clone, Copy)]
pub(super) struct Cutout {
    pub rect: [i64; 4],
    pub landmarks: Option<[f32; 10]>,
}

impl<T: TrackCard> TrackHalf<T> {
    /// The group that takes a detection of class `class_id`.
    pub(super) fn group_of(&self, class_id: i32) -> Option<usize> {
        if class_id == self.config.face_class() {
            return Some(self.resolution.face_group);
        }
        let label = usize::try_from(class_id).ok()?;
        self.resolution.label_groups.get(label).copied()
    }

    /// The appearance feature of each detection whose group has an encoder: one call per group's
    /// crops (a call holds at most the encoder's batch), written from the held slot and submitted
    /// together through the shared queues, waited for once within the answer bound. A zero vector is
    /// no feature for that detection (one warning a video); a non-finite value is the encoder's
    /// fault.
    ///
    /// # Errors
    ///
    /// [`StageError::Fault`] for an answer that is malformed or has a non-finite value, naming the
    /// encoder; the card's own errors.
    pub(super) fn features(
        &mut self,
        from: Option<&mut Lease<T::Memory>>,
        settled: &Settled,
    ) -> Result<Vec<Option<Feature>>, StageError> {
        let mut features = vec![None; settled.found.len()];
        let config = Arc::clone(&self.config);
        let mut planned: Vec<(&GroupEncoder, Crops)> = Vec::new();
        for (index, group) in config.profile.groups().iter().enumerate() {
            let Some(encoder) = config.encoders.of(index) else {
                continue;
            };
            let subjects: Vec<Subject> = settled
                .found
                .iter()
                .zip(&settled.cuts)
                .enumerate()
                .filter(|(_, (d, _))| self.group_of(d.class_id) == Some(index))
                .map(|(detection, (_, cut))| Subject {
                    detection,
                    rect: cut.rect,
                    landmarks: cut.landmarks,
                })
                .collect();
            if subjects.is_empty() {
                continue;
            }
            let crops = encoder.crops(&subjects).map_err(|why| {
                StageError::Fault(format!("group `{}`: the crops: {why}", group.name))
            })?;
            if !crops.calls.is_empty() {
                planned.push((encoder, crops));
            }
        }
        for (detection, feature) in self.embedded(from, &planned)? {
            features[detection] = feature;
        }
        Ok(features)
    }

    /// One encoder call per planned crop set (a call holds at most the encoder's batch), written
    /// from the held slot and submitted together through the shared queues, waited for once within
    /// the answer bound: the feature of each crop by the detection it was cut for. A zero vector
    /// is no feature (one warning a video); a non-finite value is the encoder's fault.
    ///
    /// # Errors
    ///
    /// [`StageError::Fault`] for an answer that is malformed or has a non-finite value, naming the
    /// encoder, or when crops are planned and the frame is not held; the card's own errors.
    pub(super) fn embedded(
        &mut self,
        from: Option<&mut Lease<T::Memory>>,
        planned: &[(&GroupEncoder, Crops)],
    ) -> Result<Vec<(usize, Option<Feature>)>, StageError> {
        let mut features = Vec::new();
        if planned.is_empty() {
            return Ok(features);
        }
        let from = from.ok_or_else(|| {
            StageError::Fault("the appearance encoder has no frame to read".into())
        })?;
        let calls: Vec<EmbedCall<'_>> = planned
            .iter()
            .flat_map(|(encoder, crops)| {
                crops.calls.iter().map(|call| EmbedCall {
                    model: &encoder.model,
                    outputs: encoder.kind.outputs(),
                    call,
                })
            })
            .collect();
        let answers = self.card.embed(from, &calls, &self.halt)?;
        let mut outputs = wait_answers(answers, self.answer_bound, &self.halt)?.into_iter();
        for (encoder, crops) in planned {
            let mut row = 0;
            for call in &crops.calls {
                let output = outputs.next().ok_or_else(|| {
                    StageError::Fault("the card gave fewer answers than calls".into())
                })?;
                let (rows, dim, values) =
                    embed::vectors(&output, encoder.kind.output()).map_err(StageError::Fault)?;
                let asked = usize::try_from(call.input.shape[0]).unwrap_or(0);
                if rows != asked || dim != encoder.feature_size {
                    return Err(StageError::Fault(format!(
                        "encoder {} answered {rows} rows of {dim} for {asked} crops of {}",
                        encoder.model, encoder.feature_size
                    )));
                }
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(StageError::Fault(format!(
                        "encoder {} answered a value that is not finite",
                        encoder.model
                    )));
                }
                for (i, values) in values.chunks(dim).enumerate() {
                    // the encoder L2-normalises in its tail, so a zero vector is a crop it saw
                    // nothing in: that detection has no feature
                    let feature = Feature::new(values.to_vec(), dim).ok();
                    if feature.is_none() && !self.warned_zero {
                        self.warned_zero = true;
                        tracing::warn!(
                            model = %encoder.model,
                            "an encoder answered a zero vector for a crop; the detection has no feature"
                        );
                    }
                    features.push((crops.rows[row + i], feature));
                }
                row += rows;
            }
        }
        Ok(features)
    }
}
