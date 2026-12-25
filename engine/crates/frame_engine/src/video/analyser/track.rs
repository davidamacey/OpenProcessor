//! The track side of a video ([`TrackHalf`]): the tickets in display order, each frame's answers
//! settled into detections, the trackers stepped on the held slot, and the boxes the frame shows.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError};
use gpu_track::appearance::Feature;
use gpu_track::classes::{ClassStepError, ClassTrackers};
use gpu_track::dcf::Dcf;
use gpu_track::profile::Resolution;
use gpu_track::sort::{Detection, FrameResult};
use gpu_track::visual::NoVisual;

use super::appearance::{Cutout, Settled};
use super::boxes::{clamp_box, detection, face_rect, obs};
use super::crop_vectors::CropVectors;
use super::{AnalyserConfig, TrackCard, fault};
use crate::branches::{detect, faces};
use crate::video::metrics::{StageClock, StageName};
use crate::video::ring::{Lease, Progress, Releaser, RingCloser};
use crate::video::sampling::{FrameObs, FrameSize, Source};
use crate::video::service::{AnalyseError, Observation};
use crate::video::stage::{Answered, Flow, Halt, Next, POLL, Ran, StageError, Ticket, TrackStage};

/// The track side over a card.
pub(super) struct TrackHalf<T: TrackCard> {
    pub(super) card: T,
    pub(super) config: Arc<AnalyserConfig>,
    pub(super) trackers: ClassTrackers,
    /// Which group takes each class of this video's detector, and the faces.
    pub(super) resolution: Resolution,
    /// One entry per group of the profile: that group's correlation filter, when its file has one.
    pub(super) visuals: Vec<Option<Dcf<T::Backend>>>,
    pub(super) tickets: Receiver<Flow<T::Memory>>,
    pub(super) releaser: Releaser<T::Memory>,
    pub(super) progress: Arc<Progress>,
    pub(super) halt: Halt,
    pub(super) answer_bound: Duration,
    pub(super) next_seq: u64,
    pub(super) clock: StageClock,
    /// Whether the video's zero-vector warning was given.
    pub(super) warned_zero: bool,
    /// What the video remembers of the track vectors the crop encoder makes.
    pub(super) crops: CropVectors,
}

impl<T: TrackCard> TrackHalf<T> {
    /// The next message of the decode side, polling the halt.
    fn receive(&self) -> Result<Flow<T::Memory>, StageError> {
        loop {
            match self.tickets.recv_timeout(POLL) {
                Ok(flow) => return Ok(flow),
                Err(RecvTimeoutError::Timeout) => self.halt.check()?,
                Err(RecvTimeoutError::Disconnected) => {
                    self.halt.check()?;
                    return Err(StageError::Fault(
                        "the decode stage ended without the end of the stream".into(),
                    ));
                }
            }
        }
    }

    /// One frame's ticket to its boxes: the answers settled, the tracker stepped, the slot back.
    fn track(&mut self, ticket: Ticket<T::Memory>) -> Result<Next, StageError> {
        let Ticket {
            shown,
            mut slot,
            answers,
            still,
            jpeg,
        } = ticket;
        if shown.seq != self.next_seq {
            return Err(StageError::Fault(format!(
                "frame {} came where frame {} was due",
                shown.seq, self.next_seq
            )));
        }
        self.next_seq += 1;
        let size = shown.geometry.shown;
        let settled = match answers {
            Some(answers) => {
                let started = Instant::now();
                let answered = answers.wait_all(self.answer_bound, &self.halt)?;
                let settled = self
                    .settle(&answered, size)
                    .map_err(|e| StageError::Fault(e.0))?;
                self.clock.add(StageName::Answers, started.elapsed());
                self.clock.blocking();
                settled
            }
            None => Settled::default(),
        };
        // the crops of this frame's detections go to their groups' encoders, from the held slot,
        // before the tracker steps: its association reads the features
        let started = Instant::now();
        let features = self.features(slot.as_mut(), &settled)?;
        if features.iter().any(Option::is_some) {
            self.clock.add(StageName::Answers, started.elapsed());
            self.clock.blocking();
        }
        let (found, cuts) = (settled.found, settled.cuts);
        let started = Instant::now();
        let mut result = self
            .step(slot.as_mut(), &found, features, shown.ran)
            .map_err(|e| StageError::Fault(e.0))?;
        self.clock.add(StageName::Track, started.elapsed());
        if self.visuals.iter().any(Option::is_some) {
            self.clock.blocking();
        }
        // the crop encoder's vectors of the targets the step reported, from the slot still held
        let started = Instant::now();
        let track_vectors =
            self.crop_vectors(slot.as_mut(), &found, &cuts, &result, size, shown.ran)?;
        if !track_vectors.is_empty() {
            self.clock.add(StageName::Answers, started.elapsed());
            self.clock.blocking();
        }
        if let Some(slot) = slot {
            slot.release();
        }
        self.progress.bump();
        let (appearance, ended_appearance) = (
            std::mem::take(&mut result.features),
            std::mem::take(&mut result.ended_appearance),
        );
        let obs = self.observation(&found, result, size, shown.ran.any());
        Ok(Next::Frame {
            obs: FrameObs {
                t_s: shown.t_s,
                size,
                inferred: obs.inferred,
                objects: obs.objects,
                terminated: obs.terminated,
                features: appearance,
                ended_appearance,
                track_vectors,
                decode_errors: shown.decode_errors,
            },
            still,
            jpeg,
        })
    }
}

impl<T: TrackCard> TrackStage for TrackHalf<T> {
    fn next(&mut self) -> Result<Next, StageError> {
        let started = Instant::now();
        let flow = self.receive();
        self.clock.add(StageName::Wait, started.elapsed());
        match flow? {
            Flow::Frame(ticket) => self.track(ticket),
            Flow::End(end) => Ok(Next::End(end)),
        }
    }

    fn closer(&self) -> RingCloser {
        self.releaser.closer()
    }

    fn clock(&mut self) -> &mut StageClock {
        &mut self.clock
    }
}

impl<T: TrackCard> TrackHalf<T> {
    /// The detections of a frame's answers, in frame pixels: the objects, then the faces, each with
    /// the rectangle and landmarks its appearance crop is cut from.
    fn settle(&self, answered: &Answered, shown: FrameSize) -> Result<Settled, AnalyseError> {
        let mut settled = Settled::default();
        if let Some((outputs, canvas)) = &answered.objects {
            let model = self.config.objects.as_ref().ok_or_else(|| {
                AnalyseError("an object detector answered for a video that runs none".into())
            })?;
            let boxes = detect::settle(outputs, &canvas.letterbox, shown.width, shown.height)
                .map_err(AnalyseError)?;
            let classes = self.config.labels.len();
            for (i, (b, (&score, &class))) in boxes
                .frame_boxes()
                .into_iter()
                .zip(boxes.scores.iter().zip(&boxes.classes))
                .enumerate()
            {
                if score < model.threshold || !usize::try_from(class).is_ok_and(|c| c < classes) {
                    continue;
                }
                if let Some(d) = detection(b, class, score, shown) {
                    settled.push(
                        d,
                        Cutout {
                            rect: boxes.rects[i],
                            landmarks: None,
                        },
                    );
                }
            }
        }
        if let Some((outputs, calls)) = &answered.faces {
            let spec = &self.config.faces.spec;
            let faces = faces::settle(spec, shown.width, shown.height, calls, outputs)
                .map_err(AnalyseError)?;
            let class = self.config.face_class();
            for ((b, &score), landmarks) in faces
                .dets
                .boxes
                .iter()
                .zip(&faces.dets.scores)
                .zip(&faces.dets.landmarks)
            {
                if let Some(d) = detection(b.map(f64::from), class, score, shown) {
                    settled.push(
                        d,
                        Cutout {
                            rect: face_rect(b, shown),
                            landmarks: Some(*landmarks),
                        },
                    );
                }
            }
        }
        Ok(settled)
    }

    /// One step of every group on the resident frame: each group with a correlation filter
    /// localizes its targets on this frame and learns from the boxes the step settles on, the
    /// others work on the boxes alone. `found` is empty on a frame no detector ran on.
    fn step(
        &mut self,
        from: Option<&mut Lease<T::Memory>>,
        found: &[Detection],
        features: Vec<Option<Feature>>,
        ran: Ran,
    ) -> Result<FrameResult, AnalyseError> {
        let face_class = self.config.face_class();
        let detected = ran.objects || ran.faces;
        let ran_class = |class: i32| {
            if class == face_class {
                ran.faces
            } else {
                ran.objects
            }
        };
        if self.visuals.iter().all(Option::is_none) {
            if !detected {
                return Ok(self.trackers.step_predict_only());
            }
            let mut none: Vec<Option<NoVisual>> = self.visuals.iter().map(|_| None).collect();
            return self
                .trackers
                .step_with(found, features, ran_class, &mut none)
                .map_err(|e| class_fault(&e));
        }
        let from =
            from.ok_or_else(|| AnalyseError("the visual tracker has no frame to read".into()))?;
        for dcf in self.visuals.iter().flatten() {
            self.card.await_convert(from, dcf.backend())?;
        }
        let (trackers, visuals) = (&mut self.trackers, &mut self.visuals);
        let result = self.card.step_with(from, |frame| {
            let mut views: Vec<_> = visuals
                .iter_mut()
                .map(|visual| visual.as_mut().map(|dcf| dcf.frame(frame)))
                .collect();
            if detected {
                trackers.step_with(found, features, ran_class, &mut views)
            } else {
                trackers.step_predict_only_with(&mut views)
            }
        });
        let released = self.release_visuals(from);
        match (result, released) {
            (Ok(result), Ok(())) => Ok(result),
            (Ok(_), Err(released)) => Err(released),
            // the step's own error is the cause; the release's is only logged
            (Err(step), Ok(())) => Err(class_fault(&step)),
            (Err(step), Err(released)) => {
                tracing::error!("the step's release failed too: {released}");
                Err(class_fault(&step))
            }
        }
    }

    /// Hands the fence of each group's reads of the slot to the slot, so its next writer waits for
    /// them on the card.
    fn release_visuals(&self, from: &mut Lease<T::Memory>) -> Result<(), AnalyseError> {
        let mut failed = None;
        for dcf in self.visuals.iter().flatten() {
            match self.card.release_of_step(dcf.backend()) {
                Ok(release) => from.add_reader(release),
                Err(e) => {
                    failed.get_or_insert(e);
                }
            }
        }
        failed.map_or(Ok(()), Err)
    }

    /// The boxes of a frame: each reported target (at the box of the detection it was matched to
    /// on a frame the detectors ran, else at the tracker's), and, on such a frame, every detection
    /// no target took as a box with no track, so a still shows what the detectors found even where
    /// the tracker has not yet confirmed it (the C++ engine's `nvtracker` passed these through).
    fn observation(
        &self,
        found: &[Detection],
        result: FrameResult,
        shown: FrameSize,
        inferred: bool,
    ) -> Observation {
        let face_class = self.config.face_class();
        let source_of = |class_id: i32| {
            if class_id == face_class {
                Source::Faces
            } else {
                Source::Objects
            }
        };
        let mut taken = vec![false; found.len()];
        let mut objects = Vec::new();
        for r in &result.reports {
            let matched = r.detection.and_then(|i| {
                if let Some(t) = taken.get_mut(i) {
                    *t = true;
                }
                found.get(i)
            });
            let (bbox, confidence) =
                matched.map_or((r.bbox, r.confidence), |d| (d.bbox, d.confidence));
            if bbox.width > 0.0 && bbox.height > 0.0 {
                objects.push(obs(
                    Some(r.id),
                    r.class_id,
                    clamp_box(bbox, shown),
                    confidence,
                    source_of(r.class_id),
                ));
            }
        }
        for (d, _) in found.iter().zip(&taken).filter(|(_, t)| !**t) {
            objects.push(obs(
                None,
                d.class_id,
                d.bbox,
                d.confidence,
                source_of(d.class_id),
            ));
        }
        Observation {
            inferred,
            objects,
            terminated: result.terminated,
        }
    }
}

fn class_fault<E: std::fmt::Display>(e: &ClassStepError<E>) -> AnalyseError {
    match e {
        ClassStepError::Input(input) => fault(input),
        ClassStepError::Visual { group, error } => fault(format!("group `{group}`: {error}")),
    }
}
