//! The engine's [`Analyser`]: one video's frames to boxes and tracks.
//!
//! ```text
//! decoded frame -> shown RGB frame (crop, rotate) -> object detector (letterbox) -> faces (SCRFD)
//!               -> SORT tracker -> boxes with target ids
//! ```
//!
//! The object detector's letterbox resamples with `OBJECT_FILTER`, the resize it was trained
//! with; the photo path's canvas otherwise.
//!
//! The detectors run on every `interval + 1`-th frame (the C++ engine's `interval=1`); the frames
//! between carry the tracker's prediction. With the correlation-filter visual tracker on (the
//! shipped configuration's `visualTrackerType`) every frame is converted to RGB and each target is
//! localized in it, detector frame or not; without it only the detector frames are converted. The branches are the photo path's own: the letterbox and
//! the settle of [`crate::branches::detect`] for the detector, the whole-frame pass, the anchor
//! decode and the NMS of [`crate::branches::faces`] for SCRFD, so a video frame and a photo of the
//! same pixels meet the same models the same way. Faces are tracked as a class of their own beside
//! the objects (face path F of the video engine).
//!
//! The card is behind [`Pixels`]: what makes the shown RGB frame, submits the model calls on it
//! (every call of a frame at once, waited for together) and encodes a still of it. The rules above are tested against a stub of it with no card; `card.rs` is the
//! real one.

use std::sync::Arc;

use gpu_track::BBox;
use gpu_track::config::TrackerConfig;
use gpu_track::dcf::{Dcf, DcfParams, VisualBackend};
use gpu_track::sort::{Detection, FrameResult, SortTracker};
use gpu_video::session::DecodedFrame;

use super::proto::AnalyseRequest;
use super::ring::{HostContract, Lease, Progress, Release, Releaser, Ring, SlotMemory};
use super::sampling::{FrameSize, Geometry, ObjectObs, Source};
use super::sampling::{StillOutcome, StillSchedule};
use super::service::{AnalyseError, Analyser, Observation, Seen};
use super::stage::{Answer, Answered, Answers, BASE_SLOTS, BUSY_BOUND, CALL_TIMEOUT, Halt};
use super::stills;
use crate::branches::{InputSpec, detect, faces};
use crate::kernels::{Filter, Resample};
use crate::wire::plan::FaceSpec;

/// The object detector's resample of a video frame: OpenCV's `INTER_LINEAR` (the plain triangle),
/// what Ultralytics' `LetterBox` and its training loader resize with (ultralytics 8.4.220,
/// `data/augment.py` `LetterBox`, `data/base.py` `load_image`). The photo path's canvas uses the
/// antialiased triangle; on the video gate's measurements (lane v8-video-perf) the two score the
/// same on COCO val and on the judged faces, and the plain one agrees more with the other engine.
const OBJECT_FILTER: Filter = Filter::Bilinear;

/// One model call on the resident frame: the input is written from the frame (a fill, then the
/// resamples) and the named outputs come back.
#[derive(Debug)]
pub struct DeviceCall<'a> {
    /// The model's name.
    pub model: &'a str,
    /// The input tensor.
    pub input: &'a InputSpec,
    /// The value the input is filled with before the resamples write into it.
    pub fill: u8,
    /// The resamples of the frame into the input.
    pub resamples: &'a [Resample],
    /// The outputs to return.
    pub outputs: &'static [&'static str],
}

/// What the analyser needs of the card. A shown frame lives in a slot of the video's ring
/// ([`Ring`]), which the card's memory ([`Pixels::Memory`]) allocates.
pub trait Pixels: Send {
    /// The memory of the video's ring.
    type Memory: SlotMemory;
    /// The visual tracker's backend over the frames this card side keeps; its reads of a frame
    /// are over when a step returns ([`HostCompleteStep`]).
    type Backend: VisualBackend<Error: std::fmt::Display> + HostCompleteStep + Send;

    /// The memory the video's ring allocates its slots from.
    fn memory(&self) -> Arc<Self::Memory>;

    /// A visual tracker backend for one video with `params`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give one.
    fn backend(&mut self, params: DcfParams) -> Result<Self::Backend, AnalyseError>;

    /// The shown frame of `frame` (the crop of `geometry`, turned by the request's rotation) into
    /// the slot `into`. Everything that reads `frame` is finished when this returns: the decoder
    /// reuses its surface after the call.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] for a fault of the card.
    fn convert(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        into: &mut <Self::Memory as SlotMemory>::Buf,
    ) -> Result<(), AnalyseError>;

    /// Writes every call's input from the shown frame `from` and submits the calls together;
    /// never waits for an answer. The answers come back in the order of `calls`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card fails before a call goes out.
    fn submit(
        &mut self,
        from: &Lease<Self::Memory>,
        calls: &[DeviceCall<'_>],
    ) -> Result<Vec<Answer>, AnalyseError>;

    /// The JPEG of the shown frame `from`; host-complete on return (the encoder's stream was
    /// waited for).
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the encode fails.
    fn encode_still(&mut self, from: &Lease<Self::Memory>) -> Result<Vec<u8>, AnalyseError>;

    /// Runs `step` on the visual tracker's view of the held slot `slot`: the lease keeps the slot
    /// allocated and unwritten for the length of the step.
    fn step_with<R>(
        &self,
        slot: &Lease<Self::Memory>,
        step: impl FnOnce(&<Self::Backend as VisualBackend>::Frame) -> R,
    ) -> R;

    /// How the tracker's reads of the slot just stepped end: every call of a backend that ends
    /// with a wait for its stream has finished reading when it returns (plan 06b section 3.3).
    fn release_of_step(&self) -> Release<<Self::Memory as SlotMemory>::Fence>;
}

/// A visual tracker backend whose every call waits for its own stream before it returns, so its
/// reads of a frame are over when a step returns: the correlation filter's card backend (lane A2's
/// `finish`; lane E1 replaces the wait by an event fence) and its host backend.
pub trait HostCompleteStep {}

impl HostCompleteStep for gpu_track::dcf::device::GpuBackend {}
impl HostCompleteStep for gpu_track::dcf::CpuBackend {}

/// The object detector.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectModel {
    /// The model's name.
    pub name: String,
    /// Side of its square input.
    pub input_size: u32,
    /// Letterbox padding value, 0 to 255.
    pub fill: u32,
    /// Detections under this score are dropped (the C++ engine's `pre-cluster-threshold`).
    pub threshold: f32,
}

/// The face detector: the photo plan's settings for it, with the one whole-frame pass.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceModel {
    /// The plan's face settings (the recogniser fields are not read).
    pub spec: FaceSpec,
}

/// What every analyser of the engine shares.
#[derive(Debug, Clone)]
pub struct AnalyserConfig {
    /// The object detector.
    pub objects: ObjectModel,
    /// The face detector.
    pub faces: FaceModel,
    /// The object detector's class names in index order.
    pub labels: Vec<String>,
    /// Frames the object detector skips between two runs.
    pub interval: u32,
    /// Frames the face detector skips between two runs (the faces' own interval, plan 05 section
    /// 3.5); equal to `interval` runs both detectors on the same frames.
    pub faces_interval: u32,
    /// The tracker's settings.
    pub tracker: TrackerConfig,
    /// The correlation-filter tracker's tables when `tracker` selects it (`visualTrackerType`): the
    /// tracker then looks at every frame, so every frame is converted, not only those a detector
    /// runs on.
    pub dcf: Option<DcfParams>,
}

impl AnalyserConfig {
    /// The tracker class id of a face box: one past the object classes.
    fn face_class(&self) -> i32 {
        i32::try_from(self.labels.len()).unwrap_or(i32::MAX)
    }
}

/// Which detectors ran on a frame.
#[derive(Debug, Clone, Copy)]
struct Ran {
    objects: bool,
    faces: bool,
}

/// Both halves of a video's ring.
type RingHalves<M> = (Ring<M>, Releaser<M>);

/// One video's analysis over a card.
pub struct VideoAnalyser<P: Pixels> {
    pixels: P,
    config: Arc<AnalyserConfig>,
    want_faces: bool,
    tracker: SortTracker,
    visual: Option<Dcf<P::Backend>>,
    frame_no: u64,
    /// The video's ring of shown frames, made at the first frame that needs a slot.
    ring: Option<RingHalves<P::Memory>>,
    /// Which frames get a still: decided here, on the frame's own slot, before tracking.
    schedule: StillSchedule,
    halt: Halt,
}

impl<P: Pixels> VideoAnalyser<P> {
    /// An analyser for one request: its faces flag and its still schedule (`sample_every_s`,
    /// `max_stills`).
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give the visual tracker its state.
    pub fn new(
        mut pixels: P,
        config: Arc<AnalyserConfig>,
        request: &AnalyseRequest,
    ) -> Result<Self, AnalyseError> {
        let want_faces = request.want_faces;
        let tracker = SortTracker::new(config.tracker.clone());
        let visual = config
            .dcf
            .clone()
            .map(|params| pixels.backend(params).map(Dcf::new))
            .transpose()?;
        Ok(Self {
            pixels,
            config,
            want_faces,
            tracker,
            visual,
            frame_no: 0,
            ring: None,
            schedule: StillSchedule::new(request.sample_every_s, request.max_stills),
            halt: Halt::new(Box::new(|| None)),
        })
    }

    /// The still of a frame at `t_s` when one is due (only frames a detector ran on qualify):
    /// encoded from the frame's slot, and the schedule told the outcome at once.
    fn still(
        &mut self,
        slot: &mut Lease<P::Memory>,
        t_s: f64,
        run: bool,
    ) -> (StillOutcome, Vec<u8>) {
        if !self.schedule.due(t_s, run) {
            return (StillOutcome::None, Vec::new());
        }
        let settled = stills::settle(self.pixels.encode_still(slot));
        slot.add_reader(Release::HostComplete(HostContract::StillEncodeReturned));
        match settled.0 {
            StillOutcome::Encoded => self.schedule.taken(t_s),
            StillOutcome::Skipped | StillOutcome::None => self.schedule.skipped(t_s),
        }
        settled
    }

    /// A slot of the ring holding the shown frame of `frame`.
    fn shown(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
    ) -> Result<Lease<P::Memory>, AnalyseError> {
        let ring = if let Some((ring, _)) = &self.ring {
            ring
        } else {
            let made = Ring::new(
                self.pixels.memory(),
                BASE_SLOTS,
                geometry.shown,
                Arc::new(Progress::default()),
            )
            .map_err(fault)?;
            &self.ring.insert(made).0
        };
        let mut writing = ring
            .take(geometry.shown, BUSY_BOUND, &self.halt)
            .map_err(fault)?;
        self.pixels.convert(frame, geometry, writing.buf_mut())?;
        Ok(writing.shown())
    }

    /// The detector calls of a frame of `shown` size, submitted together: the object detector's
    /// letterbox, then the face detector's passes.
    fn submit(
        &mut self,
        from: &Lease<P::Memory>,
        shown: FrameSize,
        ran: Ran,
    ) -> Result<Answers, AnalyseError> {
        let objects = ran
            .objects
            .then(|| object_canvas(&self.config.objects, shown))
            .transpose()?;
        let spec = &self.config.faces.spec;
        let face_calls = ran
            .faces
            .then(|| faces::detector_calls(spec, shown.width, shown.height))
            .transpose()
            .map_err(AnalyseError)?;
        let mut calls = Vec::new();
        if let Some(canvas) = &objects {
            calls.push(DeviceCall {
                model: &self.config.objects.name,
                input: &canvas.input,
                fill: canvas.fill,
                resamples: std::slice::from_ref(&canvas.resample),
                outputs: &[detect::OUTPUT],
            });
        }
        for call in face_calls.iter().flatten() {
            calls.push(DeviceCall {
                model: &spec.detector,
                input: &call.input,
                fill: 0,
                resamples: &call.resamples,
                outputs: &faces::scrfd::OUTPUT_NAMES,
            });
        }
        let mut answers = self.pixels.submit(from, &calls)?.into_iter();
        let mut next = || {
            answers
                .next()
                .ok_or_else(|| AnalyseError("the card gave fewer answers than calls".into()))
        };
        let objects = objects.map(|canvas| Ok((next()?, canvas))).transpose()?;
        let faces = face_calls
            .map(|calls| {
                let answers = calls.iter().map(|_| next()).collect::<Result<_, _>>()?;
                Ok::<_, AnalyseError>((answers, calls))
            })
            .transpose()?;
        Ok(Answers { objects, faces })
    }

    /// The detections of a frame's answers, in frame pixels: the objects, then the faces.
    fn settle(
        &self,
        answered: &Answered,
        shown: FrameSize,
    ) -> Result<Vec<Detection>, AnalyseError> {
        let mut found = Vec::new();
        if let Some((outputs, canvas)) = &answered.objects {
            let model = &self.config.objects;
            let boxes = detect::settle(outputs, &canvas.letterbox, shown.width, shown.height)
                .map_err(AnalyseError)?;
            let classes = self.config.labels.len();
            found.extend(
                boxes
                    .frame_boxes()
                    .into_iter()
                    .zip(&boxes.scores)
                    .zip(&boxes.classes)
                    .filter(|&((_, score), &class)| {
                        *score >= model.threshold
                            && usize::try_from(class).is_ok_and(|c| c < classes)
                    })
                    .filter_map(|((b, &score), &class)| detection(b, class, score, shown)),
            );
        }
        if let Some((outputs, calls)) = &answered.faces {
            let spec = &self.config.faces.spec;
            let faces = faces::settle(spec, shown.width, shown.height, calls, outputs)
                .map_err(AnalyseError)?;
            let class = self.config.face_class();
            found.extend(
                faces
                    .dets
                    .boxes
                    .iter()
                    .zip(&faces.dets.scores)
                    .filter_map(|(b, &score)| detection(b.map(f64::from), class, score, shown)),
            );
        }
        Ok(found)
    }

    /// One tracker step on the resident frame: with the visual tracker when the configuration has
    /// one (it localizes every target on this frame and learns from the boxes the step settles on),
    /// else on the boxes alone. `found` is empty on a frame no detector ran on.
    fn step(
        &mut self,
        from: Option<&mut Lease<P::Memory>>,
        found: &[Detection],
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
        let Some(dcf) = self.visual.as_mut() else {
            return Ok(if detected {
                self.tracker.step_classes(found, ran_class)
            } else {
                self.tracker.step_predict_only()
            });
        };
        let from =
            from.ok_or_else(|| AnalyseError("the visual tracker has no frame to read".into()))?;
        let tracker = &mut self.tracker;
        let result = self.pixels.step_with(from, |frame| {
            let mut view = dcf.frame(frame);
            if detected {
                tracker.step_with_classes(found, ran_class, &mut view)
            } else {
                tracker.step_predict_only_with(&mut view)
            }
        });
        from.add_reader(self.pixels.release_of_step());
        result.map_err(fault)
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

/// The object detector's input for a shown frame: the photo path's letterbox, resampled with
/// `OBJECT_FILTER`.
///
/// # Errors
///
/// [`AnalyseError`] for a frame size the letterbox cannot place.
pub fn object_canvas(
    model: &ObjectModel,
    shown: FrameSize,
) -> Result<detect::Canvas, AnalyseError> {
    let mut canvas =
        detect::canvas(model.input_size, model.fill, shown.width, shown.height).map_err(fault)?;
    canvas.resample.filter = OBJECT_FILTER;
    Ok(canvas)
}

fn obs(
    target_id: Option<u64>,
    class_id: i32,
    b: BBox,
    confidence: f32,
    source: Source,
) -> ObjectObs {
    ObjectObs {
        target_id,
        parent_target_id: None,
        source,
        class_id,
        left: b.left,
        top: b.top,
        width: b.width,
        height: b.height,
        confidence,
    }
}

fn fault(e: impl std::fmt::Display) -> AnalyseError {
    AnalyseError(e.to_string())
}

/// A detector box (`x1, y1, x2, y2`, frame pixels) as a tracker detection clamped to the frame;
/// `None` when nothing of it is inside.
fn detection(b: [f64; 4], class_id: i32, confidence: f32, shown: FrameSize) -> Option<Detection> {
    let (w, h) = (f64::from(shown.width), f64::from(shown.height));
    let (x1, y1) = (b[0].clamp(0.0, w), b[1].clamp(0.0, h));
    let (x2, y2) = (b[2].clamp(0.0, w), b[3].clamp(0.0, h));
    (x2 > x1 && y2 > y1).then(|| Detection {
        bbox: BBox::new(x1 as f32, y1 as f32, (x2 - x1) as f32, (y2 - y1) as f32),
        class_id,
        confidence,
    })
}

/// A tracker box cut to the frame: a target near an edge keeps predicting past it.
fn clamp_box(b: BBox, shown: FrameSize) -> BBox {
    let (w, h) = (shown.width as f32, shown.height as f32);
    let left = b.left.clamp(0.0, w);
    let top = b.top.clamp(0.0, h);
    let right = (b.left + b.width).clamp(0.0, w);
    let bottom = (b.top + b.height).clamp(0.0, h);
    BBox::new(left, top, right - left, bottom - top)
}

impl<P: Pixels> Analyser for VideoAnalyser<P> {
    fn observe(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        t_s: f64,
    ) -> Result<Seen, AnalyseError> {
        let shown = geometry.shown;
        let ran = Ran {
            objects: self
                .frame_no
                .is_multiple_of(u64::from(self.config.interval) + 1),
            faces: self.want_faces
                && self
                    .frame_no
                    .is_multiple_of(u64::from(self.config.faces_interval) + 1),
        };
        let run = ran.objects || ran.faces;
        self.frame_no += 1;
        if !run && self.visual.is_none() {
            let result = self.tracker.step_predict_only();
            return Ok(Seen::without_still(self.observation(
                &[],
                result,
                shown,
                false,
            )));
        }
        let mut slot = self.shown(frame, geometry)?;
        let answers = run.then(|| self.submit(&slot, shown, ran)).transpose()?;
        let (still, jpeg) = self.still(&mut slot, t_s, run);
        let found = match answers {
            Some(answers) => {
                let answered = answers.wait_all(CALL_TIMEOUT + BUSY_BOUND).map_err(fault)?;
                self.settle(&answered, shown)?
            }
            None => Vec::new(),
        };
        let result = self.step(Some(&mut slot), &found, ran)?;
        slot.release();
        Ok(Seen {
            obs: self.observation(&found, result, shown, run),
            still,
            jpeg,
        })
    }
}

#[cfg(test)]
mod tests;
