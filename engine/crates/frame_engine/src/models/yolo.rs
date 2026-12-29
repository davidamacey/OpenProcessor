//! The YOLO detectors (YOLO11, YOLO26, the plate detector) and the pose, classification and
//! oriented-box models of both families as a family of the in-process path (card P2.4): wiring only,
//! behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`YoloBuilder`] reads a converted model's manifest, checks its architecture is a box or
//! oriented-box detector, a pose network or a classifier (`yolors::arch::Spec`; a segmentation
//! network is refused) and lowers it at the manifest's input size, for the memory plan of the
//! session's arena.
//! The wired session is [`yolors::exec::DeviceSession`]: the card runs the network and its decode
//! and NMS, and [`YoloForward`] gives the answer as the model server's `output0`, `[rows, 300, 6]`
//! rows of `[x1, y1, x2, y2, score, class]` in input pixels, zero padded, which is what
//! `branches::detect` reads. A pose model's rows carry the key points after the six values,
//! `[rows, 300, 6 + 3 * K]` with `x, y, visibility` per key point in input pixels, which is what
//! `branches::pose` reads; the detect branch refuses rows of that width. A classifier answers
//! `[rows, classes]`, the probability of each class in the head's order, which no branch of a plan
//! reads: it is called through the tensor route. So is an oriented-box model, whose `output0` is
//! `[rows, 300, 7]` rows of `[cx, cy, w, h, score, class, angle]` (see `yolo/obb.rs`).

use gpu_frame::CallSuppression;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{DeviceSource, shared_arena_bytes};
use gpu_nn::net::fp16::Precision;
use gpu_nn::reference::nms::overlap;
use gpu_nn::shape::{Suppress, SuppressParams};
use gpu_runtime::{DeviceBackend, Fault};
use yolors::arch::{Spec, Task, lower};
use yolors::manifest::Manifest;
use yolors::{Answer, AnswerShape, Detection, SpecError};

use super::job::{InferJob, Outputs};
use super::wired::{
    Forward, Launch, Pending, SessionPlan, WiredBuilder, Wiring, dim, first_input_hw, first_inputs,
    fp32, not_queued,
};

mod obb;
mod tasks;

use obb::{keep_asked_oriented, pack_oriented};
use tasks::pack_classes;

pub(super) use tasks::planned_shapes;

/// Rows the detector's `output0` carries per image (`dims: [300, 6]` of the tracked configs).
pub const OUTPUT_ROWS: usize = 300;
/// The name of the detector's output.
pub const OUTPUT: &str = "output0";

/// Why a detector is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum YoloError {
    /// The manifest or its spec is not a network this build knows, or it cannot be lowered.
    #[error("yolo manifest: {0}")]
    Spec(#[from] SpecError),
    /// The network is a segmentation network: the engine has no answer form for its task.
    #[error("{0:?} has no answer form in the engine")]
    Task(Task),
    /// A pose network whose key points are not `x, y, visibility`: the engine answers triples.
    #[error("a pose network's key points are x, y and visibility; this one has {0} values each")]
    KeypointValues(usize),
}

/// What one row of a model's answer holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    /// Boxes only: `[x1, y1, x2, y2, score, class]`.
    Boxes,
    /// Boxes with `keypoints` key points of `x, y, visibility` each.
    Pose {
        /// The model's `kpt_shape[0]`.
        keypoints: usize,
    },
    /// A classifier's answer, one row per image: the probability of each class, in the head's
    /// order. The names are the model's own `class_names`.
    Classes {
        /// The classes of the head.
        classes: usize,
    },
    /// Oriented boxes: `[cx, cy, w, h, score, class, angle]`, the head's own values.
    Oriented,
}

/// Values per key point of a pose answer.
pub const KEYPOINT_VALUES: usize = 3;

/// Whether the TensorRT executor can serve a network of `task`: its tail reads the box and class
/// maps of a box head and, for a pose head, the key-point maps or, for an oriented-box head, the
/// angle maps, or a classifier's logits, and the export cuts an engine of those four tasks only. A
/// segmentation network runs on the `rust` executor only.
#[must_use]
pub fn has_tensorrt_form(task: Task) -> bool {
    matches!(task, Task::Detect | Task::Pose | Task::Obb | Task::Classify)
}

impl RowKind {
    /// What the rows of `spec`'s answers at `hw` hold.
    ///
    /// # Errors
    ///
    /// [`YoloError::Task`] for a segmentation network;
    /// [`YoloError::KeypointValues`] for key points that are not `x, y, visibility`.
    pub fn of(spec: &Spec, hw: (usize, usize)) -> Result<Self, YoloError> {
        let shape = AnswerShape::of(spec, hw);
        match shape.task {
            Task::Detect => Ok(Self::Boxes),
            Task::Pose if shape.kpt_dims == KEYPOINT_VALUES => Ok(Self::Pose {
                keypoints: shape.extra / KEYPOINT_VALUES,
            }),
            Task::Pose => Err(YoloError::KeypointValues(shape.kpt_dims)),
            Task::Classify => Ok(Self::Classes {
                classes: shape.classes,
            }),
            Task::Obb => Ok(Self::Oriented),
            other @ Task::Segment => Err(YoloError::Task(other)),
        }
    }

    /// Values in one row of the answer.
    #[must_use]
    pub fn row_width(self) -> usize {
        match self {
            Self::Boxes => 6,
            Self::Pose { keypoints } => 6 + KEYPOINT_VALUES * keypoints,
            Self::Classes { classes } => classes,
            Self::Oriented => obb::ROW_VALUES,
        }
    }

    /// The shape of `output0` for `images` images.
    fn output_shape(self, images: usize) -> Vec<i64> {
        match self {
            Self::Boxes | Self::Pose { .. } | Self::Oriented => {
                vec![dim(images), dim(OUTPUT_ROWS), dim(self.row_width())]
            }
            Self::Classes { classes } => vec![dim(images), dim(classes)],
        }
    }
}

/// The memory plan of one detector's session at the precision it serves: the one arena the session
/// allocates for every input shape it serves, which the governor's lease must equal.
pub struct YoloPlan {
    programs: Vec<((usize, usize), Program)>,
    precision: Precision,
    kind: RowKind,
}

impl YoloPlan {
    /// What the rows of the model's answers hold.
    #[must_use]
    pub fn kind(&self) -> RowKind {
        self.kind
    }

    /// The input shapes the session serves, `(height, width)`, in the order they were given.
    #[must_use]
    pub fn shapes(&self) -> Vec<(usize, usize)> {
        self.programs.iter().map(|(hw, _)| *hw).collect()
    }
}

impl SessionPlan for YoloPlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        let programs: Vec<&Program> = self.programs.iter().map(|(_, p)| p).collect();
        shared_arena_bytes(
            &programs,
            self.precision == Precision::Fp16,
            max_batch as usize,
        )
        .map_err(|e| e.to_string())
    }
}

/// Builds one YOLO detector.
pub type YoloBuilder<D> = WiredBuilder<D, YoloPlan>;

impl<D: DeviceBackend> YoloBuilder<D> {
    /// A builder of the detector `manifest` describes.
    ///
    /// # Errors
    ///
    /// [`YoloError::Spec`] when the manifest is not a YOLO network this build takes;
    /// [`YoloError::Task`] when it is a segmentation network.
    pub fn new(manifest: &Manifest, wiring: Wiring<D>) -> Result<Self, YoloError> {
        Self::with_precision(manifest, wiring, Precision::Fp32)
    }

    /// [`Self::new`] for a detector the session serves at `precision`: its arena is planned for
    /// that precision.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_precision(
        manifest: &Manifest,
        wiring: Wiring<D>,
        precision: Precision,
    ) -> Result<Self, YoloError> {
        let spec = Spec::from_manifest(manifest)?;
        Self::with_spec_at(manifest, &spec, wiring, precision)
    }

    /// A builder of the detector `spec` (already checked against the family's template) at the
    /// manifest's input size.
    ///
    /// # Errors
    ///
    /// [`YoloError::Spec`] when the manifest has no input size or `spec` cannot be lowered;
    /// [`YoloError::Task`] when it is a segmentation network.
    #[cfg(test)]
    pub fn with_spec(
        manifest: &Manifest,
        spec: &Spec,
        wiring: Wiring<D>,
    ) -> Result<Self, YoloError> {
        Self::with_spec_at(manifest, spec, wiring, Precision::Fp32)
    }

    /// `Self::with_spec` for a detector the session serves at `precision`.
    ///
    /// # Errors
    ///
    /// As `Self::with_spec`.
    pub fn with_spec_at(
        manifest: &Manifest,
        spec: &Spec,
        wiring: Wiring<D>,
        precision: Precision,
    ) -> Result<Self, YoloError> {
        let hw = manifest.input_hw()?;
        Self::with_shapes(spec, wiring, precision, &[hw])
    }

    /// A builder of the detector `spec` served at each of `shapes` (`(height, width)`, at least
    /// one) from one arena: the lease is the largest plan of the session's precision over every
    /// shape ([`gpu_nn::net::cuda::shared_arena_bytes`]).
    ///
    /// # Errors
    ///
    /// [`YoloError::Spec`] when a shape cannot be lowered or none was given; [`YoloError::Task`]
    /// when it is a segmentation network.
    pub fn with_shapes(
        spec: &Spec,
        wiring: Wiring<D>,
        precision: Precision,
        shapes: &[(usize, usize)],
    ) -> Result<Self, YoloError> {
        let first = *shapes.first().ok_or_else(|| {
            SpecError::Manifest("a detector is served at at least one shape".into())
        })?;
        let kind = RowKind::of(spec, first)?;
        let programs = shapes
            .iter()
            .map(|&hw| Ok((hw, lower(spec, hw)?.program)))
            .collect::<Result<Vec<_>, SpecError>>()?;
        Ok(Self::with_plan(
            YoloPlan {
                programs,
                precision,
                kind,
            },
            wiring,
        ))
    }
}

/// A detector's session as the forward pass reads it: `batch` images of the shape `hw` (`(height,
/// width)`, one of the shapes the session was built for) from device ranges.
pub trait DetectRun: Send + 'static {
    /// The model's own suppression at `hw`; `None` when the session has no suppression of its own
    /// to set (an end-to-end head keeps its top rows).
    ///
    /// # Errors
    ///
    /// A shape the session was not built for, as the runtime's [`Fault`].
    fn suppression_defaults(&mut self, hw: (usize, usize))
    -> Result<Option<SuppressParams>, Fault>;

    /// Each image's answer; `suppression` is one row per image of the batch for a session that has
    /// suppression of its own, `None` for the model's own settings.
    ///
    /// # Errors
    ///
    /// The session's failure, as the runtime's [`Fault`].
    fn detect(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault>;

    /// [`Self::detect`] split in two: the batch is queued on the card ([`Launch::Queued`]) and
    /// [`Self::finish`] answers it. The default answers at once ([`Launch::Done`]).
    ///
    /// # Errors
    ///
    /// As [`Self::detect`].
    fn launch(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Launch<Vec<Answer>>, Fault> {
        self.detect(hw, batch, parts, suppression).map(Launch::Done)
    }

    /// Each image's answer to a batch [`Self::launch`] queued.
    ///
    /// # Errors
    ///
    /// The session's failure; [`Fault::Failed`] for a batch this session did not queue (the
    /// default: a session that queues nothing).
    fn finish(&mut self, pending: Pending) -> Result<Vec<Answer>, Fault> {
        let _ = pending;
        Err(not_queued())
    }
}

impl DetectRun for Box<dyn DetectRun> {
    fn suppression_defaults(
        &mut self,
        hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        (**self).suppression_defaults(hw)
    }

    fn detect(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        (**self).detect(hw, batch, parts, suppression)
    }

    fn launch(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Launch<Vec<Answer>>, Fault> {
        (**self).launch(hw, batch, parts, suppression)
    }

    fn finish(&mut self, pending: Pending) -> Result<Vec<Answer>, Fault> {
        (**self).finish(pending)
    }
}

/// How a batch's suppression is settled: the model's own, a row per image for the session's
/// suppression, or (a session with none to set) a floor, one row per object and a row limit applied
/// to its answers.
enum Setting {
    Own,
    Device(Vec<SuppressParams>),
    Narrow(Vec<CallSuppression>),
}

/// `ask` over the model's own `defaults`.
fn resolved(defaults: SuppressParams, ask: &CallSuppression) -> SuppressParams {
    SuppressParams {
        rule: Suppress {
            conf: ask.conf.unwrap_or(defaults.rule.conf),
            iou: ask.iou.unwrap_or(defaults.rule.iou),
            agnostic: ask.agnostic.unwrap_or(defaults.rule.agnostic),
        },
        max_det: ask.max_det.unwrap_or(defaults.max_det),
    }
}

/// Overlap above which an end-to-end head's row repeats a better row of its own class. The head is
/// trained to give one row per object and often gives two (a pair above this in 40 of 200 COCO
/// val2017 photos at the 0.25 floor). At this value no labelled object of those photos was lost, at
/// 0.6 one was; it is also Ultralytics' default `iou` for the heads that suppress.
const REPEAT_IOU: f32 = 0.7;

/// Overlap above which a row repeats a better row of another class: one object read as two classes
/// (car and truck). All 11 such pairs in the same photos were above 0.98; over all of val2017's
/// labels no person overlaps another object (the couch they lie on) by more than this.
const REPEAT_IOU_ANY_CLASS: f32 = 0.95;

/// `answer` with the rows at or below `conf` dropped, one row kept per object
/// ([`one_per_object`]) and at most `max_det` rows (rows are best first). Oriented rows take the
/// floor and the limit only ([`keep_asked_oriented`]). A classifier's answer has no rows and passes
/// unchanged.
fn narrowed(mut answer: Answer, ask: &CallSuppression) -> Answer {
    match &mut answer {
        Answer::Detections(d) => keep_asked(&mut d.rows, ask, |r| r),
        Answer::Posed(p) => keep_asked(&mut p.rows, ask, |r| &r.detection),
        Answer::Oriented(o) => keep_asked_oriented(&mut o.rows, ask),
        // probabilities, not rows; and the task the family refuses at load
        Answer::Classes(_) | Answer::Segmented(_) => {}
    }
    answer
}

/// Drops each row that repeats a better kept row; `rows` are best first.
fn one_per_object<R>(rows: &mut Vec<R>, detection: impl Fn(&R) -> &Detection) {
    let mut kept: Vec<Detection> = Vec::with_capacity(rows.len());
    rows.retain(|r| {
        let d = detection(r);
        let repeats = kept.iter().any(|k| {
            let limit = if k.class == d.class {
                REPEAT_IOU
            } else {
                REPEAT_IOU_ANY_CLASS
            };
            overlap(&k.bbox, &d.bbox) > limit
        });
        if !repeats {
            kept.push(*d);
        }
        !repeats
    });
}

fn keep_asked<R>(rows: &mut Vec<R>, ask: &CallSuppression, detection: impl Fn(&R) -> &Detection) {
    if let Some(conf) = ask.conf {
        rows.retain(|r| detection(r).score > conf);
    }
    one_per_object(rows, detection);
    if let Some(max) = ask.max_det {
        rows.truncate(max as usize);
    }
}

/// The forward pass of a box or oriented-box detector, a pose model or a classifier: calls batched
/// into one run, answered as `output0`.
pub struct YoloForward<R: DetectRun> {
    run: R,
    kind: RowKind,
}

impl<R: DetectRun> YoloForward<R> {
    /// The forward pass over the box detector `run`.
    pub fn new(run: R) -> Self {
        Self::of(run, RowKind::Boxes)
    }

    /// The forward pass over `run`, whose rows are of `kind`.
    pub fn of(run: R, kind: RowKind) -> Self {
        Self { run, kind }
    }

    /// The setting of the batch `jobs` make: their asks, each over the model's own for its images.
    ///
    /// # Errors
    ///
    /// [`Fault::Refused`] naming the first call whose values the model cannot take, so the runtime
    /// answers that call alone and runs the others; the session's own failure otherwise.
    fn setting(
        &mut self,
        hw: (usize, usize),
        jobs: &[&InferJob],
        rows: &[usize],
    ) -> Result<Setting, Fault> {
        if matches!(self.kind, RowKind::Classes { .. }) {
            // nothing to floor, suppress or limit: a call that asks for any of it is refused
            let asked = jobs
                .iter()
                .position(|j| j.suppression != CallSuppression::NONE);
            return match asked {
                Some(job) => Err(Fault::Refused {
                    job,
                    message: "a classifier has no boxes to suppress".to_owned(),
                }),
                None => Ok(Setting::Own),
            };
        }
        let defaults = self.run.suppression_defaults(hw)?;
        if defaults.is_some() && jobs.iter().all(|j| j.suppression == CallSuppression::NONE) {
            return Ok(Setting::Own);
        }
        let mut device = Vec::new();
        let mut narrow = Vec::new();
        for (at, (job, &n)) in jobs.iter().zip(rows).enumerate() {
            let ask = job.suppression;
            let refuse = |message: String| Fault::Refused { job: at, message };
            if let Some(own) = defaults {
                let wanted = resolved(own, &ask);
                wanted
                    .check()
                    .map_err(|why| refuse(format!("suppression of this call: {why}")))?;
                device.extend(std::iter::repeat_n(wanted, n));
            } else {
                if let Some(field) = no_suppression_field(&ask) {
                    return Err(refuse(format!(
                        "this model has no suppression of its own to set: {field} is refused (conf and max_det apply)"
                    )));
                }
                narrow.extend(std::iter::repeat_n(ask, n));
            }
        }
        Ok(if defaults.is_some() {
            Setting::Device(device)
        } else {
            Setting::Narrow(narrow)
        })
    }
}

/// The field of `ask` a model with no suppression of its own cannot take, if it asks for one.
fn no_suppression_field(ask: &CallSuppression) -> Option<&'static str> {
    if ask.iou.is_some() {
        Some("iou")
    } else if ask.agnostic.is_some() {
        Some("agnostic")
    } else {
        None
    }
}

/// What a detector batch is before the card runs it: its device ranges, shape, rows per call and
/// the suppression its calls asked for.
struct Prepared {
    parts: Vec<DeviceSource>,
    hw: (usize, usize),
    rows: Vec<usize>,
    batch: usize,
    setting: Setting,
}

impl Prepared {
    /// The suppression rows the session writes, one per image; `None` for the model's own.
    fn device(&self) -> Option<&[SuppressParams]> {
        match &self.setting {
            Setting::Device(rows) => Some(rows.as_slice()),
            _ => None,
        }
    }
}

/// A batch [`YoloForward::launch`] queued: the session's record of it and what its answer is cut
/// by.
struct QueuedDetect {
    pending: Pending,
    rows: Vec<usize>,
    batch: usize,
    setting: Setting,
}

impl<R: DetectRun> YoloForward<R> {
    fn prepare(&mut self, jobs: &[&InferJob]) -> Result<Prepared, Fault> {
        let (parts, rows) = first_inputs(jobs)?;
        let hw = first_input_hw(jobs)?;
        let batch: usize = rows.iter().sum();
        let setting = self.setting(hw, jobs, &rows)?;
        Ok(Prepared {
            parts,
            hw,
            rows,
            batch,
            setting,
        })
    }

    /// Each call's `output0` from the session's `answers` to a batch of `batch` images, `rows`
    /// per call, narrowed by `setting` where the session could not suppress.
    fn answer(
        &self,
        (batch, rows, setting): (usize, &[usize], &Setting),
        mut answers: Vec<Answer>,
    ) -> Result<Vec<Outputs>, Fault> {
        if answers.len() != batch {
            return Err(Fault::Failed(format!(
                "a detector answered {} images of {batch}",
                answers.len()
            )));
        }
        if let Setting::Narrow(asks) = setting {
            answers = answers
                .into_iter()
                .zip(asks)
                .map(|(a, ask)| narrowed(a, ask))
                .collect();
        }
        let mut at = 0;
        rows.iter()
            .map(|&n| {
                let values = pack_kind(&answers[at..at + n], self.kind)?;
                at += n;
                Ok(vec![fp32(OUTPUT, self.kind.output_shape(n), &values)])
            })
            .collect()
    }
}

impl<R: DetectRun> Forward for YoloForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let p = self.prepare(jobs)?;
        let answers = self.run.detect(p.hw, p.batch, &p.parts, p.device())?;
        self.answer((p.batch, &p.rows, &p.setting), answers)
    }

    fn launch(&mut self, jobs: &[&InferJob]) -> Result<Launch, Fault> {
        let p = self.prepare(jobs)?;
        match self.run.launch(p.hw, p.batch, &p.parts, p.device())? {
            Launch::Done(answers) => self
                .answer((p.batch, &p.rows, &p.setting), answers)
                .map(Launch::Done),
            Launch::Queued(pending) => Ok(Launch::Queued(Pending::new(QueuedDetect {
                pending,
                rows: p.rows,
                batch: p.batch,
                setting: p.setting,
            }))),
        }
    }

    fn finish(&mut self, _jobs: &[&InferJob], pending: Pending) -> Result<Vec<Outputs>, Fault> {
        let queued: QueuedDetect = pending.take()?;
        let answers = self.run.finish(queued.pending)?;
        self.answer((queued.batch, &queued.rows, &queued.setting), answers)
    }
}

/// The rows of `answers` as the server's `output0` of a model whose rows are of `kind`.
fn pack_kind(answers: &[Answer], kind: RowKind) -> Result<Vec<f32>, Fault> {
    match kind {
        RowKind::Boxes => pack(answers),
        RowKind::Pose { keypoints } => pack_posed(answers, keypoints),
        RowKind::Classes { classes } => pack_classes(answers, classes),
        RowKind::Oriented => pack_oriented(answers),
    }
}

/// The rows of a pose model's `answers` as the server's `output0`: `[x1, y1, x2, y2, score, class]`
/// and then `x, y, visibility` of each of the `keypoints` key points per detection, best first,
/// then zeros up to [`OUTPUT_ROWS`] per image.
///
/// # Errors
///
/// [`Fault::Failed`] for an answer that is not a pose model's, has more rows than the output holds,
/// or has a detection with another number of key points or a key point with no visibility.
pub fn pack_posed(answers: &[Answer], keypoints: usize) -> Result<Vec<f32>, Fault> {
    let width = RowKind::Pose { keypoints }.row_width();
    let mut out = vec![0.0; answers.len() * OUTPUT_ROWS * width];
    for (image, answer) in answers.iter().enumerate() {
        let poses = answer
            .posed()
            .ok_or_else(|| Fault::Failed("a pose model gave another task's answer".into()))?;
        if poses.rows.len() > OUTPUT_ROWS {
            return Err(Fault::Failed(format!(
                "{} detections for an output of {OUTPUT_ROWS} rows",
                poses.rows.len()
            )));
        }
        let base = image * OUTPUT_ROWS * width;
        for (k, p) in poses.rows.iter().enumerate() {
            if p.keypoints.len() != keypoints {
                return Err(Fault::Failed(format!(
                    "a detection has {} key points, the model's rows hold {keypoints}",
                    p.keypoints.len()
                )));
            }
            let row = &mut out[base + k * width..base + (k + 1) * width];
            row[..4].copy_from_slice(&p.detection.bbox);
            row[4] = p.detection.score;
            row[5] = p.detection.class as f32;
            for (point, cell) in p
                .keypoints
                .iter()
                .zip(row[6..].as_chunks_mut::<KEYPOINT_VALUES>().0)
            {
                let visible = point
                    .visible
                    .ok_or_else(|| Fault::Failed("a key point has no visibility".into()))?;
                cell.copy_from_slice(&[point.x, point.y, visible]);
            }
        }
    }
    Ok(out)
}

/// The rows of `answers` as the server's `output0`: `[x1, y1, x2, y2, score, class]` per detection,
/// best first, then zeros up to [`OUTPUT_ROWS`] per image.
///
/// # Errors
///
/// [`Fault::Failed`] for an answer that is not a detector's or has more rows than the output holds.
pub fn pack(answers: &[Answer]) -> Result<Vec<f32>, Fault> {
    let mut out = vec![0.0; answers.len() * OUTPUT_ROWS * 6];
    for (image, answer) in answers.iter().enumerate() {
        let detections = answer
            .detections()
            .ok_or_else(|| Fault::Failed("a detector gave another task's answer".into()))?;
        if detections.rows.len() > OUTPUT_ROWS {
            return Err(Fault::Failed(format!(
                "{} detections for an output of {OUTPUT_ROWS} rows",
                detections.rows.len()
            )));
        }
        let base = image * OUTPUT_ROWS * 6;
        for (k, d) in detections.rows.iter().enumerate() {
            let row = &mut out[base + k * 6..base + (k + 1) * 6];
            row[..4].copy_from_slice(&d.bbox);
            row[4] = d.score;
            row[5] = d.class as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "yolo_tests.rs"]
mod tests;
