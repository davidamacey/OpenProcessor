//! The box detectors, pose, oriented-box and classification models on the TensorRT executor (plan
//! 09 sections 3.2 to 3.4): the engine runs the trunk up to the head's maps (box, class and, for a
//! pose head, key points or, for an oriented-box head, angles; a classifier's logits), the tail
//! lowered from the same program (`yolors::arch::lower_tail`) runs the decode, top-k and
//! suppression on our kernels, so the rows are the `rust` executor's given the same maps.
//!
//! - [`DetectorTails`]: the tail of each served shape, and the map each role of `engine.json`
//!   (`box`, `cls`, `kpt`, `angle`, `logits`) fills, found in the tail's own steps; the level strides
//!   of each output are the tail's (a classifier's `logits` has the one level of its one row) or the
//!   engine is refused.
//! - [`detector_lease`]: the bytes of the session (arena, input, guard flags) from `engine.json`
//!   alone, leased before the engine is deserialized.
//! - [`TrtDetect`]: the [`DetectRun`] of a loaded engine. An FP16 engine's guard flags an image
//!   whose trunk outputs hold a NaN or an infinity; the call holding it fails with
//!   `fp16_non_finite` and is counted in `op_frame_engine_model_fp16_non_finite` ([`finite_rows`]).
//!   A flagged image is never answered from its infinities, and no FP32 engine is kept for it (one
//!   precision per loaded model).

use gpu_nn::net::cuda::{
    BestRead, CompactRead, DeviceSource, RowsReadSpec, TrunkLayout, TrunkRead,
};
use gpu_nn::net::{BufferId, Program, ProgramInput, Step};
use gpu_runtime::Fault;
use yolors::arch::{Spec, Task, lower, lower_tail};
use yolors::{Answer, AnswerShape};

use super::engine_json::EngineRecord;
use super::trunk::{PlannedTrunk, RoleMaps, TrunkTails};
use crate::models::non_finite::{NonFinite, images_per_call};
use crate::models::rows::BestRows;
use crate::models::yolo::{DetectRun, has_tensorrt_form};
use gpu_nn::shape::SuppressParams;

/// The tails of a detector, pose, oriented-box or classification model at each shape it serves, and the maps its engine's roles
/// fill.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectorTails {
    /// `(height, width)` of each shape.
    pub hw: Vec<(usize, usize)>,
    /// The tail program of each shape, fed the trunk's maps; it reads no weight.
    pub tails: Vec<Program>,
    /// The map of each role, per shape.
    pub roles: Vec<RoleMaps>,
    /// The strides of the levels, in the order their rows follow each other.
    pub strides: Vec<i64>,
    /// What each image's rows are, per shape.
    pub answers: Vec<AnswerShape>,
}

/// The role of each map `tail` is fed, named by the step that reads it, in the order `box`, `cls`,
/// `kpt`, `angle`, `logits`, and the strides of the levels (none for a classifier). Every fed map
/// has a role, and the roles are exactly the ones a head of `task` has: a pose head adds `kpt` to a
/// detector's two, an oriented-box head adds `angle`, a classifier's is `logits` alone.
fn roles_of(tail: &Program, task: Task) -> Result<(RoleMaps, Vec<i64>), String> {
    let mut boxes = None;
    let mut classes = None;
    let mut keypoints = None;
    let mut angles = None;
    let mut logits = None;
    let mut strides = Vec::new();
    for step in &tail.steps {
        match step {
            Step::Dfl(d) => {
                boxes.get_or_insert(d.src.buf);
            }
            Step::BoxDecode(b) => {
                boxes.get_or_insert(b.dist);
                strides = b.levels.strides[..b.levels.count]
                    .iter()
                    .map(|s| *s as i64)
                    .collect();
            }
            Step::Decode(d) => {
                boxes.get_or_insert(d.boxes);
                classes.get_or_insert(d.cls);
                if strides.is_empty() {
                    strides = d.levels.strides.iter().map(|s| *s as i64).collect();
                }
            }
            Step::Nms(n) => {
                classes.get_or_insert(n.cls);
            }
            Step::Keypoints(k) => {
                keypoints.get_or_insert(k.raw);
            }
            Step::ObbDecode(o) => {
                boxes.get_or_insert(o.dist);
                angles.get_or_insert(o.angle);
                if strides.is_empty() {
                    strides = o.levels.strides.iter().map(|s| *s as i64).collect();
                }
            }
            Step::ObbNms(o) => {
                classes.get_or_insert(o.cls);
            }
            Step::Softmax(s) => {
                logits.get_or_insert(s.src.buf);
            }
            _ => {}
        }
    }
    let ProgramInput::Maps(maps) = tail.input else {
        return Err("the tail is not fed maps".to_owned());
    };
    let fed: Vec<BufferId> = maps.ids().collect();
    // a role belongs to a fed map only: a buffer a tail step writes itself has none
    let roles: RoleMaps = [
        ("box", boxes),
        ("cls", classes),
        ("kpt", keypoints),
        ("angle", angles),
        ("logits", logits),
    ]
    .into_iter()
    .filter_map(|(role, map)| map.filter(|m| fed.contains(m)).map(|m| (role, m)))
    .collect();
    if let Some(unnamed) = fed.iter().find(|m| !roles.iter().any(|(_, of)| of == *m)) {
        return Err(format!(
            "the tail is fed {unnamed:?}, a map no rule names the role of"
        ));
    }
    let wanted: &[&str] = match task {
        Task::Pose => &["box", "cls", "kpt"],
        Task::Obb => &["box", "cls", "angle"],
        Task::Classify => &["logits"],
        _ => &["box", "cls"],
    };
    if !roles
        .iter()
        .map(|(role, _)| *role)
        .eq(wanted.iter().copied())
    {
        return Err(format!(
            "the tail's maps are {roles:?}, a {task:?} engine fills the roles {wanted:?}"
        ));
    }
    Ok((roles, strides))
}

/// `tail` without its weight list: a tail reads none (the anchor head of the original `YOLOv5`
/// reads its anchors and has no TensorRT engine; it is refused here).
fn weightless(mut tail: Program) -> Result<Program, String> {
    if tail
        .steps
        .iter()
        .any(|s| matches!(s, Step::AnchorDecode(_)))
    {
        return Err("the tail reads weights (an anchor head)".to_owned());
    }
    tail.weights.clear();
    tail.validate().map_err(|e| e.to_string())?;
    Ok(tail)
}

impl DetectorTails {
    /// The tails of the detector, pose, oriented-box or classification model `spec` at each of `hw`.
    ///
    /// # Errors
    ///
    /// The text of the refusal: a task with no TensorRT form, a shape that does not lower, a tail
    /// whose maps are not the roles of its task, or two shapes whose levels differ.
    pub fn of(spec: &Spec, hw: &[(usize, usize)]) -> Result<Self, String> {
        let mut out = Self {
            hw: hw.to_vec(),
            tails: Vec::new(),
            roles: Vec::new(),
            strides: Vec::new(),
            answers: Vec::new(),
        };
        for &shape in hw {
            let answer = AnswerShape::of(spec, shape);
            if !has_tensorrt_form(answer.task) {
                return Err(format!("{:?} has no TensorRT form", answer.task));
            }
            let full = lower(spec, shape).map_err(|e| e.to_string())?.program;
            let tail = lower_tail(&full).map_err(|e| e.to_string())?.program;
            let (roles, strides) = roles_of(&tail, answer.task)?;
            if !out.strides.is_empty() && out.strides != strides {
                return Err(format!(
                    "the levels are {strides:?} at {shape:?} and {:?} before",
                    out.strides
                ));
            }
            out.strides = strides;
            out.tails.push(weightless(tail)?);
            out.roles.push(roles);
            out.answers.push(answer);
        }
        Ok(out)
    }

    /// Refuses a record whose outputs are not this model's levels: the strides of the tail's maps,
    /// and for a classifier's `logits`, one row of one cell, the one level `1`.
    ///
    /// # Errors
    ///
    /// The text of the refusal, naming both.
    pub fn check_levels(&self, record: &EngineRecord) -> Result<(), String> {
        for output in &record.outputs {
            let want: &[i64] = if output.role == "logits" {
                &[1]
            } else {
                &self.strides
            };
            if output.levels != want {
                return Err(format!(
                    "output {} holds the levels of strides {:?}, the model's are {want:?}",
                    output.name, output.levels
                ));
            }
        }
        Ok(())
    }
}

impl TrunkTails for DetectorTails {
    fn hw(&self) -> &[(usize, usize)] {
        &self.hw
    }

    fn roles(&self) -> &[RoleMaps] {
        &self.roles
    }

    fn programs(&self) -> &[Program] {
        &self.tails
    }
}

/// The device bytes of a session of `record`'s engine serving `tails` at batches up to `max_batch`:
/// the arena (trunk outputs, tail activations, the engine's scratch), the input and, with the
/// guard, the flags.
///
/// # Errors
///
/// The text of a record the tails do not fit, or a layout refused.
pub fn detector_lease(
    record: &EngineRecord,
    tails: &DetectorTails,
    max_batch: usize,
    guard: bool,
) -> Result<u64, String> {
    tails.check_levels(record)?;
    trunk_lease(record, tails, max_batch, guard)
}

/// The device bytes of a session of `record`'s engine serving `tails` (any family's) at batches up to
/// `max_batch`: the arena, the input and, with the guard, the flags.
///
/// # Errors
///
/// The text of a record the tails do not fit, or a layout refused.
pub fn trunk_lease(
    record: &EngineRecord,
    tails: &impl TrunkTails,
    max_batch: usize,
    guard: bool,
) -> Result<u64, String> {
    let planned = PlannedTrunk::of(record, tails.hw(), tails.roles()).map_err(|e| e.to_string())?;
    let layout =
        TrunkLayout::plan(&tails.specs(), &planned, max_batch).map_err(|e| e.to_string())?;
    Ok(layout.device_bytes(guard))
}

/// A trunk session as the detector runs it: `batch` images of shape `shape` (an index of the
/// session's shapes) from device ranges.
pub trait TrunkRun: Send {
    /// The tail's rows and the flagged images.
    ///
    /// # Errors
    ///
    /// The session's failure.
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault>;

    /// Makes the compact read of `spec` available to [`Self::run_compact`], once, when the session is
    /// built. A session that cannot gather rows on the card refuses.
    ///
    /// # Errors
    ///
    /// The session's refusal: a spec its output does not fit, a pinned block too small, or a failed
    /// allocation.
    fn with_rows_read(&mut self, _spec: RowsReadSpec) -> Result<(), Fault> {
        Err(Fault::Failed("this session has no compact read".to_owned()))
    }

    /// The rows the session's compact read gathers, and the flagged images. A session built without
    /// the read refuses.
    ///
    /// # Errors
    ///
    /// The session's failure, or that it has no compact read.
    fn run_compact(
        &mut self,
        _shape: usize,
        _batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<CompactRead, Fault> {
        Err(Fault::Failed("this session has no compact read".to_owned()))
    }

    /// The suppression settings of the next run, one row per image of its batch; the run after it is
    /// back on the model's own. A session whose tail has no axis-aligned suppression refuses.
    ///
    /// # Errors
    ///
    /// The session's refusal: no suppression to set, no rows, a row out of bounds.
    fn set_suppression(&mut self, _rows: Vec<SuppressParams>) -> Result<(), Fault> {
        Err(Fault::Failed(
            "this session has no suppression to set".to_owned(),
        ))
    }

    /// The model's own suppression settings: `None` for a tail with no axis-aligned suppression (a
    /// top-k head keeps its best rows).
    fn suppression_defaults(&self) -> Option<SuppressParams> {
        None
    }

    /// For every row of `columns` values of the tail's output, its maximum and the lowest index of
    /// it, taken on the card so the rows never cross to the host. A session that cannot refuses.
    ///
    /// # Errors
    ///
    /// The session's failure, or that it has no best-class read.
    fn run_best(
        &mut self,
        _shape: usize,
        _batch: usize,
        _parts: &[DeviceSource],
        _columns: usize,
    ) -> Result<BestRead, Fault> {
        Err(Fault::Failed(
            "this session has no best-class read".to_owned(),
        ))
    }
}

impl TrunkRun for gpu_nn::net::cuda::TrunkSession {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        self.run_from_device(gpu_nn::net::cuda::ContextKey { shape, batch }, parts)
            .map_err(|e| crate::models::wired::fault(&e))
    }

    fn with_rows_read(&mut self, spec: RowsReadSpec) -> Result<(), Fault> {
        Self::with_rows_read(self, spec).map_err(|e| crate::models::wired::fault(&e))
    }

    fn run_compact(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<CompactRead, Fault> {
        self.run_compact_from_device(gpu_nn::net::cuda::ContextKey { shape, batch }, parts)
            .map_err(|e| crate::models::wired::fault(&e))
    }

    fn set_suppression(&mut self, rows: Vec<SuppressParams>) -> Result<(), Fault> {
        Self::set_suppression(self, rows).map_err(|e| crate::models::wired::fault(&e))
    }

    fn suppression_defaults(&self) -> Option<SuppressParams> {
        Self::suppression_defaults(self)
    }

    fn run_best(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
        columns: usize,
    ) -> Result<BestRead, Fault> {
        self.run_best_from_device(
            gpu_nn::net::cuda::ContextKey { shape, batch },
            parts,
            columns,
        )
        .map_err(|e| crate::models::wired::fault(&e))
    }
}

/// The rows of a batch whose guard flagged no image; a flagged image fails the call that holds it
/// with `fp16_non_finite`, counted ([`NonFinite::refuse`]), and is never answered from its
/// infinities. An engine without the guard (FP32) flags nothing.
///
/// # Errors
///
/// [`Fault::Refused`] naming the call of the first flagged image of `batch` images read from
/// `parts`, or [`Fault::Failed`] when the parts are not whole images.
pub fn finite_rows(
    counted: &NonFinite,
    read: TrunkRead,
    (batch, parts): (usize, &[DeviceSource]),
) -> Result<Vec<f32>, Fault> {
    let TrunkRead { rows, flagged } = read;
    if flagged.is_empty() {
        return Ok(rows);
    }
    Err(counted.refuse(&flagged, &images_per_call(parts, batch).unwrap_or_default()))
}

/// [`finite_rows`] for a best-class read (the recogniser's, [`TrunkRun::run_best`]).
///
/// # Errors
///
/// As [`finite_rows`].
pub fn finite_best(
    counted: &NonFinite,
    read: BestRead,
    (batch, parts): (usize, &[DeviceSource]),
) -> Result<BestRows, Fault> {
    let BestRead {
        index,
        value,
        flagged,
    } = read;
    if flagged.is_empty() {
        return Ok((index, value));
    }
    Err(counted.refuse(&flagged, &images_per_call(parts, batch).unwrap_or_default()))
}

/// A detector's TensorRT session (module docs).
pub struct TrtDetect {
    primary: Box<dyn TrunkRun>,
    non_finite: NonFinite,
    tails: DetectorTails,
}

impl TrtDetect {
    /// `primary` serving `tails`, counting its images that fail as not finite in `non_finite`.
    pub fn new(primary: Box<dyn TrunkRun>, non_finite: NonFinite, tails: DetectorTails) -> Self {
        Self {
            primary,
            non_finite,
            tails,
        }
    }

    /// The index of the served shape `hw`.
    fn shape_of(&self, hw: (usize, usize)) -> Result<usize, Fault> {
        self.tails.hw.iter().position(|s| *s == hw).ok_or_else(|| {
            Fault::Failed(format!(
                "no session at the input shape {hw:?}; this model was built for {:?}",
                self.tails.hw
            ))
        })
    }
}

impl DetectRun for TrtDetect {
    /// The tail's own settings (the session's), `None` for a top-k head, which keeps its best rows
    /// and has no suppression to set.
    fn suppression_defaults(
        &mut self,
        hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        self.shape_of(hw)?;
        Ok(self.primary.suppression_defaults())
    }

    fn detect(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        let shape = self.shape_of(hw)?;
        if let Some(rows) = suppression {
            self.primary.set_suppression(rows.to_vec())?;
        }
        let read = self.primary.run(shape, batch, parts)?;
        let rows = finite_rows(&self.non_finite, read, (batch, parts))?;
        Ok(Answer::split(&self.tails.answers[shape], &rows, batch))
    }
}

#[cfg(test)]
mod tests;
