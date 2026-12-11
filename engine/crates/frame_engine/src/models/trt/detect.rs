//! The box detectors on the TensorRT executor (plan 09 sections 3.2 to 3.4): the engine runs the
//! trunk up to the head's box and class maps, the tail lowered from the same program
//! (`yolors::arch::lower_tail`) runs the decode, top-k and suppression on our kernels, so the rows
//! are the `rust` executor's given the same maps.
//!
//! - [`DetectorTails`]: the tail of each served shape, and the map each role of `engine.json`
//!   (`box`, `cls`) fills, found in the tail's own steps; the level strides of each output are the
//!   tail's or the engine is refused.
//! - [`detector_lease`]: the bytes of the session (arena, input, guard flags) from `engine.json`
//!   alone, leased before the engine is deserialized.
//! - [`TrtDetect`]: the [`DetectRun`] of a loaded engine. An FP16 engine's guard flags an image
//!   whose trunk outputs hold a NaN or an infinity; that image alone is rerun on the model's FP32
//!   engine, opened on the first flag, and counted in `op_frame_engine_model_fp16_fallbacks` and
//!   `op_frame_engine_model_fp16_reruns`. A flagged image is never answered from its infinities.

use gpu_nn::net::cuda::{BestRead, CompactRead, DeviceSource, TrunkLayout, TrunkRead};
use gpu_nn::net::{BufferId, Program, ProgramInput, Step};
use gpu_runtime::Fault;
use prometheus_client::metrics::counter::Counter;
use yolors::arch::{Spec, Task, lower, lower_tail};
use yolors::{Answer, AnswerShape};

use super::engine_json::EngineRecord;
use super::trunk::{CHANNELS, PlannedTrunk, RoleMaps, TrunkTails};
use crate::models::rows::BestRows;
use crate::models::yolo::DetectRun;
use gpu_nn::shape::SuppressParams;

/// The tails of a detector at each shape it serves, and the maps its engine's roles fill.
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

/// The maps a detection head's first steps read: the raw box channels and the class probabilities.
fn roles_of(tail: &Program) -> Result<(RoleMaps, Vec<i64>), String> {
    let mut boxes = None;
    let mut classes = None;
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
            _ => {}
        }
    }
    let ProgramInput::Maps(maps) = tail.input else {
        return Err("the tail is not fed maps".to_owned());
    };
    let fed: Vec<BufferId> = maps.ids().collect();
    let (Some(b), Some(c)) = (boxes, classes) else {
        return Err("the tail has no box and class decode".to_owned());
    };
    if !fed.contains(&b) || !fed.contains(&c) || fed.len() != 2 {
        return Err(format!(
            "the tail reads maps {fed:?}; a detector's engine fills the box map {b:?} and the class map {c:?}"
        ));
    }
    Ok((vec![("box", b), ("cls", c)], strides))
}

/// `tail` without its weight list: a detection tail reads none (the anchor head of the original
/// `YOLOv5` reads its anchors and has no TensorRT engine; it is refused here).
fn weightless(mut tail: Program) -> Result<Program, String> {
    let reads_weights = tail
        .steps
        .iter()
        .any(|s| matches!(s, Step::AnchorDecode(_) | Step::Linear(_)));
    if reads_weights {
        return Err("the tail reads weights (an anchor or classifier head)".to_owned());
    }
    tail.weights.clear();
    tail.validate().map_err(|e| e.to_string())?;
    Ok(tail)
}

impl DetectorTails {
    /// The tails of the detector `spec` at each of `hw`.
    ///
    /// # Errors
    ///
    /// The text of the refusal: not a box detector, a shape that does not lower, a tail that is not
    /// a detection head's, or two shapes whose levels differ.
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
            if answer.task != Task::Detect {
                return Err(format!("{:?} is not a box detector", answer.task));
            }
            let full = lower(spec, shape).map_err(|e| e.to_string())?.program;
            let tail = lower_tail(&full).map_err(|e| e.to_string())?.program;
            let (roles, strides) = roles_of(&tail)?;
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

    /// Refuses a record whose outputs are not this detector's levels.
    ///
    /// # Errors
    ///
    /// The text of the refusal, naming both.
    pub fn check_levels(&self, record: &EngineRecord) -> Result<(), String> {
        match record.outputs.iter().find(|o| o.levels != self.strides) {
            Some(o) => Err(format!(
                "output {} holds the levels of strides {:?}, the model's are {:?}",
                o.name, o.levels, self.strides
            )),
            None => Ok(()),
        }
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

/// Opens the FP32 engine's session the first time an image is flagged.
pub type OpenRerun = Box<dyn FnMut() -> Result<Box<dyn TrunkRun>, Fault> + Send>;

/// The FP32 session of an FP16 detector, opened on the first flag.
pub struct Rerun {
    open: OpenRerun,
    session: Option<Box<dyn TrunkRun>>,
}

impl Rerun {
    /// A rerun path opened by `open` when first needed.
    pub fn new(open: OpenRerun) -> Self {
        Self {
            open,
            session: None,
        }
    }

    fn session(&mut self) -> Result<&mut Box<dyn TrunkRun>, Fault> {
        if self.session.is_none() {
            self.session = Some((self.open)()?);
        }
        self.session
            .as_mut()
            .ok_or_else(|| Fault::Failed("the FP32 session did not open".to_owned()))
    }
}

/// The counts of a detector's FP32 reruns: batches with a flag, images rerun.
pub struct RerunCounts {
    /// `op_frame_engine_model_fp16_fallbacks`.
    pub batches: Counter,
    /// `op_frame_engine_model_fp16_reruns`.
    pub images: Counter,
}

/// The range of image `image` of `parts` (consecutive images of `per_image` bytes), read again by
/// the rerun: its writer's event was waited for by the first run, and the slot stays held while the
/// call is alive, its read reported to the same place.
fn image_source(parts: &[DeviceSource], image: usize, per_image: usize) -> Option<DeviceSource> {
    let mut first = 0;
    for part in parts {
        let images = part.bytes / per_image.max(1);
        if image < first + images {
            let mut source =
                DeviceSource::new(part.addr + ((image - first) * per_image) as u64, per_image);
            source.consumed.clone_from(&part.consumed);
            return Some(source);
        }
        first += images;
    }
    None
}

/// A family's FP32 rerun path: the FP32 engine's session, opened on the first flag, and the counts.
pub struct Reruns {
    rerun: Option<Rerun>,
    counts: RerunCounts,
}

impl Reruns {
    /// An FP16 engine has the FP32 `rerun`, an FP32 one none.
    pub fn new(rerun: Option<Rerun>, counts: RerunCounts) -> Self {
        Self { rerun, counts }
    }

    /// Runs `read` on the FP32 session for each of the `flagged` images of a batch, alone at its own
    /// range of `parts` (`per_image` input bytes each), counted once for the batch. A flagged image
    /// is never answered from its infinities: an engine with no FP32 path and an image outside the
    /// batch fail.
    ///
    /// # Errors
    ///
    /// The FP32 engine's failure, or the text above as [`Fault::Failed`].
    fn rerun_each<T>(
        &mut self,
        (per_image, flagged): (usize, &[usize]),
        parts: &[DeviceSource],
        mut read: impl FnMut(&mut dyn TrunkRun, DeviceSource, usize) -> Result<T, Fault>,
    ) -> Result<Vec<T>, Fault> {
        let rerun = self.rerun.as_mut().ok_or_else(|| {
            Fault::Failed("an engine with no FP16 guard reported a non-finite image".to_owned())
        })?;
        let mut out = Vec::with_capacity(flagged.len());
        for &image in flagged {
            let source = image_source(parts, image, per_image).ok_or_else(|| {
                Fault::Failed(format!("image {image} is outside the batch of its parts"))
            })?;
            out.push(read(&mut **rerun.session()?, source, image)?);
        }
        self.counts.batches.inc();
        self.counts.images.inc_by(flagged.len() as u64);
        Ok(out)
    }

    /// The rows of the `flagged` images of a batch, each rerun alone at `shape` on the FP32 engine
    /// from its own range of `parts` (`per_image` input bytes each) and `each` values long, counted
    /// once for the batch. `suppression` is the batch's row per image (a detector's), and each rerun
    /// takes its own image's row. An answer that is flagged or of another size fails.
    ///
    /// # Errors
    ///
    /// The FP32 engine's failure, or the text above as [`Fault::Failed`].
    pub fn rows(
        &mut self,
        (shape, per_image): (usize, usize),
        parts: &[DeviceSource],
        (flagged, suppression): (&[usize], Option<&[SuppressParams]>),
        each: usize,
    ) -> Result<Vec<Vec<f32>>, Fault> {
        self.rerun_each((per_image, flagged), parts, |session, source, image| {
            if let Some(rows) = suppression {
                let row = rows.get(image).copied().ok_or_else(|| {
                    Fault::Failed(format!("no suppression row for image {image}"))
                })?;
                session.set_suppression(vec![row])?;
            }
            let again = session.run(shape, 1, &[source])?;
            if again.rows.len() != each || !again.flagged.is_empty() {
                return Err(Fault::Failed(format!(
                    "the FP32 rerun of image {image} answered {} values (flagged {:?}), {each} expected",
                    again.rows.len(),
                    again.flagged
                )));
            }
            Ok(again.rows)
        })
    }

    /// `read`'s rows with each flagged image's rows replaced by its FP32 rerun
    /// ([`Self::rows`]); `batch` images, `per_image` input bytes each, at `shape`.
    ///
    /// # Errors
    ///
    /// As [`Self::rows`].
    pub fn settle_rows(
        &mut self,
        (shape, batch, per_image): (usize, usize, usize),
        parts: &[DeviceSource],
        (read, suppression): (TrunkRead, Option<&[SuppressParams]>),
    ) -> Result<Vec<f32>, Fault> {
        let TrunkRead { mut rows, flagged } = read;
        if flagged.is_empty() {
            return Ok(rows);
        }
        let each = rows.len() / batch.max(1);
        let again = self.rows((shape, per_image), parts, (&flagged, suppression), each)?;
        for (&image, again) in flagged.iter().zip(&again) {
            rows[image * each..(image + 1) * each].copy_from_slice(again);
        }
        Ok(rows)
    }
}

impl Reruns {
    /// `read`'s best class of every row with each flagged image's rows replaced by the best class of
    /// its FP32 rerun (the recogniser's read, [`TrunkRun::run_best`] at `columns` values per row);
    /// `batch` images, `per_image` input bytes each, at `shape`.
    ///
    /// # Errors
    ///
    /// The FP32 engine's failure, or an answer that is flagged or of another size, or a read whose
    /// rows are not whole images.
    pub fn settle_best(
        &mut self,
        (shape, batch, per_image): (usize, usize, usize),
        columns: usize,
        parts: &[DeviceSource],
        read: BestRead,
    ) -> Result<BestRows, Fault> {
        let BestRead {
            mut index,
            mut value,
            flagged,
        } = read;
        if flagged.is_empty() {
            return Ok((index, value));
        }
        if batch == 0 || index.len() % batch != 0 || index.len() != value.len() {
            return Err(Fault::Failed(format!(
                "a best-class read of {} indices and {} values for {batch} images",
                index.len(),
                value.len()
            )));
        }
        let each = index.len() / batch;
        let again = self.rerun_each((per_image, &flagged), parts, |session, source, image| {
            let again = session.run_best(shape, 1, &[source], columns)?;
            if again.index.len() != each
                || again.value.len() != each
                || !again.flagged.is_empty()
            {
                return Err(Fault::Failed(format!(
                    "the FP32 rerun of image {image} answered {} rows (flagged {:?}), {each} expected",
                    again.index.len(),
                    again.flagged
                )));
            }
            Ok(again)
        })?;
        for (&image, again) in flagged.iter().zip(&again) {
            index[image * each..(image + 1) * each].copy_from_slice(&again.index);
            value[image * each..(image + 1) * each].copy_from_slice(&again.value);
        }
        Ok((index, value))
    }
}

/// A detector's TensorRT session (module docs).
pub struct TrtDetect {
    primary: Box<dyn TrunkRun>,
    reruns: Reruns,
    tails: DetectorTails,
}

impl TrtDetect {
    /// `primary` serving `tails`; an FP16 engine's `reruns` have the FP32 engine.
    pub fn new(primary: Box<dyn TrunkRun>, reruns: Reruns, tails: DetectorTails) -> Self {
        Self {
            primary,
            reruns,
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
        let (h, w) = self.tails.hw[shape];
        let rows = self.reruns.settle_rows(
            (shape, batch, CHANNELS * h * w),
            parts,
            (read, suppression),
        )?;
        Ok(Answer::split(&self.tails.answers[shape], &rows, batch))
    }
}

#[cfg(test)]
mod tests;
