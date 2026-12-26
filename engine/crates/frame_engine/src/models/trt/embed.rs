//! The one-output networks on the TensorRT executor (plan 09 sections 3.2 and 5): the PE image
//! encoder, the MobileCLIP image tower, the PP-OCR detector and recogniser and the line reader.
//! The engine runs the whole network and writes one buffer of rows (`engine.json` output layout
//! `nrc`, `[batch][rows][C]`); the tail is `L2Norm` for an embedding and nothing for the others
//! (the DB box extraction, the CTC reading and the per-slot arg-max stay host Rust).
//!
//! - [`RowsTails`]: the tail of each served shape, built from the engine's own record (the rows and
//!   channels each profile resolves its output to), and the map the output fills, found by its role.
//! - [`rows_lease`]: the bytes of the session (arena, input, guard flags), from `engine.json` alone,
//!   leased before the engine is deserialized.
//! - [`TrtRows`]: the [`RowsRun`] of a loaded engine over a trunk session. An FP32 engine (TF32
//!   allowed) flags nothing. An FP16 engine's guard flags an image whose outputs hold a NaN or an
//!   infinity; the call holding it fails with `fp16_non_finite`, counted in
//!   `op_frame_engine_model_fp16_non_finite`, in the full read and in the recogniser's best-class
//!   read ([`finite_rows`], [`finite_best`]). A flagged image is never answered from its
//!   infinities.
//! - [`RowsPlacement`]: what a load of such a model runs on, decided before its arena is leased.

use std::fmt;
use std::sync::Arc;

use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::vit::L2Norm;
use gpu_nn::net::{BufferDesc, BufferId, Maps, Program, ProgramInput, Step, View};
use gpu_runtime::{EvictingGovernor, Fault};

use super::detect::{TrunkRun, finite_best, finite_rows, trunk_lease};
use super::engine_dir::CurrentEngine;
use super::engine_json::{EngineRecord, ShapeRange};
use super::range::RangePlan;
use super::trunk::{LeasedTails, RoleMaps, TrunkTails, profile_of};
use crate::models::accuracy::Served;
use crate::models::executor::Resolution;
use crate::models::families::Family;
use crate::models::non_finite::NonFinite;
use crate::models::rows::{BestRows, RowsRun};
use crate::models::rows_precision::{Switch, TextSwitches};
use crate::repository::ServingConfig;

/// The floor of the norm, the one the `rust` executor's programs carry (`vit_rs` graphs).
const NORM_EPS: f32 = 1e-12;

/// What the family's rows are, which says what its tail does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rows {
    /// An embedding, normalised by the tail (`L2Norm`): role `embedding`.
    Embedding,
    /// The detector's probability map, one row per pixel: role `map`.
    Map,
    /// The recogniser's per-step class probabilities: role `probabilities`.
    Probabilities,
    /// The line reader's per-slot class probabilities: role `slots`.
    Slots,
}

impl Rows {
    /// The value of `switches` that says whether `auto` may run this network FP16 on the TensorRT executor:
    /// the detector's rows are the only maps and the recogniser's the only probabilities of the one-network
    /// families. `None` for a network with no switch.
    pub(super) fn auto_switch(self, switches: TextSwitches) -> Option<Switch> {
        match self {
            Self::Map => Some(switches.ocr_det.tensorrt),
            Self::Probabilities => Some(switches.ocr_rec.tensorrt),
            Self::Embedding | Self::Slots => None,
        }
    }

    /// The role the engine's output has in `engine.json`.
    #[must_use]
    pub fn role(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Map => "map",
            Self::Probabilities => "probabilities",
            Self::Slots => "slots",
        }
    }
}

/// What the TensorRT executor serves of a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Serving {
    /// The kind of its rows.
    pub kind: Rows,
    /// The profiles its engine is built with and found by: one fixed range per input shape, or an
    /// OCR network's one range ([`super::ocr::range`]).
    pub profiles: Vec<ShapeRange>,
    /// The input shapes whose sessions are made at load: every shape of a fixed engine, the warm
    /// buckets of an OCR network.
    pub warm: Vec<(usize, usize)>,
}

/// What the TensorRT executor serves of a model of `family` and `architecture`, from the serving
/// config's input (`[3, h, w]`) or, for the OCR networks, their range and the buckets of
/// `ocr_buckets`; `None` for a model it builds no engine of (a text tower).
///
/// # Errors
///
/// The config names no `[3, h, w]` input.
pub fn serving(
    family: Family,
    architecture: &str,
    config: &ServingConfig,
    ocr_buckets: &[ppocr_rs::buckets::Shape],
) -> Result<Option<Serving>, String> {
    let kind = match (family, architecture) {
        (Family::Pe | Family::Reid, _) | (Family::Clip, "mobileclip") => Rows::Embedding,
        (Family::Plate, _) => Rows::Slots,
        (Family::Ocr, "ppocr_det") => Rows::Map,
        (Family::Ocr, _) => Rows::Probabilities,
        _ => return Ok(None),
    };
    if family == Family::Ocr {
        let detector = kind == Rows::Map;
        return Ok(Some(Serving {
            kind,
            profiles: vec![super::ocr::range(detector)],
            warm: super::ocr::shapes(detector, ocr_buckets),
        }));
    }
    let dims = config
        .proto()
        .input
        .first()
        .map_or(&[][..], |i| i.dims.as_slice());
    match dims {
        [3, h, w] => {
            let shape = (
                usize::try_from(*h).map_err(|_| format!("input height {h}"))?,
                usize::try_from(*w).map_err(|_| format!("input width {w}"))?,
            );
            Ok(Some(Serving {
                kind,
                profiles: vec![ShapeRange::fixed(shape)],
                warm: vec![shape],
            }))
        }
        other => Err(format!(
            "config.pbtxt names an input of {other:?}, not [3, h, w]"
        )),
    }
}

/// The tails of a one-output network at each shape it serves.
#[derive(Debug, Clone, PartialEq)]
pub struct RowsTails {
    /// `(height, width)` of each shape.
    pub hw: Vec<(usize, usize)>,
    /// The tail program of each shape, fed the engine's one map; it reads no weight.
    pub tails: Vec<Program>,
    /// The map of the role, per shape.
    pub roles: Vec<RoleMaps>,
    /// `(rows, channels)` of one image's answer at each shape.
    pub sizes: Vec<(usize, usize)>,
}

fn view(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

/// The tail over a map of `rows` x `c`: `L2Norm` into a second buffer, or the map itself.
pub(super) fn tail_of(kind: Rows, (rows, c): (usize, usize)) -> Result<Program, String> {
    let maps = Maps::new(&[BufferId(0)]).map_err(|e| e.to_string())?;
    let program = if kind == Rows::Embedding {
        Program {
            buffers: vec![BufferDesc { rows, c }; 2],
            weights: Vec::new(),
            steps: vec![Step::L2Norm(L2Norm {
                src: view(0, c),
                dst: view(1, c),
                rows,
                eps: NORM_EPS,
            })],
            input: ProgramInput::Maps(maps),
            output: BufferId(1),
        }
    } else {
        Program {
            buffers: vec![BufferDesc { rows, c }],
            weights: Vec::new(),
            steps: Vec::new(),
            input: ProgramInput::Maps(maps),
            output: BufferId(0),
        }
    };
    program.validate().map_err(|e| e.to_string())?;
    Ok(program)
}

impl RowsTails {
    /// The tails of `record`'s engine of `kind` at each of `hw`: its one output must fill the role
    /// of `kind`, and every shape's profile must resolve it to rows of one width. The rows of a
    /// shape are the ones its profile records, so the profile must be that one shape: a range
    /// records its output at its largest shape only.
    ///
    /// # Errors
    ///
    /// The text of the refusal, naming both sides: an engine with more than one output or another
    /// role, a shape with no profile or inside a range profile, a profile that resolves no output.
    pub fn of(record: &EngineRecord, hw: &[(usize, usize)], kind: Rows) -> Result<Self, String> {
        let [output] = &record.outputs[..] else {
            return Err(format!(
                "the engine has {} outputs, a {} network has one",
                record.outputs.len(),
                kind.role()
            ));
        };
        if output.role != kind.role() {
            return Err(format!(
                "output {} fills role {:?}, a {} network's is {:?}",
                output.name,
                output.role,
                kind.role(),
                kind.role()
            ));
        }
        let mut out = Self {
            hw: hw.to_vec(),
            tails: Vec::new(),
            roles: Vec::new(),
            sizes: Vec::new(),
        };
        for &(h, w) in hw {
            let (_, profile) =
                profile_of(record, (h, w)).ok_or_else(|| format!("no profile at {h}x{w}"))?;
            if profile.shapes.only().is_none() {
                return Err(format!(
                    "the profile serving {h}x{w} is the range {}, whose rows are recorded at its largest shape only",
                    profile.shapes
                ));
            }
            let shape = profile
                .outputs
                .iter()
                .find(|(n, _)| *n == output.name)
                .map(|(_, s)| s)
                .ok_or_else(|| format!("profile {h}x{w} resolves no shape for {}", output.name))?;
            let [_, rows, c] = shape[..] else {
                return Err(format!(
                    "output {} resolves to {shape:?} at {h}x{w}, not [batch, rows, C]",
                    output.name
                ));
            };
            let size = (
                usize::try_from(rows).map_err(|_| format!("{rows} rows at {h}x{w}"))?,
                usize::try_from(c).map_err(|_| format!("{c} channels at {h}x{w}"))?,
            );
            if size.0 == 0 || size.1 == 0 {
                return Err(format!("output {} is empty at {h}x{w}", output.name));
            }
            if out.sizes.first().is_some_and(|first| first.1 != size.1) {
                return Err(format!(
                    "output {} has {} channels at {h}x{w} and {} at the first shape",
                    output.name, size.1, out.sizes[0].1
                ));
            }
            out.tails.push(tail_of(kind, size)?);
            out.roles.push(vec![(kind.role(), BufferId(0))]);
            out.sizes.push(size);
        }
        Ok(out)
    }

    /// The channels of one row: the embedding's width, the class count.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.sizes.first().map_or(0, |s| s.1)
    }
}

impl TrunkTails for RowsTails {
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

impl TrunkTails for Arc<RowsTails> {
    fn hw(&self) -> &[(usize, usize)] {
        TrunkTails::hw(&**self)
    }

    fn roles(&self) -> &[RoleMaps] {
        TrunkTails::roles(&**self)
    }

    fn programs(&self) -> &[Program] {
        TrunkTails::programs(&**self)
    }
}

impl LeasedTails for Arc<RowsTails> {
    fn lease(&self, record: &EngineRecord, max_batch: usize, guard: bool) -> Result<u64, String> {
        rows_lease(record, self, max_batch, guard)
    }
}

/// The device bytes of a session of `record`'s engine serving `tails` at batches up to
/// `max_batch`: the arena (the engine's output, the tail's buffers, the engine's scratch), the input
/// and, with the guard (an FP16 engine), the flags.
///
/// # Errors
///
/// The text of a record the tails do not fit, or a layout refused.
pub fn rows_lease(
    record: &EngineRecord,
    tails: &RowsTails,
    max_batch: usize,
    guard: bool,
) -> Result<u64, String> {
    trunk_lease(record, tails, max_batch, guard)
}

/// A one-output network's TensorRT session as the family's rows run reads it.
pub struct TrtRows {
    run: Box<dyn TrunkRun>,
    non_finite: NonFinite,
    hw: Vec<(usize, usize)>,
    channels: usize,
}

impl TrtRows {
    /// `run` serving the shapes of `tails`, counting its images that fail as not finite in
    /// `non_finite`.
    pub fn new(run: Box<dyn TrunkRun>, non_finite: NonFinite, tails: &RowsTails) -> Self {
        Self {
            run,
            non_finite,
            hw: tails.hw.clone(),
            channels: tails.channels(),
        }
    }

    /// The index of the session of the input `trailing` (`[3, h, w]`).
    fn shape_of(&self, trailing: &[i64]) -> Result<usize, Fault> {
        let hw = match trailing {
            [3, h, w] => (
                usize::try_from(*h).unwrap_or(0),
                usize::try_from(*w).unwrap_or(0),
            ),
            other => {
                return Err(Fault::Failed(format!(
                    "an input of shape {other:?}, a trunk session takes [3, h, w]"
                )));
            }
        };
        self.hw.iter().position(|s| *s == hw).ok_or_else(|| {
            Fault::Failed(format!(
                "no session at the input shape {hw:?}; this model was built for {:?}",
                self.hw
            ))
        })
    }
}

impl RowsRun for TrtRows {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let shape = self.shape_of(trailing)?;
        let read = self.run.run(shape, batch, parts)?;
        finite_rows(&self.non_finite, read, (batch, parts))
    }

    /// The best class of every row of the engine's output, taken on the card by the session's
    /// arg-max over the tail's rows of [`RowsTails::channels`] values: the OCR recogniser's read.
    fn best_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<BestRows>, Fault> {
        let shape = self.shape_of(trailing)?;
        let read = self.run.run_best(shape, batch, parts, self.channels)?;
        finite_best(&self.non_finite, read, (batch, parts)).map(Some)
    }
}

/// The shapes a placed engine serves: the tails of a fixed engine's shapes, or the plan of a range
/// engine, whose sessions are made per shape ([`super::range::RangeRows`]).
#[derive(Debug, Clone)]
pub enum RowsShapes {
    /// One profile per shape, every session made at load.
    Fixed(Arc<RowsTails>),
    /// One range profile, the sessions made per shape on first use.
    Range(Arc<RangePlan>),
}

impl RowsShapes {
    /// The channels of one row: the embedding's width, the class count.
    #[must_use]
    pub fn channels(&self) -> usize {
        match self {
            Self::Fixed(tails) => tails.channels(),
            Self::Range(plan) => plan.channels,
        }
    }

    /// The tails of a fixed engine.
    #[must_use]
    pub fn fixed(&self) -> Option<&Arc<RowsTails>> {
        match self {
            Self::Fixed(tails) => Some(tails),
            Self::Range(_) => None,
        }
    }
}

/// A model placed on TensorRT: its current engine, its tails and its lease.
pub struct TrtRowsPlacement {
    /// The engine that runs.
    pub engine: CurrentEngine,
    /// The shapes it serves.
    pub tails: RowsShapes,
    /// The bytes of the session: arena, input and guard flags.
    pub lease: u64,
    /// Whether the session flags an image whose outputs are not finite: an FP16 engine's guard.
    pub guard: bool,
    /// The card's ledger: TensorRT's weights are leased from it.
    pub governor: Arc<EvictingGovernor>,
}

impl fmt::Debug for TrtRowsPlacement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrtRowsPlacement")
            .field("engine", &self.engine.dir)
            .field("lease", &self.lease)
            .field("guard", &self.guard)
            .finish_non_exhaustive()
    }
}

/// What a one-output model's load runs on, decided before its arena is leased.
#[derive(Debug, Clone)]
pub struct RowsPlacement {
    /// The executor and why.
    pub resolution: Resolution,
    /// The engine, when the executor is TensorRT.
    pub trt: Option<Arc<TrtRowsPlacement>>,
    /// What it was placed on, for the accuracy series; `None` for sessions that do not say.
    pub served: Option<Served>,
}

impl RowsPlacement {
    /// The `rust` executor, chosen.
    #[must_use]
    pub fn rust() -> Self {
        Self {
            resolution: Resolution::rust_chosen(),
            trt: None,
            served: None,
        }
    }

    /// The bytes of the session's lease when it is TensorRT's; `None` for the `rust` executor,
    /// whose family plans its own.
    #[must_use]
    pub fn lease(&self) -> Option<u64> {
        self.trt.as_ref().map(|t| t.lease)
    }
}

#[cfg(test)]
mod tests;
