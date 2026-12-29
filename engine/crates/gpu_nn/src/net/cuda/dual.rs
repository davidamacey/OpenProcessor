//! A model on a card at one precision: the captured graphs of every batch size in the precision the
//! session serves (card P2.3, shared by every family that runs on the tensor cores; plan 06, lane B2;
//! owner decision of 12 Dec: one precision per loaded model).
//!
//! The weights are the family's tensors laid out for the kernels, uploaded through the card's
//! [`WeightStore`] (a tensor two models share is resident once; the store keys a tensor by the digest of
//! the bytes it holds). The activations live in one arena allocation sized for the largest plan of the
//! session's own precision ([`SessionShape`]); each batch size has its own plan and launches
//! ([`Bound`]) and is captured as a CUDA graph when the session loads ([`CapturedSession`]), in that
//! precision only: an FP16 session holds the FP16 weights (and the FP32 ones of its head island)
//! and nothing else, no FP32 copy, graph or warm-up pass.
//!
//! FP16 is overflow-safe by construction, the mixed-precision pattern of NVIDIA's guides (Mixed
//! Precision Training guide, "Considering mixed precision": FP32 accumulation and FP32 for
//! reductions, softmax and normalisation statistics; TensorRT 10.x Developer Guide, "Reduced
//! Precision", per-layer precision constraints): every product accumulates in FP32, every softmax,
//! layer norm, attention score and reduction computes in FP32 inside its kernel, and the heads are
//! an FP32 island behind casts. A pass whose casts still flagged a value that is not finite or does
//! not fit FP16 names the images; the run fails with [`PrecisionError::NonFinite`] naming them
//! (`fp16_non_finite`), so the caller fails those images alone and counts them. No image is ever
//! answered from infinities, and no second model or precision is kept for it. The kernel areas are
//! checked before anything is allocated, and a binary without them refuses
//! ([`CudaRunError::AreaNotBuilt`]) instead of falling back to the host path.

mod best;
mod compact;
mod plan;
mod queued;
mod weights;

pub use plan::{SessionShape, session_arena_bytes, shared_arena_bytes};
pub use weights::resident_weights;

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;

use gpu_runtime::{CudaDevice, ModelId, PlanError, ResidentTensor, WeightError, WeightStore};

pub use self::compact::CompactOutcome;
pub use self::queued::{PendingRun, Started};
use super::{
    Bound, CapturedSession, CudaRunError, DeviceSource, LoadCounts, ReadMode, Readback, Runner,
    SuppressionSlot, TileChoice, launches_fp16,
};
use crate::kernels::NnRuntime;
use crate::kernels::convmma::Tile;
use crate::kernels::linear::Math;
use crate::net::fp16::{Fp16Error, Fp16Program, Precision};
use crate::net::half::HalfError;
use crate::net::host::Arena;
use crate::net::tune::{BatchBucket, ConvKey};
use crate::net::{Conv, Program, RowForm, Step};
use crate::shape::SuppressParams;

/// Why a session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PrecisionError {
    /// The weight store refused a tensor (budget, hash, card).
    #[error(transparent)]
    Store(#[from] WeightError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] PlanError),
    /// The program has no FP16 form.
    #[error(transparent)]
    Fp16(#[from] Fp16Error),
    /// A weight cannot be held in FP16 (named).
    #[error(transparent)]
    Half(#[from] HalfError),
    /// The device runner refused or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The batch is empty, larger than the session was built for, or asks for a precision the
    /// session does not serve.
    #[error("{0}")]
    Batch(String),
    /// An FP16 pass flagged a value that is not finite or that FP16 cannot hold in these images (by
    /// position in the batch): their rows are not an answer. The other images of the batch are
    /// unaffected (each image has its own overflow word), so the caller fails these alone.
    #[error(
        "{FP16_NON_FINITE}: images {images:?} of the batch reached a value that is not finite in FP16"
    )]
    NonFinite {
        /// The images, by position in the batch, ascending.
        images: Vec<usize>,
    },
}

impl PrecisionError {
    /// The images an FP16 pass flagged ([`Self::NonFinite`]), by position in the batch.
    #[must_use]
    pub fn non_finite(&self) -> Option<&[usize]> {
        match self {
            Self::NonFinite { images } => Some(images),
            _ => None,
        }
    }
}

/// The reason a photo fails with when its FP16 pass reached a value that is not finite: the name
/// the frame engine's answer, its log and its metric carry.
pub const FP16_NON_FINITE: &str = "fp16_non_finite";

/// The rows of a pass, or [`PrecisionError::NonFinite`] when it flagged any image.
fn finite<T>(value: T, flagged: Vec<usize>) -> Result<T, PrecisionError> {
    if flagged.is_empty() {
        Ok(value)
    } else {
        Err(PrecisionError::NonFinite { images: flagged })
    }
}

/// What the run of a batch came to.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The output buffer, `[batch][rows][c]`.
    pub rows: Vec<f32>,
    /// The precision the rows were computed in: the session's.
    pub precision: Precision,
}

/// What a session is built from: the program, the family's weights laid out for it and the sizes.
#[derive(Debug)]
pub struct Model<'a> {
    /// The FP32 program (its FP16 form is made here).
    pub program: &'a Program,
    /// The store label of each weight, in the program's order (the tensor's name).
    pub labels: Vec<&'a str>,
    /// The values of each weight, in the program's order.
    pub weights: Vec<Vec<f32>>,
}

/// How a session is built beyond its program and sizes. The default is every session's until a
/// family asks for more: exact FP32 products and pinned reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionOptions {
    /// The math of the linear layers of an FP32 session: `Math::Tf32` is the product forward of the
    /// PE image encoder. An FP16 session keeps `Math::Fp32` for the FP32 products of its head
    /// island.
    pub math: Math,
    /// How a pass's answer is copied back.
    pub read: ReadMode,
    /// An FP16 session runs each linear layer followed by a GELU as one product with the GELU in
    /// its epilogue ([`Fp16Program::with_gelu_epilogue`]): the tanh approximation, for a model
    /// whose bars hold with it.
    pub gelu_epilogue: bool,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            math: Math::Fp32,
            read: ReadMode::Pinned,
            gelu_epilogue: false,
        }
    }
}

impl SessionOptions {
    /// Refuses the options an FP16 session cannot take, before anything is allocated: its answer
    /// carries overflow words read through the pinned block, and its head island keeps exact FP32
    /// products.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Batch`] naming the option.
    pub fn check(&self, fp16: bool) -> Result<(), PrecisionError> {
        if fp16 && self.read == ReadMode::Pageable {
            return Err(PrecisionError::Batch(
                "an FP16 session reads its overflow words through the pinned block, not by a pageable copy"
                    .into(),
            ));
        }
        if fp16 && self.math != Math::Fp32 {
            return Err(PrecisionError::Batch(format!(
                "an FP16 session's head island keeps exact FP32 products; {:?} products are an FP32 session's",
                self.math
            )));
        }
        if !fp16 && self.gelu_epilogue {
            return Err(PrecisionError::Batch(
                "the GELU epilogue is an FP16 session's; the FP32 forward keeps the exact erf"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// What loading a session did, for tests and the load's metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadReport {
    /// What the session loaded.
    pub shape: SessionShape,
    /// Eager passes and captured graphs of the load.
    pub counts: LoadCounts,
    /// The rows of a measured tile table the load's FP16 lowering took a tile from, each counted
    /// once (a row is one layer shape and batch bucket); 0 with no table and at FP32.
    pub tile_rows: usize,
}

/// The tile choice of one load, noting each measured table row the lowering takes a tile from.
struct TakenTiles<'a> {
    tiles: &'a dyn TileChoice,
    rows: RefCell<BTreeSet<(ConvKey, BatchBucket)>>,
}

impl<'a> TakenTiles<'a> {
    fn of(tiles: &'a dyn TileChoice) -> Self {
        Self {
            tiles,
            rows: RefCell::default(),
        }
    }

    fn count(&self) -> usize {
        self.rows.borrow().len()
    }
}

impl TileChoice for TakenTiles<'_> {
    fn conv(&self, conv: &Conv, batch: usize) -> Tile {
        if let Some(row) = self.row(conv, batch) {
            self.rows.borrow_mut().insert(row);
        }
        self.tiles.conv(conv, batch)
    }

    fn joined_gate(&self) -> bool {
        self.tiles.joined_gate()
    }

    fn row(&self, conv: &Conv, batch: usize) -> Option<(ConvKey, BatchBucket)> {
        self.tiles.row(conv, batch)
    }
}

/// A model resident on a card at one precision.
pub struct PrecisionSessions {
    captured: CapturedSession,
    shape: SessionShape,
    arena_bytes: usize,
    suppression: SuppressionSlot,
    tile_rows: usize,
}

impl Drop for PrecisionSessions {
    fn drop(&mut self) {
        // Nothing queued on the stream may still use what the fields free next, including after a
        // run that failed half way. A failure here leaves nothing to do.
        let _ = self.captured.stream().synchronize();
    }
}

impl std::fmt::Debug for PrecisionSessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrecisionSessions")
            .field("max_batch", &self.captured.max_batch())
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

type Resident = Vec<Arc<ResidentTensor<CudaDevice>>>;

impl PrecisionSessions {
    /// Loads `model` on `runtime`'s card for batches of up to `max_batch` images. With `fp16` the
    /// dense convolutions run on the tensor cores with the tiles of `tiles` and their weights are
    /// uploaded as FP16; the graphs are captured at that precision only.
    ///
    /// `runtime` is the session's own: its stream is the only one the session's buffers, captures
    /// and replays use, so another model's stream is never involved. An FP16 session uploads the
    /// FP16 weights and the FP32 ones of its head island only ([`resident_weights`]).
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Cuda`] naming an area that is not built (or the card below compute
    /// capability 8.0 when `fp16`), before anything is allocated; [`PrecisionError::Fp16`] for a
    /// program with no FP16 form; [`PrecisionError::Half`] naming a weight FP16 cannot hold;
    /// [`PrecisionError::Store`] for a refused tensor; [`PrecisionError::Batch`] for
    /// `max_batch == 0`; [`PrecisionError::Cuda`] for a failed eager pass or capture of any size.
    pub fn load(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: Model<'_>,
        sizes: (usize, bool, &dyn TileChoice),
    ) -> Result<Self, PrecisionError> {
        Self::load_in(runtime, weights, model, sizes, None)
    }

    /// The one arena of a model served at several input shapes, allocated once for the largest plan
    /// of any of `programs` ([`shared_arena_bytes`]) on `runtime`'s stream. Each shape's session is
    /// then loaded into it with [`Self::load_in`], on the same runtime: the sessions run one after
    /// another on that stream, so they never use the arena at the same time.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Plan`] or [`PrecisionError::Fp16`] as [`session_arena_bytes`];
    /// [`PrecisionError::Batch`] for no program; [`PrecisionError::Cuda`] when the allocation fails.
    pub fn shared_arena(
        runtime: &Arc<NnRuntime>,
        programs: &[&Program],
        (max_batch, fp16): (usize, bool),
    ) -> Result<super::DeviceArena, PrecisionError> {
        let bytes = shared_arena_bytes(programs, fp16, max_batch)?;
        Ok(Runner::load(runtime)?.alloc_arena(bytes)?)
    }

    /// [`Self::load`] into `arena`, when given, instead of an arena of the session's own: the arena
    /// of [`Self::shared_arena`], at least as large as this program's own plan.
    ///
    /// # Errors
    ///
    /// As [`Self::load`]; [`PrecisionError::Batch`] for an arena smaller than the program's plan.
    pub fn load_in(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: Model<'_>,
        sizes: (usize, bool, &dyn TileChoice),
        shared: Option<&super::DeviceArena>,
    ) -> Result<Self, PrecisionError> {
        Self::load_in_with(
            runtime,
            weights,
            model,
            sizes,
            shared,
            SessionOptions::default(),
        )
    }

    /// [`Self::load_in`] with `options`: an FP32 session whose linear layers run at TF32, or whose
    /// answers are read by a pageable copy.
    ///
    /// # Errors
    ///
    /// As [`Self::load_in`]; [`PrecisionError::Batch`] for options an FP16 session cannot take
    /// ([`SessionOptions::check`]).
    pub fn load_in_with(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        model: Model<'_>,
        (max_batch, fp16, tiles): (usize, bool, &dyn TileChoice),
        shared: Option<&super::DeviceArena>,
        options: SessionOptions,
    ) -> Result<Self, PrecisionError> {
        options.check(fp16)?;
        if max_batch == 0 {
            return Err(PrecisionError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let Model {
            program,
            labels,
            weights,
        } = model;
        let fp = fp16
            .then(|| Fp16Program::new(program).map(|f| f.with_gelu_epilogue(options.gelu_epilogue)))
            .transpose()?;
        let arenas = plan::arenas(program, fp.as_ref(), max_batch)?;
        let own = plan::largest(&arenas);
        let bytes = shared.map_or(own, |a| a.bytes() as u64);
        if bytes < own {
            return Err(PrecisionError::Batch(format!(
                "a shared arena of {bytes} bytes for a plan of {own}"
            )));
        }
        let shape = SessionShape {
            precision: fp.as_ref().map_or(Precision::Fp32, |_| Precision::Fp16),
            arena_bytes: bytes,
            captured: arenas.len(),
        };
        let runner = runner_for(runtime, &[program], fp.as_ref(), options.math)?;
        let suppression = SuppressionSlot::of(program);
        suppression.prime(&runner)?;
        let arena = match shared {
            Some(arena) => arena.clone(),
            None => runner.alloc_arena(shape.arena_bytes)?,
        };
        // before the weights are leased: what is free already shows the arena
        store.workspace_allocated(owner);
        let tiles = TakenTiles::of(tiles);
        let bounds = arenas
            .iter()
            .enumerate()
            .map(|(i, plan)| match &fp {
                Some(fp) => bound16(&runner, (fp, plan, i + 1), &arena, &tiles),
                None => Ok(Bound::new(&runner, program, plan, i + 1, &arena)?),
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Callers split the rows by image: refuse plans that disagree on what one image is.
        plan::check_image_sizes(
            bounds
                .iter()
                .map(|b| (b.plan().batch, b.plan().input_bytes, b.plan().output.len)),
        )?;
        // A pageable session reads nothing through its block, so it holds none.
        let pinned = match options.read {
            ReadMode::Pinned => bounds.iter().map(Bound::read_bytes).max().unwrap_or(0),
            ReadMode::Pageable => 0,
        };
        let readback = Readback::new(runner.stream(), pinned, Arc::clone(store.sink()))?;
        let arena_bytes = arena.bytes();
        let resident = resident_weights(store, owner, fp.as_ref(), &labels, weights)?;
        let captured = capture(
            runner,
            bounds,
            program,
            (max_batch, resident),
            (readback, options.read),
        )?;
        Ok(Self {
            captured,
            shape,
            arena_bytes,
            suppression,
            tile_rows: tiles.count(),
        })
    }

    /// The suppression settings of the next run, one row per image of its batch; the run after it is
    /// back on the model's own ([`Self::suppression_defaults`]). The kernel reads them from a buffer
    /// the run writes first, so the captured graphs are not touched.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Cuda`] for a model with no axis-aligned suppression (a face or
    /// classification network, an end-to-end head), no rows, or a row with a value out of bounds.
    pub fn set_suppression(&mut self, rows: Vec<SuppressParams>) -> Result<(), PrecisionError> {
        Ok(self.suppression.set(rows)?)
    }

    /// The model's own suppression settings: `None` for a model with no axis-aligned suppression.
    #[must_use]
    pub fn suppression_defaults(&self) -> Option<SuppressParams> {
        self.suppression.defaults()
    }

    /// Writes the settings of a run of `batch` images (given, else the defaults) and returns them,
    /// `None` for a model with no suppression.
    fn write_suppression(
        &mut self,
        batch: usize,
    ) -> Result<Option<Vec<SuppressParams>>, PrecisionError> {
        let rows = self.suppression.take(batch)?;
        if let Some(rows) = &rows {
            self.captured.runner().set_suppression(rows)?;
        }
        Ok(rows)
    }

    /// The largest batch the session was built for.
    #[must_use]
    pub fn max_batch(&self) -> usize {
        self.captured.max_batch()
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    /// What loading did: the shape of the session and how many eager passes and captures it took.
    /// Traffic never changes it: nothing is captured after load.
    #[must_use]
    pub fn load_report(&self) -> LoadReport {
        LoadReport {
            shape: self.shape,
            counts: self.captured.load_counts(),
            tile_rows: self.tile_rows,
        }
    }

    /// The device milliseconds of one replay of the graph of `batch` on the staged input
    /// ([`CapturedSession::time_replay`]); the input is staged by [`Self::stage`].
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Cuda`] for a batch the session was not built for or a failed replay.
    pub fn time_replay(&mut self, batch: usize) -> Result<f32, PrecisionError> {
        Ok(self.captured.time_replay(batch)?)
    }

    /// Uploads `input` as the session's input without running it, for [`Self::time_replay`].
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Cuda`] when it does not fit or the copy fails.
    pub fn stage(&mut self, input: &[u8]) -> Result<(), PrecisionError> {
        Ok(self.captured.stage(input)?)
    }

    /// The stream the session's graphs are queued on.
    #[must_use]
    pub fn stream(&self) -> &Arc<cudakit::cudarc::driver::CudaStream> {
        self.captured.stream()
    }

    fn check(&self, precision: Precision, batch: usize) -> Result<(), PrecisionError> {
        if batch == 0 || batch > self.max_batch() {
            return Err(PrecisionError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.max_batch()
            )));
        }
        if precision != self.shape.precision {
            return Err(PrecisionError::Batch(format!(
                "{} asked of a session that serves {} only",
                precision.name(),
                self.shape.precision.name()
            )));
        }
        Ok(())
    }

    /// Runs `batch` images of planar `uint8` input at `precision`, which must be the session's.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Batch`] for an empty or too large batch or a precision the session does
    /// not serve; [`PrecisionError::NonFinite`] naming the images whose FP16 pass reached a value
    /// that is not finite; [`PrecisionError::Cuda`] for an input of the wrong size or a failed copy,
    /// replay or read.
    pub fn run_at(
        &mut self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, PrecisionError> {
        self.check(precision, batch)?;
        self.write_suppression(batch)?;
        let read = self.captured.run(batch, input)?;
        self.settle(read)
    }

    /// [`Self::run_at`] with the `batch` images read from `parts` (planar `uint8`) on the card
    /// instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`]; parts of another total size are [`PrecisionError::Cuda`]. After an error
    /// the call does not return before the session's stream is idle: a read of `parts` queued before
    /// the failure may still be in flight, and the producer reuses the slot once the call has ended.
    pub fn run_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, PrecisionError> {
        let outcome = self.run_from_device_unguarded(precision, batch, parts);
        if outcome.is_err() {
            // A failed wait leaves nothing more to do than return the first error.
            let _ = self.captured.stream().synchronize();
        }
        outcome
    }

    fn run_from_device_unguarded(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, PrecisionError> {
        self.check(precision, batch)?;
        self.write_suppression(batch)?;
        let read = self.captured.run_from_device(batch, parts)?;
        self.settle(read)
    }

    /// The rows of a replay, or the images it flagged.
    fn settle(&self, read: super::Read) -> Result<Outcome, PrecisionError> {
        let super::Read { rows, flagged } = read;
        finite(
            Outcome {
                rows,
                precision: self.shape.precision,
            },
            flagged,
        )
    }
}

fn bound16(
    runner: &Runner,
    (fp, plan, batch): (&Fp16Program, &Arena, usize),
    arena: &super::DeviceArena,
    tiles: &dyn TileChoice,
) -> Result<Bound, PrecisionError> {
    let launch = launches_fp16(fp, plan, batch, tiles).map_err(CudaRunError::from)?;
    Ok(Bound::from_plan(runner, launch, arena)?)
}

/// Runs every size of `bounds` once, captures its graph and keeps the weights alive with it.
fn capture(
    runner: Runner,
    bounds: Vec<Bound>,
    program: &Program,
    (max_batch, resident): (usize, Resident),
    read: (Readback, ReadMode),
) -> Result<CapturedSession, PrecisionError> {
    let input = runner.alloc_input(max_batch * program.input.bytes(1))?;
    let buffers: Vec<_> = resident.iter().map(|t| t.buffer()).collect();
    Ok(CapturedSession::capture(
        runner,
        bounds,
        input,
        (&buffers, Box::new(resident.clone())),
        read,
    )?)
}

/// A runner with the launchers the steps of `programs` need (a trunk session loads one runner for the
/// tails of every shape it serves): cuBLASLt for a linear layer, multiplied at `math`, the `gelu`, `attn` and `elementwise` areas for the
/// transformer steps, the `clip` area for a gate product of an FP32 session, the `obb` area for the
/// oriented-box steps, the `convmma` area for an FP16 session (`fp`: the program's FP16 form) and the
/// `ocr16` area when that form has a pooling window, a global pool or a gate product, the `vit16` area
/// when it has attention of a head of 64 or 32 channels; the others stay
/// unloaded, so a detector needs neither built.
pub(super) fn runner_for(
    runtime: &Arc<NnRuntime>,
    programs: &[&Program],
    fp: Option<&Fp16Program>,
    math: Math,
) -> Result<Runner, CudaRunError> {
    let mut steps = programs.iter().flat_map(|p| p.steps.iter());
    let linear = steps
        .clone()
        .any(|s| matches!(s, Step::Linear(_) | Step::MapLinear(_)));
    let oriented = steps.clone().any(|s| {
        matches!(s, Step::ObbDecode(_) | Step::ObbNms(_))
            || matches!(s, Step::Decode(d) if d.form == RowForm::Oriented)
    });
    let transformer = steps.clone().any(|s| {
        matches!(
            s,
            Step::Gelu(_)
                | Step::Rope(_)
                | Step::Sdpa(_)
                | Step::AddRows(_)
                | Step::SetRows(_)
                | Step::Transpose(_)
        )
    });
    let gated = steps.clone().any(|s| matches!(s, Step::ChannelScale(_)));
    let anchored = steps.any(|s| matches!(s, Step::AnchorDecode(_)));
    let mut runner = Runner::load(runtime)?;
    if let Some(fp) = fp {
        runner = runner.with_convmma()?;
        if fp.needs_ocr16() {
            runner = runner.with_ocr16()?;
        }
        if fp.needs_vit16() {
            runner = runner.with_vit16()?;
        }
    }
    if gated {
        runner = runner.with_clip()?;
    }
    if transformer {
        runner = runner.with_transformer_at(math)?;
    }
    if anchored {
        runner = runner.with_anchor()?;
    }
    if linear {
        runner = runner.with_linear_at(math)?;
    }
    if oriented {
        runner = runner.with_obb()?;
    }
    Ok(runner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::session::arena_fp16;
    use crate::net::tune::{Tiles, TuneTable};
    use crate::net::{
        BufferDesc, BufferId, ConvKind, FirstConv, ProgramInput, View, WeightDesc, WeightId,
    };
    use crate::shape::Activation;

    #[test]
    fn an_fp32_session_takes_tf32_products_and_pageable_reads_and_an_fp16_one_takes_neither() {
        let tf32 = SessionOptions {
            math: Math::Tf32,
            ..SessionOptions::default()
        };
        let pageable = SessionOptions {
            read: ReadMode::Pageable,
            ..SessionOptions::default()
        };
        for options in [SessionOptions::default(), tf32, pageable] {
            assert!(options.check(false).is_ok(), "{options:?} at FP32");
        }
        assert!(SessionOptions::default().check(true).is_ok());
        for options in [tf32, pageable] {
            let refused = options.check(true).expect_err("an FP16 session refuses");
            assert!(matches!(refused, PrecisionError::Batch(_)), "{refused}");
        }
    }

    #[test]
    fn the_gelu_epilogue_is_an_fp16_sessions_and_an_fp32_one_refuses_it() {
        let options = SessionOptions {
            gelu_epilogue: true,
            ..SessionOptions::default()
        };
        assert!(options.check(true).is_ok());
        let refused = options.check(false).expect_err("FP32 keeps the exact erf");
        assert!(matches!(refused, PrecisionError::Batch(_)), "{refused}");
    }

    #[test]
    fn a_flagged_pass_is_not_an_answer_and_names_its_images() {
        assert_eq!(finite(7, Vec::new()).ok(), Some(7));
        let refused = finite(7, vec![1, 3]).expect_err("flagged images fail");
        assert!(
            matches!(&refused, PrecisionError::NonFinite { images } if images == &[1, 3]),
            "{refused}"
        );
        assert!(
            refused.to_string().starts_with(FP16_NON_FINITE),
            "{refused}"
        );
    }

    #[test]
    fn a_load_counts_each_table_row_its_lowering_takes_once() {
        let whole = |buf: u32, c: usize| View {
            buf: BufferId(buf),
            c_off: 0,
            c,
            row_off: 0,
        };
        let dense = |src: View, dst: View, w: u32| {
            Step::Conv(Conv {
                kind: ConvKind::Dense,
                src,
                dst,
                residual: None,
                weight: WeightId(w),
                bias: WeightId(w + 1),
                wc: src.c,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                in_hw: (8, 8),
            })
        };
        // 3 -> 8, then dense 8 -> 16 and 16 -> 8 over an 8 x 8 map
        let program = Program {
            buffers: [8, 16, 8].map(|c| BufferDesc { rows: 64, c }).to_vec(),
            weights: [64, 8, 128, 16, 128, 8]
                .map(|len| WeightDesc { len })
                .to_vec(),
            steps: vec![
                Step::First(FirstConv {
                    dst: whole(0, 8),
                    weight: WeightId(0),
                    bias: WeightId(1),
                    wc: 8,
                    k: 1,
                    stride: 1,
                    pad: 0,
                    act: Activation::Silu,
                    centred: false,
                    in_hw: (8, 8),
                }),
                dense(whole(0, 8), whole(1, 16), 2),
                dense(whole(1, 16), whole(2, 8), 4),
            ],
            input: ProgramInput::Planes { hw: (8, 8) },
            output: BufferId(2),
        };
        // two rows of the program's layers and one of a layer it does not have
        let mut table = TuneTable::new();
        for (c_in, c_out) in [(8, 16), (16, 8), (64, 64)] {
            let key = ConvKey {
                c_in,
                c_out,
                k: 1,
                stride: 1,
                pad: 0,
                out_hw: (8, 8),
                residual: false,
            };
            table.record(key, BatchBucket::One, Tile::T64x64W8);
        }
        let tiles = Tiles(&table);
        let taken = TakenTiles::of(&tiles);
        let fp = Fp16Program::new(&program).expect("an FP16 form");
        let lower = |batch: usize| {
            let plan = arena_fp16(&fp, batch).expect("an arena");
            launches_fp16(&fp, &plan, batch, &taken).expect("lowers");
        };
        lower(1);
        assert_eq!(taken.count(), 2);
        // the same size again takes no new row, and no row is of the bucket of 2 to 8 images
        lower(1);
        lower(2);
        assert_eq!(taken.count(), 2);
    }
}
