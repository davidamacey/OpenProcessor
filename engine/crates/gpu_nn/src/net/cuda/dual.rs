//! A model on a card at one precision: the captured graphs of every batch size in the precision the
//! session serves and, for an FP16 session, the eager FP32 rerun of the images that overflowed
//! (card P2.3, shared by every family that runs on the tensor cores; plan 06, lane B2).
//!
//! The weights are the family's tensors laid out for the kernels, uploaded through the card's
//! [`WeightStore`] (a tensor two models share is resident once; the store keys a tensor by the digest of
//! the bytes it holds). The activations live in one arena allocation sized for the largest plan of the
//! session's own precision ([`SessionShape`]); each batch size has its own plan and launches
//! ([`Bound`]) and is captured as a CUDA graph when the session loads ([`CapturedSession`]), in that
//! precision only: an FP16 session holds no FP32 graph and runs no FP32 warm-up pass. A pass whose
//! casts flagged a value FP16 cannot hold names the images that overflowed; those images, and only
//! those, are run again in FP32, eagerly, in chunks that fit the arena ([`Outcome::reran`]), so an
//! image's rows never depend on its batch-mates. The kernel areas are checked before anything is
//! allocated, and a binary without them refuses ([`CudaRunError::AreaNotBuilt`]) instead of falling
//! back to the host path.

mod best;
mod compact;
mod plan;
mod queued;
mod rerun;

pub use plan::{SessionShape, session_arena_bytes, shared_arena_bytes};

use std::sync::Arc;

use gpu_runtime::{CudaDevice, ModelId, PlanError, ResidentTensor, WeightError, WeightStore};

pub use self::compact::CompactOutcome;
pub use self::queued::{PendingRun, Started};
use self::rerun::Rerun;
use super::{
    Bound, CapturedSession, CudaRunError, DeviceSource, LoadCounts, ReadMode, Readback, Runner,
    SuppressionSlot, TileChoice, launches_fp16,
};
use crate::kernels::NnRuntime;
use crate::kernels::linear::Math;
use crate::net::fp16::{Fp16Error, Fp16Program, Precision};
use crate::net::half::{HalfError, Stored, for_program};
use crate::net::host::Arena;
use crate::net::{Program, RowForm, Step};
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
    /// The batch is empty, larger than the session was built for, or FP16 was asked of a session not
    /// built for it.
    #[error("{0}")]
    Batch(String),
}

/// What the run of a batch at a requested precision came to.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The output buffer, `[batch][rows][c]`.
    pub rows: Vec<f32>,
    /// The precision the rows were computed in: FP32 when every image was (an FP32 request, or a
    /// batch whose images all overflowed), otherwise the session's.
    pub precision: Precision,
    /// Whether an FP16 pass overflowed for at least one image, which was rerun in FP32.
    pub fell_back: bool,
    /// How many images were rerun in FP32.
    pub reran: usize,
}

/// What an FP16 attempt came to.
pub enum Attempt<R> {
    /// It produced a result.
    Done(R),
    /// An activation overflowed FP16: nothing is returned from it.
    Overflow,
}

/// The control flow of a run at a requested precision, shared by the host and the device sessions: an
/// FP32 request runs FP32; an FP16 request tries FP16 and, when an activation overflowed, reruns the
/// same batch in FP32 and says so (`true`), so no answer is ever computed from infinities.
///
/// # Errors
///
/// Whatever `fp16` or `fp32` returns; an error is never a fallback.
pub fn at_precision<R, E>(
    requested: Precision,
    fp16: impl FnOnce() -> Result<Attempt<R>, E>,
    fp32: impl FnOnce() -> Result<R, E>,
) -> Result<(R, Precision, bool), E> {
    if requested == Precision::Fp16 {
        if let Attempt::Done(result) = fp16()? {
            return Ok((result, Precision::Fp16, false));
        }
        return Ok((fp32()?, Precision::Fp32, true));
    }
    Ok((fp32()?, Precision::Fp32, false))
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
    /// PE image encoder. An FP16 session keeps `Math::Fp32`, because its FP32 rerun is the exact
    /// forward.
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
    /// carries overflow words read through the pinned block, and the images it reruns are the exact
    /// FP32 forward.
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
                "an FP16 session reruns in exact FP32; {:?} products are an FP32 session's",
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
}

/// A model resident on a card at one precision, with the FP32 rerun of an FP16 session.
pub struct PrecisionSessions {
    // The rerun goes before the session: its launches use the session's runner.
    rerun: Option<Rerun>,
    captured: CapturedSession,
    shape: SessionShape,
    arena_bytes: usize,
    suppression: SuppressionSlot,
}

impl Drop for PrecisionSessions {
    fn drop(&mut self) {
        // Nothing queued on the stream may still use what the fields free next (the rerun's
        // buffers go first), including after a run that failed half way. A failure here leaves
        // nothing to do.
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
    /// and replays use, so another model's stream is never involved.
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
    /// of [`Self::shared_arena`], at least as large as this program's own plan. The FP32 rerun then
    /// takes as many images at once as that arena holds ([`SessionShape::in_arena`]).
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
        let (arenas32, arenas16) = plan::plans(program, fp.as_ref(), max_batch)?;
        let (totals32, totals16) = (
            plan::totals(&arenas32),
            arenas16.as_deref().map(plan::totals),
        );
        let own = SessionShape::own_arena_bytes(&totals32, totals16.as_deref());
        let bytes = shared.map_or(own, |a| a.bytes() as u64);
        if bytes < own {
            return Err(PrecisionError::Batch(format!(
                "a shared arena of {bytes} bytes for a plan of {own}"
            )));
        }
        let shape = SessionShape::in_arena(&totals32, totals16.as_deref(), bytes);
        let runner = runner_for(runtime, &[program], fp.as_ref(), options.math)?;
        let suppression = SuppressionSlot::of(program);
        suppression.prime(&runner)?;
        let arena = match shared {
            Some(arena) => arena.clone(),
            None => runner.alloc_arena(shape.arena_bytes)?,
        };
        let wide = upload_f32(store, owner, &labels, &weights)?;
        let bounds32 = |count: usize| -> Result<Vec<Bound>, PrecisionError> {
            arenas32[..count]
                .iter()
                .enumerate()
                .map(|(i, plan)| Ok(Bound::new(&runner, program, plan, i + 1, &arena)?))
                .collect()
        };
        let (bounds, reruns) = match (&fp, &arenas16) {
            (Some(fp), Some(arenas)) => {
                let bounds = arenas[..shape.captured]
                    .iter()
                    .enumerate()
                    .map(|(i, plan)| bound16(&runner, (fp, plan, i + 1), &arena, tiles))
                    .collect::<Result<Vec<_>, _>>()?;
                (bounds, bounds32(shape.rerun_max)?)
            }
            _ => (bounds32(shape.captured)?, Vec::new()),
        };
        // The rerun splices rows by image: refuse plans that disagree on what one image is.
        plan::check_image_sizes(
            bounds
                .iter()
                .chain(&reruns)
                .map(|b| (b.plan().batch, b.plan().input_bytes, b.plan().output.len)),
        )?;
        // A pageable session reads nothing through its block: the smallest one the pool gives.
        let pinned = match options.read {
            ReadMode::Pinned => bounds
                .iter()
                .chain(&reruns)
                .map(Bound::read_bytes)
                .max()
                .unwrap_or(0),
            ReadMode::Pageable => 0,
        };
        let readback = Readback::new(runner.stream(), pinned, Arc::clone(store.sink()))?;
        let arena_bytes = arena.bytes();
        let (captured, rerun) = if let Some(fp) = &fp {
            let resident = upload_fp16((store, owner), (fp, &labels), (weights, &wide))?;
            let rerun = Rerun::new(&runner, reruns, wide)?;
            let captured = capture(
                runner,
                bounds,
                program,
                (max_batch, resident),
                (readback, options.read),
            )?;
            (captured, Some(rerun))
        } else {
            (
                capture(
                    runner,
                    bounds,
                    program,
                    (max_batch, wide),
                    (readback, options.read),
                )?,
                None,
            )
        };
        Ok(Self {
            rerun,
            captured,
            shape,
            arena_bytes,
            suppression,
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

    /// Whether the session holds the FP16 graphs.
    #[must_use]
    pub fn has_fp16(&self) -> bool {
        self.shape.precision == Precision::Fp16
    }

    /// What loading did: the shape of the session and how many eager passes and captures it took.
    /// Traffic never changes it: nothing is captured after load.
    #[must_use]
    pub fn load_report(&self) -> LoadReport {
        LoadReport {
            shape: self.shape,
            counts: self.captured.load_counts(),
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

    /// The stream the session's graphs and reruns are queued on.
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
        if precision == Precision::Fp16 && !self.has_fp16() {
            return Err(PrecisionError::Batch(
                "the session was not built for FP16".into(),
            ));
        }
        Ok(())
    }

    /// Runs `batch` images of planar `uint8` input at `precision`; an image whose FP16 pass
    /// overflowed is rerun alone in FP32 and counted in [`Outcome::reran`]. An FP32 request on an
    /// FP16 session runs every image eagerly in FP32.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Batch`] for an empty or too large batch or FP16 asked of a session not
    /// built for it; [`PrecisionError::Cuda`] for an input of the wrong size or a failed copy, replay
    /// or read.
    pub fn run_at(
        &mut self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, PrecisionError> {
        self.check(precision, batch)?;
        let rows = self.write_suppression(batch)?;
        if self.runs_fp32_eagerly(precision) {
            let expected = self.captured.input_bytes(batch)?;
            if input.len() != expected {
                return Err(PrecisionError::Batch(format!(
                    "{} input bytes for a batch of {batch}, {expected} expected",
                    input.len()
                )));
            }
            self.captured.stage(input)?;
            return self.all_in_fp32(batch, rows.as_deref());
        }
        let read = self.captured.run(batch, input)?;
        self.settle(batch, read, rows.as_deref())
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
        let rows = self.write_suppression(batch)?;
        if self.runs_fp32_eagerly(precision) {
            self.captured.stage_from_device(batch, parts)?;
            return self.all_in_fp32(batch, rows.as_deref());
        }
        let read = self.captured.run_from_device(batch, parts)?;
        self.settle(batch, read, rows.as_deref())
    }

    /// An FP32 request on a session whose graphs are FP16.
    fn runs_fp32_eagerly(&self, precision: Precision) -> bool {
        precision == Precision::Fp32 && self.has_fp16()
    }

    /// Reruns the flagged images of a replay in FP32 and splices their rows in.
    fn settle(
        &mut self,
        batch: usize,
        read: super::Read,
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Outcome, PrecisionError> {
        let super::Read { mut rows, flagged } = read;
        if flagged.is_empty() {
            return Ok(Outcome {
                rows,
                precision: self.shape.precision,
                fell_back: false,
                reran: 0,
            });
        }
        let rerun = self.rerun.as_mut().ok_or_else(overflow_on_fp32)?;
        rerun.fill(
            self.captured.rerun_parts()?,
            (&flagged, suppression),
            &mut rows,
        )?;
        Ok(self.reran(batch, rows, flagged.len()))
    }

    /// The outcome of a batch of which `reran` images were rerun in FP32 and spliced into `rows`.
    fn reran(&self, batch: usize, rows: Vec<f32>, reran: usize) -> Outcome {
        Outcome {
            rows,
            precision: if reran == batch {
                Precision::Fp32
            } else {
                self.shape.precision
            },
            fell_back: true,
            reran,
        }
    }

    /// Every image of the staged batch, in FP32.
    fn all_in_fp32(
        &mut self,
        batch: usize,
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Outcome, PrecisionError> {
        let rerun = self
            .rerun
            .as_mut()
            .ok_or_else(|| PrecisionError::Batch("the session has no FP32 path".into()))?;
        let per_image = self.captured.output_len(batch)? / batch;
        let mut rows = vec![0.0; per_image * batch];
        let images: Vec<usize> = (0..batch).collect();
        rerun.fill(
            self.captured.rerun_parts()?,
            (&images, suppression),
            &mut rows,
        )?;
        Ok(Outcome {
            rows,
            precision: Precision::Fp32,
            fell_back: false,
            reran: 0,
        })
    }
}

/// An FP16 overflow reported by a session that has no FP32 rerun.
fn overflow_on_fp32() -> PrecisionError {
    PrecisionError::Batch("an FP32 session reported an FP16 overflow".into())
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

/// The FP32 weights, resident through the store (a tensor two models share is resident once).
fn upload_f32(
    store: &WeightStore<CudaDevice>,
    owner: &ModelId,
    labels: &[&str],
    host: &[Vec<f32>],
) -> Result<Resident, PrecisionError> {
    labels
        .iter()
        .zip(host)
        .map(|(label, values)| Ok(store.load_f32(owner, label, values)?))
        .collect()
}

/// The weights of the FP16 program: the FP16 ones converted and uploaded as FP16, the others the FP32
/// tensors already resident. A weight FP16 cannot hold is refused by name.
fn upload_fp16(
    (store, owner): (&WeightStore<CudaDevice>, &ModelId),
    (fp, labels): (&Fp16Program, &[&str]),
    (host, wide): (Vec<Vec<f32>>, &Resident),
) -> Result<Resident, PrecisionError> {
    let stored = for_program(fp, labels, host)?;
    labels
        .iter()
        .zip(stored)
        .zip(wide)
        .map(|((label, stored), kept)| match stored {
            Stored::F16(bits) => Ok(store.load_f16(owner, label, &bits)?),
            Stored::F32(_) => Ok(Arc::clone(kept)),
        })
        .collect()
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
/// transformer steps, the `clip` area for a gate product (the FP32 rerun's), the `obb` area for the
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
    use std::cell::Cell;

    #[derive(Debug, PartialEq)]
    struct Boom;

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
    fn an_fp16_pass_that_overflowed_is_rerun_in_fp32_and_says_so() {
        let reruns = Cell::new(0);
        let got = at_precision(
            Precision::Fp16,
            || Ok::<_, Boom>(Attempt::<u32>::Overflow),
            || {
                reruns.set(reruns.get() + 1);
                Ok(7)
            },
        );
        assert_eq!(got, Ok((7, Precision::Fp32, true)));
        assert_eq!(reruns.get(), 1);
    }

    #[test]
    fn an_fp16_pass_that_finished_is_not_rerun() {
        let got = at_precision(
            Precision::Fp16,
            || Ok::<_, Boom>(Attempt::Done(3)),
            || Err(Boom),
        );
        assert_eq!(got, Ok((3, Precision::Fp16, false)));
    }

    #[test]
    fn an_fp32_request_never_tries_fp16_and_an_error_is_not_a_fallback() {
        let got = at_precision(Precision::Fp32, || Err::<Attempt<u32>, _>(Boom), || Ok(5));
        assert_eq!(got, Ok((5, Precision::Fp32, false)));
        let failed = at_precision(Precision::Fp16, || Err::<Attempt<u32>, _>(Boom), || Ok(5));
        assert_eq!(failed, Err(Boom));
    }
}
