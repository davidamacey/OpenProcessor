//! [`DeviceSession`]: a model on a card, run by `gpu_nn`'s device runner.
//!
//! The weights are the manifest-verified, re-laid tensors of [`crate::weights::load`], uploaded
//! through the card's [`WeightStore`] (so a tensor two models share is resident once; the store
//! keys a tensor by the digest of the bytes it holds, here the kernel layout) and read by the
//! kernels from there. The activations live in one arena allocation made when the session loads,
//! sized for the largest planned batch; each batch size has its own plan and its own launches
//! ([`Bound`]). Every batch size is run once and captured as a CUDA graph when the session loads
//! ([`CapturedSession`]); `run(b)` uploads the input and replays the graph of `b`. A session built
//! for FP16 holds a second set of graphs, lowered from the FP16 form of the program
//! ([`gpu_nn::net::fp16`]) with the dense weights uploaded as FP16, beside the FP32 set; both share one
//! arena and the FP32 weights. A pass whose casts flag a value FP16 cannot hold ends in
//! [`CudaRunError::Fp16Overflow`] and the batch is rerun in the FP32 graphs ([`Outcome::fell_back`]),
//! as [`HostSession::run_at`](super::HostSession::run_at) does. The kernel areas
//! are checked before anything is allocated, and a binary without them refuses
//! ([`CudaRunError::AreaNotBuilt`]) instead of falling back to the host path.
//!
//! The model registry's scratch slots and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

mod from_device;

use std::path::Path;
use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::cuda::{Bound, CapturedSession, CudaRunError, Runner, launches_fp16};
use gpu_nn::net::fp16::{Fp16Error, Fp16Program};
use gpu_nn::net::{Program, RowForm, Step};
use gpu_runtime::{CudaDevice, ModelId, ResidentTensor, WeightError, WeightStore};

use super::{Attempt, Outcome, at_precision};
use crate::arch::{Spec, WeightPlan, lower};
use crate::manifest::Manifest;
use crate::plan::tune::{Tiles, TuneTable};
use crate::weights::fp16::{HalfError, Stored, for_program};
use crate::weights::{self, LoadError};
use crate::{Answer, AnswerShape, SpecError, plan};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// The architecture could not be lowered.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The weights were refused (missing, wrong shape or digest).
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The weight store refused a tensor (budget, hash, card).
    #[error(transparent)]
    Store(#[from] WeightError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] gpu_runtime::PlanError),
    /// The FP32 memory plan overflowed.
    #[error(transparent)]
    Arena(#[from] plan::ArenaError),
    /// The program has no FP16 form.
    #[error(transparent)]
    Fp16(#[from] Fp16Error),
    /// A weight cannot be held in FP16 (named), or its format disagrees with the program's.
    #[error(transparent)]
    Half(#[from] HalfError),
    /// The device runner refused or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The batch is empty, larger than the session was built for, or the input is the wrong size.
    #[error("{0}")]
    Batch(String),
}

/// A model resident on a card.
pub struct DeviceSession {
    fp32: CapturedSession,
    /// The FP16 graphs, when the session was built for FP16.
    fp16: Option<CapturedSession>,
    program: Program,
    arena_bytes: usize,
    input_hw: (usize, usize),
    shape: AnswerShape,
    precision: plan::Precision,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("max_batch", &self.fp32.max_batch())
            .field("arena_bytes", &self.arena_bytes)
            .field("precision", &self.precision)
            .finish_non_exhaustive()
    }
}

/// The model to load: its folder, manifest and architecture.
#[derive(Debug, Clone, Copy)]
pub struct ModelFiles<'a> {
    /// The folder holding `model.safetensors`.
    pub folder: &'a Path,
    /// Its manifest.
    pub manifest: &'a Manifest,
    /// Its architecture.
    pub spec: &'a Spec,
}

type Resident = Vec<Arc<ResidentTensor<CudaDevice>>>;

impl DeviceSession {
    /// Loads `model` on `runtime`'s card for batches of up to `max_batch` images at `input_hw`, in
    /// FP32.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, before anything is allocated;
    /// [`DeviceError::Spec`], [`DeviceError::Load`] and [`DeviceError::Store`] for an architecture
    /// or weights that are refused; [`DeviceError::Batch`] for `max_batch == 0`; [`DeviceError::Cuda`]
    /// for a failed eager pass or capture of any batch size.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        size: ((usize, usize), usize),
    ) -> Result<Self, DeviceError> {
        Self::with_precision(
            runtime,
            weights,
            model,
            size,
            (plan::Precision::Fp32, &TuneTable::new()),
        )
    }

    /// [`Self::new`] at `precision`. FP16 also builds the FP16 graphs: the dense convolutions run on
    /// the tensor cores with the tiles of `tiles` (the heuristic where it holds no measured one) and
    /// the dense weights are uploaded as FP16; the FP32 graphs stay as the rerun of a batch that
    /// overflows ([`Self::run_at`]).
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also [`DeviceError::Fp16`] for a program with no FP16 form,
    /// [`DeviceError::Half`] naming a weight FP16 cannot hold, and [`DeviceError::Cuda`] when the
    /// `convmma` area is not built or the card is below compute capability 8.0 (there is no fallback
    /// to another path).
    pub fn with_precision(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        (input_hw, max_batch): ((usize, usize), usize),
        (precision, tiles): (plan::Precision, &TuneTable),
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let lowered = lower(model.spec, input_hw)?;
        let program = lowered.program;
        let host = weights::load(model.folder, model.manifest, &lowered.weights)?;
        let fp = (precision == plan::Precision::Fp16)
            .then(|| Fp16Program::new(&program))
            .transpose()?;
        let plans32 = (1..=max_batch)
            .map(|b| plan::arena(&program, b, plan::Precision::Fp32))
            .collect::<Result<Vec<_>, _>>()?;
        let plans16 = fp
            .as_ref()
            .map(|fp| {
                (1..=max_batch)
                    .map(|b| plan::arena_fp16(fp, b))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        let arena_bytes = plans32
            .iter()
            .chain(plans16.iter().flatten())
            .map(|p| p.total_bytes)
            .max()
            .unwrap_or(0);
        let runner = runner_for(runtime, &program)?;
        let arena = runner.alloc_arena(arena_bytes)?;
        let wide = upload_f32(store, owner, &lowered.weights, &host)?;
        let fp16 = match (&fp, &plans16) {
            (Some(fp), Some(plans)) => {
                let runner = runner_for(runtime, &program)?.with_convmma()?;
                let resident = upload_fp16((store, owner), (fp, &lowered.weights), (host, &wide))?;
                let bounds = plans
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let launch = launches_fp16(fp, p, i + 1, &Tiles(tiles))
                            .map_err(CudaRunError::from)?;
                        Bound::from_plan(&runner, launch, &arena)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Some(capture(runner, bounds, input_hw, (max_batch, resident))?)
            }
            _ => None,
        };
        let bounds = plans32
            .iter()
            .enumerate()
            .map(|(i, p)| Bound::new(&runner, &program, p, i + 1, &arena))
            .collect::<Result<Vec<_>, _>>()?;
        let fp32 = capture(runner, bounds, input_hw, (max_batch, wide))?;
        Ok(Self {
            fp32,
            fp16,
            program,
            arena_bytes: arena.bytes(),
            input_hw,
            shape: AnswerShape::of(model.spec, input_hw),
            precision,
        })
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    /// The precision [`Self::run`] serves.
    #[must_use]
    pub fn precision(&self) -> plan::Precision {
        self.precision
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][h][w]`) at the session's precision
    /// and returns each image's answer by the model's task.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`].
    pub fn run(&mut self, batch: usize, input: &[u8]) -> Result<Vec<Answer>, DeviceError> {
        Ok(self.run_at(self.precision, batch, input)?.answers)
    }

    /// [`Self::run`] at `precision`. An FP16 pass whose casts flagged a value FP16 cannot hold is
    /// rerun in the FP32 graphs and says so in [`Outcome::fell_back`]: a typed result, never an FP16
    /// answer computed from infinities.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch, an input of the wrong size, or FP16
    /// asked of a session not built for it; [`DeviceError::Cuda`] when a launch, the copy or the
    /// replay fails.
    pub fn run_at(
        &mut self,
        precision: plan::Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        let (h, w) = self.input_hw;
        if batch == 0 || batch > self.fp32.max_batch() {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.fp32.max_batch()
            )));
        }
        if input.len() != batch * 3 * h * w {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of 3x{h}x{w}",
                input.len()
            )));
        }
        if precision == plan::Precision::Fp16 && self.fp16.is_none() {
            return Err(DeviceError::Batch(
                "the session was not built for FP16".into(),
            ));
        }
        let (fp16, fp32) = (&mut self.fp16, &mut self.fp32);
        let (rows, precision, fell_back) = at_precision(
            precision,
            || match fp16.as_mut().map(|s| s.run(batch, input)) {
                Some(Ok(rows)) => Ok(Attempt::Done(rows)),
                Some(Err(CudaRunError::Fp16Overflow)) | None => Ok(Attempt::Overflow),
                Some(Err(other)) => Err(DeviceError::from(other)),
            },
            || Ok(fp32.run(batch, input)?),
        )?;
        Ok(Outcome {
            answers: Answer::split(&self.shape, &rows, batch),
            precision,
            fell_back,
        })
    }
}

/// The FP32 weights, resident through the store (a tensor two models share is resident once).
fn upload_f32(
    store: &WeightStore<CudaDevice>,
    owner: &ModelId,
    plan: &[WeightPlan],
    host: &[Vec<f32>],
) -> Result<Resident, DeviceError> {
    // The values were checked against the manifest's digest of the checkpoint tensor; the store
    // keys what it holds, the kernel layout.
    plan.iter()
        .zip(host)
        .map(|(w, values)| Ok(store.load_f32(owner, &w.name, values)?))
        .collect()
}

/// The weights of the FP16 program: the FP16 ones converted and uploaded as FP16, the others the
/// FP32 tensors already resident. A weight FP16 cannot hold is refused by name.
fn upload_fp16(
    (store, owner): (&WeightStore<CudaDevice>, &ModelId),
    (fp, plan): (&Fp16Program, &[WeightPlan]),
    (host, wide): (Vec<Vec<f32>>, &Resident),
) -> Result<Resident, DeviceError> {
    let stored = for_program(fp, plan, host)?;
    plan.iter()
        .zip(stored)
        .zip(wide)
        .map(|((w, stored), kept)| match stored {
            Stored::F16(bits) => Ok(store.load_f16(owner, &w.name, &bits)?),
            Stored::F32(_) => Ok(Arc::clone(kept)),
        })
        .collect()
}

/// Runs every size of `bounds` once, captures its graph and keeps the weights alive with it.
fn capture(
    runner: Runner,
    bounds: Vec<Bound>,
    input_hw: (usize, usize),
    (max_batch, resident): (usize, Resident),
) -> Result<CapturedSession, DeviceError> {
    let input = runner.alloc_input(max_batch * 3 * input_hw.0 * input_hw.1)?;
    let buffers: Vec<_> = resident.iter().map(|t| t.buffer()).collect();
    Ok(CapturedSession::capture(
        runner,
        bounds,
        input,
        (&buffers, Box::new(resident.clone())),
    )?)
}

/// A runner with the launchers the program's steps need: cuBLASLt for the classifier's linear
/// layer, the `obb` area for the oriented-box steps; the others stay unloaded, so a detector needs
/// neither built.
fn runner_for(runtime: &Arc<NnRuntime>, program: &Program) -> Result<Runner, CudaRunError> {
    let linear = program.steps.iter().any(|s| matches!(s, Step::Linear(_)));
    let oriented = program.steps.iter().any(|s| {
        matches!(s, Step::ObbDecode(_) | Step::ObbNms(_))
            || matches!(s, Step::Decode(d) if d.form == RowForm::Oriented)
    });
    let mut runner = Runner::load(runtime)?;
    if linear {
        runner = runner.with_linear()?;
    }
    if oriented {
        runner = runner.with_obb()?;
    }
    Ok(runner)
}
