//! [`DeviceSession`]: a model on a card, run by `gpu_nn`'s device runner.
//!
//! The weights are the manifest-verified, re-laid tensors of [`crate::weights::load`], uploaded
//! through the card's [`WeightStore`] (so a tensor two models share is resident once; the store
//! keys a tensor by the digest of the bytes it holds, here the kernel layout) and read by the
//! kernels from there. The activations live in one arena allocation made when the session loads,
//! sized for the largest planned batch; each batch size has its own plan and its own launches.
//! Every batch size is run once and captured as a CUDA graph when the session loads; `run(b)`
//! uploads the input and replays the graph of `b`. A session built for FP16 holds a second set of
//! graphs, lowered from the FP16 form of the program ([`gpu_nn::net::fp16`]) with the dense weights
//! uploaded as FP16, beside the FP32 set; both share one arena and the FP32 weights. A pass whose
//! casts flag a value FP16 cannot hold is rerun in the FP32 graphs ([`Outcome::fell_back`]), as
//! [`HostSession::run_at`](super::HostSession::run_at) does. All of it is
//! [`gpu_nn::net::cuda::PrecisionSessions`], shared with the face networks. The kernel areas are
//! checked before anything is allocated, and a binary without them refuses
//! ([`CudaRunError::AreaNotBuilt`]) instead of falling back to the host path.
//!
//! The model registry's scratch slots and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

mod from_device;

use std::path::Path;
use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{CudaRunError, Model, PrecisionError, PrecisionSessions};
use gpu_nn::net::fp16::Fp16Error;
use gpu_runtime::{CudaDevice, ModelId, WeightError, WeightStore};

use super::Outcome;
use crate::arch::{Spec, lower};
use crate::manifest::Manifest;
use crate::plan::tune::{Tiles, TuneTable};
use crate::weights::fp16::HalfError;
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
    /// The program has no FP16 form.
    #[error(transparent)]
    Fp16(#[from] Fp16Error),
    /// A weight cannot be held in FP16 (named).
    #[error(transparent)]
    Half(#[from] HalfError),
    /// The device runner refused or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The batch is empty, larger than the session was built for, or the input is the wrong size.
    #[error("{0}")]
    Batch(String),
}

impl From<PrecisionError> for DeviceError {
    fn from(error: PrecisionError) -> Self {
        match error {
            PrecisionError::Store(e) => Self::Store(e),
            PrecisionError::Plan(e) => Self::Plan(e),
            PrecisionError::Fp16(e) => Self::Fp16(e),
            PrecisionError::Half(e) => Self::Half(e),
            PrecisionError::Cuda(e) => Self::Cuda(e),
            PrecisionError::Batch(m) => Self::Batch(m),
            other => Self::Batch(other.to_string()),
        }
    }
}

/// A model resident on a card.
pub struct DeviceSession {
    sessions: PrecisionSessions,
    program: Program,
    input_hw: (usize, usize),
    shape: AnswerShape,
    precision: plan::Precision,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("sessions", &self.sessions)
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
        weights: (&WeightStore<CudaDevice>, &ModelId),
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
        let host = weights::load(model.folder, model.manifest, &lowered.weights)?;
        let sessions = PrecisionSessions::load(
            runtime,
            weights,
            Model {
                program: &lowered.program,
                labels: lowered.weights.iter().map(|w| w.name.as_str()).collect(),
                weights: host,
            },
            (max_batch, precision == plan::Precision::Fp16, &Tiles(tiles)),
        )?;
        Ok(Self {
            sessions,
            program: lowered.program,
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
        self.sessions.arena_bytes()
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
        if input.len() != batch * 3 * h * w {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of 3x{h}x{w}",
                input.len()
            )));
        }
        let run = self.sessions.run_at(precision, batch, input)?;
        Ok(self.outcome(run, batch))
    }

    fn outcome(&self, run: gpu_nn::net::cuda::Outcome, batch: usize) -> Outcome {
        Outcome {
            answers: Answer::split(&self.shape, &run.rows, batch),
            precision: run.precision,
            fell_back: run.fell_back,
        }
    }
}
