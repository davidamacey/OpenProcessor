//! [`DeviceSession`]: a model on a card, run by `gpu_nn`'s device runner.
//!
//! The weights are the manifest-verified, re-laid tensors of [`crate::weights::load`], uploaded
//! through the card's [`WeightStore`] (so a tensor two models share is resident once; the store
//! keys a tensor by the digest of the bytes it holds, here the kernel layout) and read by the
//! kernels from there. The activations live in one arena allocation made when the session loads,
//! sized for the largest planned batch; each batch size has its own plan and its own launches.
//! Every batch size is run once and captured as a CUDA graph when the session loads; `run(b)`
//! uploads the input and replays the graph of `b`. A session built for FP16 captures only the FP16
//! graphs, lowered from the FP16 form of the program ([`gpu_nn::net::fp16`]) with the dense weights
//! uploaded as FP16; its arena is planned for FP16. An image whose casts flagged a value FP16 cannot
//! hold is rerun alone in FP32, eagerly ([`Outcome::fell_back`]), and the other images of the batch
//! keep their FP16 rows. All of it is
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
use gpu_nn::net::cuda::{DeviceArena, Model, PrecisionError, PrecisionSessions};
use gpu_nn::net::fp16::Precision;
use gpu_nn::shape::SuppressParams;
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

use super::Outcome;
use crate::arch::{Fusion, Spec, lower, lower_with};
use crate::manifest::Manifest;
use crate::weights::{self, LoadError};
use crate::{Answer, AnswerShape, SpecError};
use gpu_nn::net::tune::{Tiles, TuneTable};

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
    /// The card's session refused or failed: a refused tensor, a plan that overflows, a program with
    /// no FP16 form, a weight FP16 cannot hold, a kernel area that is not built, a batch or an input
    /// of the wrong size.
    #[error(transparent)]
    Session(#[from] PrecisionError),
}

/// A model resident on a card.
pub struct DeviceSession {
    sessions: PrecisionSessions,
    program: Program,
    input_hw: (usize, usize),
    shape: AnswerShape,
    precision: Precision,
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
    /// [`DeviceError::Session`] naming an area that is not built, before anything is allocated;
    /// [`DeviceError::Spec`], [`DeviceError::Load`] and [`DeviceError::Session`] for an architecture
    /// or weights that are refused; [`DeviceError::Session`] for `max_batch == 0`; [`DeviceError::Session`]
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
            (Precision::Fp32, &TuneTable::new()),
        )
    }

    /// [`Self::new`] at `precision`. FP16 also builds the FP16 graphs: the dense convolutions run on
    /// the tensor cores with the tiles of `tiles` (the heuristic where it holds no measured one) and
    /// the dense weights are uploaded as FP16; only the FP16 graphs are captured, and an image that
    /// overflows is rerun in FP32 eagerly ([`Self::run_at`]).
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also [`DeviceError::Session`] for a program with no FP16 form,
    /// [`DeviceError::Session`] naming a weight FP16 cannot hold, and [`DeviceError::Session`] when the
    /// `convmma` area is not built or the card is below compute capability 8.0 (there is no fallback
    /// to another path).
    pub fn with_precision(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        size: ((usize, usize), usize),
        precision: (Precision, &TuneTable),
    ) -> Result<Self, DeviceError> {
        Self::open(
            runtime,
            weights,
            model,
            size,
            precision,
            (None, Fusion::default()),
        )
    }

    /// [`Self::with_precision`] with the lowering's sibling-convolution fusion set: [`Fusion::Off`] is
    /// the unfused program the byte rows of the fused one are compared with.
    ///
    /// # Errors
    ///
    /// As [`Self::with_precision`].
    pub fn with_fusion(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        size: ((usize, usize), usize),
        (precision, fusion): ((Precision, &TuneTable), Fusion),
    ) -> Result<Self, DeviceError> {
        Self::open(runtime, weights, model, size, precision, (None, fusion))
    }

    /// [`Self::with_precision`] for one shape of a model served at several, in `arena`: the one
    /// arena of the whole shape set ([`Self::shared_arena`]). The sessions of the set share the
    /// runtime's stream and run one at a time; the weights are uploaded once.
    ///
    /// # Errors
    ///
    /// As [`Self::with_precision`]; [`DeviceError::Session`] for an arena smaller than this
    /// shape's plan.
    pub fn in_arena(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        size: ((usize, usize), usize),
        precision: (Precision, &TuneTable),
        arena: &DeviceArena,
    ) -> Result<Self, DeviceError> {
        Self::open(
            runtime,
            weights,
            model,
            size,
            precision,
            (Some(arena), Fusion::default()),
        )
    }

    /// The arena of a model served at each of `shapes` (`(height, width)`), with sessions of up to
    /// `max_batch` images at `precision`: sized for the largest plan of any shape.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Spec`] for a shape the architecture does not lower at;
    /// [`DeviceError::Session`] for a plan that overflows or no shape.
    pub fn shared_arena(
        runtime: &Arc<NnRuntime>,
        spec: &Spec,
        shapes: &[(usize, usize)],
        (max_batch, precision): (usize, Precision),
    ) -> Result<DeviceArena, DeviceError> {
        let lowered = shapes
            .iter()
            .map(|&hw| lower(spec, hw))
            .collect::<Result<Vec<_>, _>>()?;
        let programs: Vec<&Program> = lowered.iter().map(|l| &l.program).collect();
        Ok(PrecisionSessions::shared_arena(
            runtime,
            &programs,
            (max_batch, precision == Precision::Fp16),
        )?)
    }

    fn open(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        (input_hw, max_batch): ((usize, usize), usize),
        (precision, tiles): (Precision, &TuneTable),
        (arena, fusion): (Option<&DeviceArena>, Fusion),
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(PrecisionError::Batch("a session serves at least one image".into()).into());
        }
        let lowered = lower_with(model.spec, input_hw, fusion)?;
        let host = weights::load(model.folder, model.manifest, &lowered.weights)?;
        let sessions = PrecisionSessions::load_in(
            runtime,
            weights,
            Model {
                program: &lowered.program,
                labels: lowered.weights.iter().map(|w| w.name.as_str()).collect(),
                weights: host,
            },
            (max_batch, precision == Precision::Fp16, &Tiles(tiles)),
            arena,
        )?;
        Ok(Self {
            sessions,
            program: lowered.program,
            input_hw,
            shape: AnswerShape::of(model.spec, input_hw),
            precision,
        })
    }

    /// The suppression settings of the next run, one row per image of its batch (the run after it is
    /// back on the model's own): the floor, overlap threshold, class rule and row limit a call asks
    /// for. They reach the kernel through a buffer written before the replay, so the captured graphs
    /// serve every setting.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] for a model with no axis-aligned suppression (an end-to-end head keeps
    /// its top rows with none), no rows, or a row with a value out of bounds.
    pub fn set_suppression(&mut self, rows: Vec<SuppressParams>) -> Result<(), DeviceError> {
        Ok(self.sessions.set_suppression(rows)?)
    }

    /// The model's own suppression settings; `None` for a model with no axis-aligned suppression.
    #[must_use]
    pub fn suppression_defaults(&self) -> Option<SuppressParams> {
        self.sessions.suppression_defaults()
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
    pub fn precision(&self) -> Precision {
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

    /// [`Self::run`] at `precision`. An image whose FP16 casts flagged a value FP16 cannot hold is
    /// rerun alone in FP32 and the batch says so in [`Outcome::fell_back`]: a typed result, never an
    /// FP16 answer computed from infinities.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] for an empty or too large batch, an input of the wrong size, or FP16
    /// asked of a session not built for it; [`DeviceError::Session`] when a launch, the copy or the
    /// replay fails.
    pub fn run_at(
        &mut self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        let (h, w) = self.input_hw;
        if input.len() != batch * 3 * h * w {
            return Err(PrecisionError::Batch(format!(
                "{} input bytes for {batch} images of 3x{h}x{w}",
                input.len()
            ))
            .into());
        }
        let run = self.sessions.run_at(precision, batch, input)?;
        Ok(self.outcome(run, batch))
    }

    /// Uploads `batch` images of planar `uint8` input as the session's input without running it,
    /// for [`Self::time_replay`].
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] for an input of the wrong size or a failed copy.
    pub fn stage(&mut self, batch: usize, input: &[u8]) -> Result<(), DeviceError> {
        let (h, w) = self.input_hw;
        if input.len() != batch * 3 * h * w {
            return Err(PrecisionError::Batch(format!(
                "{} input bytes for {batch} images of 3x{h}x{w}",
                input.len()
            ))
            .into());
        }
        Ok(self.sessions.stage(input)?)
    }

    /// The device milliseconds of one replay of the graph of `batch` on the staged input: events
    /// around the launch only, no upload, no overflow flag, no read-back.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] for a batch the session was not built for or a failed replay.
    pub fn time_replay(&mut self, batch: usize) -> Result<f32, DeviceError> {
        Ok(self.sessions.time_replay(batch)?)
    }

    fn outcome(&self, run: gpu_nn::net::cuda::Outcome, batch: usize) -> Outcome {
        Outcome {
            answers: Answer::split(&self.shape, &run.rows, batch),
            precision: run.precision,
            fell_back: run.fell_back,
            reran: run.reran,
        }
    }
}
