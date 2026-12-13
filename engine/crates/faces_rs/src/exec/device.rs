//! [`DeviceSession`]: a network on a card, run by `gpu_nn`'s device runner at FP32 or FP16.
//!
//! The weights are the checkpoint's tensors re-laid for the program ([`crate::recipe::build`]) and
//! uploaded through the card's [`WeightStore`] (a tensor two models share is resident once; the store
//! keys a tensor by the digest of the bytes it holds). The activations live in one arena allocation made
//! when the session loads, sized for the largest planned batch of the session's precision; each batch
//! size has its own plan and its own launches, captured as a CUDA graph at load, in that precision
//! only: an FP16 session holds no FP32 graph or weight copy, and a batch in which an image's casts
//! flag a value FP16 cannot hold fails naming that image (`fp16_non_finite`,
//! [`gpu_nn::net::cuda::PrecisionSessions`], shared with `yolors`).
//! The kernel areas are checked before anything is allocated, and a binary without them refuses ([`CudaRunError::AreaNotBuilt`]) instead of falling back to the host path.
//!
//! The governor's lease for the arena is taken by the engine's builder before the session opens
//! (`frame_engine::models::wired`); the session allocates the arena itself.

mod from_device;
mod rows;

pub use rows::CompactRows;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{DeviceArena, Model, Outcome, PrecisionError, PrecisionSessions};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

use crate::Lowered;
use crate::recipe::{Recipe, build};
use crate::weights::{Checkpoint, LoadError};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// The weights were refused (missing, wrong shape or size).
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The card's session refused or failed: a refused tensor, a plan that overflows, a program with
    /// no FP16 form, a weight FP16 cannot hold, a kernel area that is not built, a batch or an input
    /// of the wrong size.
    #[error(transparent)]
    Session(#[from] PrecisionError),
}

/// A network resident on a card.
pub struct DeviceSession {
    sessions: PrecisionSessions,
    program: Program,
    precision: Precision,
    per_image: usize,
    compact: Option<CompactRows>,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("sessions", &self.sessions)
            .field("precision", &self.precision)
            .finish_non_exhaustive()
    }
}

impl DeviceSession {
    /// Loads `lowered` with weights made from `ckpt` on `runtime`'s card for batches of up to
    /// `max_batch` images, in FP32.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] naming an area that is not built (or cuBLASLt that cannot be prepared),
    /// before anything is allocated; [`DeviceError::Load`] and [`DeviceError::Session`] for weights that
    /// are refused; [`DeviceError::Session`] for `max_batch == 0`; [`DeviceError::Session`] for a failed
    /// eager pass or capture of any batch size.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: (Lowered, &Checkpoint),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        Self::with_precision(
            runtime,
            weights,
            model,
            max_batch,
            (Precision::Fp32, &TuneTable::new()),
        )
    }

    /// [`Self::new`] at `precision`. FP16 also builds the FP16 graphs: the dense convolutions run on
    /// the tensor cores with the tiles of `tiles` (the heuristic where it holds no measured one) and
    /// the dense weights are uploaded as FP16; only the FP16 graphs are captured, and a batch with
    /// an image that overflows fails naming it ([`Self::run_at`]).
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
        model: (Lowered, &Checkpoint),
        max_batch: usize,
        precision: (Precision, &TuneTable),
    ) -> Result<Self, DeviceError> {
        Self::open(runtime, weights, model, max_batch, precision, None)
    }

    /// [`Self::with_precision`] for one shape of a network served at several, in `arena`: the one
    /// arena of the whole shape set ([`Self::shared_arena`]). The sessions of the set share the
    /// runtime's stream and run one at a time; the weights are uploaded once.
    ///
    /// # Errors
    ///
    /// As [`Self::with_precision`]; [`DeviceError::Session`] for an arena smaller than this shape's
    /// plan.
    pub fn in_arena(
        runtime: &Arc<NnRuntime>,
        weights: (&WeightStore<CudaDevice>, &ModelId),
        model: (Lowered, &Checkpoint),
        max_batch: usize,
        precision: (Precision, &TuneTable),
        arena: &DeviceArena,
    ) -> Result<Self, DeviceError> {
        Self::open(runtime, weights, model, max_batch, precision, Some(arena))
    }

    /// The arena of a network served at each of the `lowered` shapes, with sessions of up to
    /// `max_batch` images at `precision`: sized for the largest plan of any shape.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] for a plan that overflows or no shape.
    pub fn shared_arena(
        runtime: &Arc<NnRuntime>,
        lowered: &[&Lowered],
        (max_batch, precision): (usize, Precision),
    ) -> Result<DeviceArena, DeviceError> {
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
        (lowered, ckpt): (Lowered, &Checkpoint),
        max_batch: usize,
        (precision, tiles): (Precision, &TuneTable),
        arena: Option<&DeviceArena>,
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(PrecisionError::Batch("a session serves at least one image".into()).into());
        }
        let host = build(&lowered.weights, ckpt)?;
        let labels: Vec<String> = lowered
            .weights
            .iter()
            .map(|w| match &w.recipe {
                Recipe::Plain(name) => name.clone(),
                other => format!("{other:?}"),
            })
            .collect();
        let sessions = PrecisionSessions::load_in(
            runtime,
            weights,
            Model {
                program: &lowered.program,
                labels: labels.iter().map(String::as_str).collect(),
                weights: host,
            },
            (max_batch, precision == Precision::Fp16, &Tiles(tiles)),
            arena,
        )?;
        let per_image = lowered.program.input.bytes(1);
        Ok(Self {
            sessions,
            program: lowered.program,
            precision,
            per_image,
            compact: None,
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
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Runs `batch` images of planar `uint8` input at the session's precision and returns the output
    /// buffer, `[batch][rows][c]`.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`].
    pub fn run(&mut self, batch: usize, input: &[u8]) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_at(self.precision, batch, input)?.rows)
    }

    /// [`Self::run`] at `precision`, which must be the session's.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] for an empty or too large batch, an input of the wrong size, or a
    /// precision the session does not serve; `PrecisionError::NonFinite` (in
    /// [`DeviceError::Session`]) naming the images whose FP16 casts flagged a value FP16 cannot
    /// hold, never an answer computed from infinities; [`DeviceError::Session`] when a launch, the
    /// copy or the replay fails.
    pub fn run_at(
        &mut self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        if input.len() != batch * self.per_image {
            return Err(PrecisionError::Batch(format!(
                "{} input bytes for {batch} images of {} bytes",
                input.len(),
                self.per_image
            ))
            .into());
        }
        Ok(self.sessions.run_at(precision, batch, input)?)
    }
}
