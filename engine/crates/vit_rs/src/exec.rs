//! Execution: a lowered, weighted model run on a batch.
//!
//! [`HostSession`] runs the program on the CPU through `gpu_nn`'s host runner, with the arena laid
//! out by the memory plan: the same steps, views and offsets the device runs. It is the reference
//! path for tests and machines without a card. [`DeviceSession`] runs the same programs on a card
//! through `gpu_nn`'s device runner, both buckets in one arena; the registry wiring that serves it
//! is the engine card (`frame_engine::models::pe` refuses until then).

mod device;

pub(crate) use device::{CapturedSet, EagerSet, Item, check_batch};
pub use device::{DeviceError, DeviceSession, ModelFiles, Outcome, Precision};

use gpu_nn::net::Program;
use gpu_nn::net::host::HostError;
use gpu_nn::net::session::{SessionError, run_host};

use crate::SpecError;
use crate::arch::{PeSpec, Stop, lower};
use crate::weights::{self, Checkpoint, LoadError};

impl From<SessionError> for RunError {
    fn from(error: SessionError) -> Self {
        match error {
            SessionError::EmptyBatch => Self::EmptyBatch,
            SessionError::Plan(e) => Self::Plan(e),
            SessionError::Host(e) => Self::Host(e),
        }
    }
}

/// A model at one bucket, ready to run on the host.
#[derive(Debug)]
pub struct HostSession {
    program: Program,
    weights: Vec<Vec<f32>>,
}

/// Why a session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RunError {
    /// The architecture could not be lowered.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The weights could not be built.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] gpu_runtime::PlanError),
    /// The host runner refused the program or its operands.
    #[error(transparent)]
    Host(#[from] HostError),
    /// The batch is empty.
    #[error("a batch has at least one image")]
    EmptyBatch,
    /// The answer could not be decoded.
    #[error(transparent)]
    Decode(#[from] crate::cct::DecodeError),
    /// A read was asked of a session that does not end at the logits.
    #[error("a read needs a session that ends at the logits")]
    NotLogits,
}

impl HostSession {
    /// A session for `spec` at the bucket `hw`, `(height, width)`, ending at `stop`.
    ///
    /// # Errors
    ///
    /// [`RunError::Spec`] for a size that is not a bucket; [`RunError::Load`] for weights the
    /// program cannot be given.
    pub fn new(
        spec: &PeSpec,
        ckpt: &Checkpoint,
        hw: (usize, usize),
        stop: Stop,
    ) -> Result<Self, RunError> {
        let lowered = lower(spec, hw, stop)?;
        let weights = weights::build(&lowered.weights, ckpt, spec, lowered.bucket)?;
        Ok(Self {
            program: lowered.program,
            weights,
        })
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Runs `batch` images of planar `uint8` input and returns the stop's buffer, `[batch][rows][c]`.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch or an input of the wrong size.
    pub fn run(&self, batch: usize, input: &[u8]) -> Result<Vec<f32>, RunError> {
        run_program(&self.program, &self.weights, batch, input)
    }
}

/// `program` on the host runner with the arena of its memory plan for `batch` images.
///
/// # Errors
///
/// [`RunError`] for an empty batch, a plan that overflows or operands the program refuses.
pub(crate) fn run_program(
    program: &Program,
    weights: &[Vec<f32>],
    batch: usize,
    input: &[u8],
) -> Result<Vec<f32>, RunError> {
    Ok(run_host(program, weights, batch, input)?)
}
