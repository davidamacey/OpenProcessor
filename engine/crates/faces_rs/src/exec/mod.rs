//! Execution: a lowered, weighted network run on a batch.
//!
//! [`HostSession`] runs the program on the CPU through `gpu_nn`'s host runner, with the arena laid out
//! by the memory plan: the same steps, views and offsets the device runs. It is the reference path for
//! tests and machines without a card. [`DeviceSession`] runs the same program on a card through
//! `gpu_nn`'s device runner.

mod device;

pub use device::{CompactRows, DeviceError, DeviceSession};

use gpu_nn::net::Program;
use gpu_nn::net::cuda::{Attempt, at_precision};
use gpu_nn::net::host::{self, HostError};
use gpu_nn::net::session::{SessionError, arena_for_batch, run_host};

use crate::Lowered;
use crate::recipe::build;
use crate::weights::{Checkpoint, LoadError};
use gpu_nn::net::fp16::Precision;

/// Why a session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RunError {
    /// The weights could not be made from the checkpoint.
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
}

impl From<SessionError> for RunError {
    fn from(error: SessionError) -> Self {
        match error {
            SessionError::EmptyBatch => Self::EmptyBatch,
            SessionError::Plan(e) => Self::Plan(e),
            SessionError::Host(e) => Self::Host(e),
        }
    }
}

/// What a run at a requested precision produced.
#[derive(Debug)]
pub struct Outcome {
    /// The output buffer, `[batch][rows][c]`.
    pub rows: Vec<f32>,
    /// The precision the rows were computed in.
    pub precision: Precision,
    /// Whether an FP16 run overflowed and the whole batch was rerun in FP32 (then `precision` is
    /// FP32); the card reruns only the overflowed images (`gpu_nn::net::cuda::Outcome::reran`).
    pub fell_back: bool,
}

/// A lowered network with its weights, ready to run on the host.
#[derive(Debug)]
pub struct HostSession {
    program: Program,
    weights: Vec<Vec<f32>>,
}

impl HostSession {
    /// A session of `lowered` with weights made from `ckpt`.
    ///
    /// # Errors
    ///
    /// [`RunError::Load`] for weights the program cannot be given.
    pub fn new(lowered: Lowered, ckpt: &Checkpoint) -> Result<Self, RunError> {
        Ok(Self {
            weights: build(&lowered.weights, ckpt)?,
            program: lowered.program,
        })
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][h][w]`) and returns the output buffer,
    /// `[batch][rows][c]` (split by [`crate::scrfd::Heads::split`] for the detector; the recogniser's
    /// is `[batch][1][embedding]`).
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch or an input of the wrong size.
    pub fn run(&self, batch: usize, input: &[u8]) -> Result<Vec<f32>, RunError> {
        Ok(run_host(&self.program, &self.weights, batch, input)?)
    }

    /// [`Self::run`] at `precision`. An FP16 run whose activations overflow (a result that is not
    /// finite) is rerun in FP32 and says so in [`Outcome::fell_back`]: a typed result, never an FP16
    /// answer computed from infinities.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch, an input of the wrong size, or a program with no FP16 form.
    pub fn run_at(
        &self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, RunError> {
        let arena = arena_for_batch(&self.program, batch)?;
        let (rows, precision, fell_back) = at_precision(
            precision,
            || match host::run_fp16(&self.program, &self.weights, &arena, batch, input) {
                Ok(rows) => Ok(Attempt::Done(rows)),
                Err(HostError::Fp16Overflow) => Ok(Attempt::Overflow),
                Err(other) => Err(other.into()),
            },
            || self.run(batch, input),
        )?;
        Ok(Outcome {
            rows,
            precision,
            fell_back,
        })
    }
}
