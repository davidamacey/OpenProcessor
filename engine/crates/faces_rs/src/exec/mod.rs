//! Execution: a lowered, weighted network run on a batch.
//!
//! [`HostSession`] runs the program on the CPU through `gpu_nn`'s host runner, with the arena laid out
//! by the memory plan: the same steps, views and offsets the device runs. It is the reference path for
//! tests and machines without a card. [`DeviceSession`] runs the same program on a card through
//! `gpu_nn`'s device runner.

mod device;

pub use device::{DeviceError, DeviceSession};

use gpu_nn::net::Program;
use gpu_nn::net::host::{self, HostError};

use crate::Lowered;
use crate::plan;
use crate::recipe::build;
use crate::weights::{Checkpoint, LoadError};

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
        let arena = match batch {
            0 => return Err(RunError::EmptyBatch),
            n => plan::arena(&self.program, n)?,
        };
        host::run(&self.program, &self.weights, &arena, batch, input).map_err(RunError::from)
    }
}
