//! Execution: a lowered, weighted network run on a batch.
//!
//! [`HostSession`] runs the program on the CPU through `gpu_nn`'s host runner, with the arena laid
//! out by the memory plan: the same steps, views and offsets the device runs. It is the reference
//! path for tests and machines without a card.

mod device;

pub use device::{BestOutcome, DeviceError, DeviceSession, Network};

use gpu_nn::net::host::HostError;
use gpu_nn::net::session::{SessionError, run_host};
use gpu_nn::net::{Program, ProgramInput};

use crate::graph::Lowered;
use crate::weights::{Checkpoint, LoadError, build};

/// Why a session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RunError {
    /// The batch is empty.
    #[error("a batch has at least one image")]
    EmptyBatch,
    /// The program does not read image planes.
    #[error("the program does not read image planes")]
    NotImage,
    /// The input is not `batch` images of the network's `3 x h x w` planes.
    #[error("the input holds {got} bytes, a batch of {batch} images of {h} x {w} needs {want}")]
    InputSize {
        /// Bytes given.
        got: usize,
        /// Bytes the batch needs.
        want: usize,
        /// Images in the batch.
        batch: usize,
        /// Image height.
        h: usize,
        /// Image width.
        w: usize,
    },
    /// The weights could not be built.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] gpu_runtime::PlanError),
    /// The host runner refused the program or its operands.
    #[error(transparent)]
    Host(#[from] HostError),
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

/// A lowered network with its weights, ready to run on the host.
#[derive(Debug)]
pub struct HostSession {
    program: Program,
    weights: Vec<Vec<f32>>,
    planes: (usize, usize),
}

impl HostSession {
    /// A session of `lowered` with weights made from `ckpt`.
    ///
    /// # Errors
    ///
    /// [`RunError::Load`] for weights the program cannot be given, [`RunError::NotImage`] for a
    /// program that reads something else than image planes.
    pub fn new(lowered: Lowered, ckpt: &Checkpoint) -> Result<Self, RunError> {
        let ProgramInput::Planes { hw: planes } = lowered.program.input else {
            return Err(RunError::NotImage);
        };
        Ok(Self {
            weights: build(&lowered.weights, ckpt)?,
            program: lowered.program,
            planes,
        })
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][h][w]`) and returns the output
    /// buffer, `[batch][rows][c]`.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch or an input of the wrong size.
    pub fn run(&self, batch: usize, input: &[u8]) -> Result<Vec<f32>, RunError> {
        if batch == 0 {
            return Err(RunError::EmptyBatch);
        }
        let (h, w) = self.planes;
        let want = batch * 3 * h * w;
        if input.len() != want {
            return Err(RunError::InputSize {
                got: input.len(),
                want,
                batch,
                h,
                w,
            });
        }
        Ok(run_host(&self.program, &self.weights, batch, input)?)
    }
}
