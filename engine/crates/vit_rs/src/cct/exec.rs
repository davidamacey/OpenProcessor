//! Execution of the reader: [`HostSession`] runs the program on the CPU through `gpu_nn`'s host
//! runner with the arena laid out by the memory plan (the reference path of the tests and of
//! machines without a card); [`DeviceSession`] runs the same program on a card through the device
//! runner.

mod device;

pub use device::{DeviceSession, ModelFiles};

use super::decode::{Read, read};
use super::graph::{Stop, lower};
use super::spec::CctSpec;
use super::weights::build;
use crate::exec::{RunError, run_program};
use crate::weights::Checkpoint;
use gpu_nn::net::Program;

/// The reader at one stop, ready to run on the host.
#[derive(Debug)]
pub struct HostSession {
    program: Program,
    weights: Vec<Vec<f32>>,
    stop: Stop,
    classes: usize,
}

impl HostSession {
    /// A session for `spec` ending at `stop`.
    ///
    /// # Errors
    ///
    /// [`RunError::Spec`] for a stop past the model's blocks; [`RunError::Load`] for weights the
    /// program cannot be given.
    pub fn new(spec: &CctSpec, ckpt: &Checkpoint, stop: Stop) -> Result<Self, RunError> {
        let lowered = lower(spec, stop)?;
        let weights = build(&lowered.weights, ckpt, spec)?;
        Ok(Self {
            program: lowered.program,
            weights,
            stop,
            classes: spec.classes,
        })
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Runs `batch` crops of planar `uint8` RGB (`[batch][3][height][width]`) and returns the
    /// stop's buffer, `[batch][rows][c]`.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch or an input of the wrong size.
    pub fn run(&self, batch: usize, input: &[u8]) -> Result<Vec<f32>, RunError> {
        run_program(&self.program, &self.weights, batch, input)
    }

    /// Runs the crops and reads each one's slots; the session must end at [`Stop::Logits`].
    ///
    /// # Errors
    ///
    /// [`RunError::NotLogits`] for another stop, otherwise as [`Self::run`] and [`read`].
    pub fn read(&self, batch: usize, input: &[u8]) -> Result<Vec<Read>, RunError> {
        if self.stop != Stop::Logits {
            return Err(RunError::NotLogits);
        }
        let logits = self.run(batch, input)?;
        logits
            .chunks(logits.len() / batch)
            .map(|one| read(one, self.classes).map_err(RunError::from))
            .collect()
    }
}
