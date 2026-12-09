//! Execution: a lowered, weighted model run on a batch.
//!
//! [`HostSession`] runs the program on the CPU through `gpu_nn`'s host runner, with the arena
//! laid out by the memory plan: the same steps, views and offsets the device runs. It is the
//! reference path for tests, the CLI and machines without a card. [`DeviceSession`] runs the same
//! program on a card through `gpu_nn`'s device runner.

mod device;

pub use device::{DeviceError, DeviceSession, ModelFiles};

use gpu_nn::net::Program;
use gpu_nn::net::host::{self, HostError};

use crate::arch::{Lowered, Spec, Task, lower};
use crate::plan;
use crate::{Answer, SpecError};

/// A model ready to run on the host.
#[derive(Debug)]
pub struct HostSession {
    program: Program,
    weights: Vec<Vec<f32>>,
    task: Task,
    classes: usize,
}

/// Why a session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RunError {
    /// The architecture could not be lowered.
    #[error(transparent)]
    Spec(#[from] SpecError),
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

impl HostSession {
    /// A session for `spec` at `input_hw` with the weights (re-laid, in the lowering's order).
    ///
    /// # Errors
    ///
    /// [`RunError::Spec`] when the spec cannot be lowered at that size.
    pub fn new(
        spec: &Spec,
        input_hw: (usize, usize),
        weights: Vec<Vec<f32>>,
    ) -> Result<(Self, Lowered), RunError> {
        let lowered = lower(spec, input_hw)?;
        let session = Self {
            program: lowered.program.clone(),
            weights,
            task: spec.task,
            classes: spec.class_names.len(),
        };
        Ok((session, lowered))
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Runs `batch` images of planar `uint8` input and returns each image's answer: detections,
    /// oriented detections or class probabilities, by the model's task.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch or an input of the wrong size.
    pub fn run(&self, batch: usize, input: &[u8]) -> Result<Vec<Answer>, RunError> {
        if batch == 0 {
            return Err(RunError::EmptyBatch);
        }
        let arena = plan::arena(&self.program, batch, plan::Precision::Fp32)?;
        let rows = host::run(&self.program, &self.weights, &arena, batch, input)?;
        Ok(Answer::split(self.task, self.classes, &rows, batch))
    }
}
