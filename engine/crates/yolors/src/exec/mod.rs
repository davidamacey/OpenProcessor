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

use crate::arch::{Lowered, Spec, lower};
use crate::plan;
use crate::{Answer, AnswerShape, SpecError};

/// A model ready to run on the host.
#[derive(Debug)]
pub struct HostSession {
    program: Program,
    weights: Vec<Vec<f32>>,
    shape: AnswerShape,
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

/// What a run at a requested precision produced.
#[derive(Debug)]
pub struct Outcome {
    /// Each image's answer.
    pub answers: Vec<Answer>,
    /// The precision the answers were computed in.
    pub precision: plan::Precision,
    /// Whether an FP16 run overflowed and the batch was rerun in FP32 (then `precision` is FP32).
    pub fell_back: bool,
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
            shape: AnswerShape::of(spec, input_hw),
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
        Ok(Answer::split(&self.shape, &rows, batch))
    }

    /// [`Self::run`] at `precision`. An FP16 run whose activations overflow (a result that is not finite)
    /// is rerun in FP32 and says so in [`Outcome::fell_back`]: a typed result, never an FP16 answer
    /// computed from infinities.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch, an input of the wrong size, or a program with no FP16 form
    /// (a convolution input that is not a multiple of 8 channels, the max-blur pool).
    pub fn run_at(
        &self,
        precision: plan::Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, RunError> {
        if batch == 0 {
            return Err(RunError::EmptyBatch);
        }
        let arena = plan::arena(&self.program, batch, plan::Precision::Fp32)?;
        if precision == plan::Precision::Fp16 {
            match host::run_fp16(&self.program, &self.weights, &arena, batch, input) {
                Ok(rows) => {
                    return Ok(Outcome {
                        answers: Answer::split(&self.shape, &rows, batch),
                        precision,
                        fell_back: false,
                    });
                }
                Err(HostError::Fp16Overflow) => {
                    return Ok(Outcome {
                        answers: self.run(batch, input)?,
                        precision: plan::Precision::Fp32,
                        fell_back: true,
                    });
                }
                Err(other) => return Err(other.into()),
            }
        }
        Ok(Outcome {
            answers: self.run(batch, input)?,
            precision,
            fell_back: false,
        })
    }
}
