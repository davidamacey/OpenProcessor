//! Execution: a lowered, weighted model run on a batch.
//!
//! [`HostSession`] runs the program on the CPU through `gpu_nn`'s host runner, with the arena
//! laid out by the memory plan: the same steps, views and offsets the device runs. It is the
//! reference path for tests, the CLI and machines without a card. [`DeviceSession`] runs the same
//! program on a card through `gpu_nn`'s device runner.

pub mod bench;
mod device;
pub mod sweep;

pub use device::{DeviceError, DeviceSession, ModelFiles};

use gpu_nn::net::Program;
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::host::{self, HostError};
use gpu_nn::net::session::{SessionError, arena_for_batch, run_host};
use gpu_nn::shape::SuppressParams;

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
    /// The memory plan overflowed, or the program has no FP16 form.
    #[error(transparent)]
    Plan(#[from] plan::ArenaError),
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
            SessionError::Plan(e) => Self::Plan(e.into()),
            SessionError::Host(e) => Self::Host(e),
        }
    }
}

/// What a run at a requested precision produced.
#[derive(Debug)]
pub struct Outcome {
    /// Each image's answer.
    pub answers: Vec<Answer>,
    /// The precision the answers were computed in: the one asked for.
    pub precision: Precision,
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
        let rows = run_host(&self.program, &self.weights, batch, input)?;
        Ok(Answer::split(&self.shape, &rows, batch))
    }

    /// [`Self::run`] with the suppression settings of each image given (`suppression[i]` for image `i`)
    /// in place of the model's own: the host reference of what a device session does when
    /// [`DeviceSession::set_suppression`] preceded its run.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch, an input of the wrong size, a model with no suppression, a
    /// number of rows other than `batch` or a row with a value out of bounds.
    pub fn run_suppressed(
        &self,
        batch: usize,
        input: &[u8],
        suppression: &[SuppressParams],
    ) -> Result<Vec<Answer>, RunError> {
        let arena = arena_for_batch(&self.program, batch)?;
        let rows = host::run_suppressed(
            &self.program,
            &self.weights,
            &arena,
            batch,
            input,
            (&[], suppression),
        )?;
        Ok(Answer::split(&self.shape, &rows, batch))
    }

    /// [`Self::run`] at `precision`. An FP16 run whose activations overflow (a result that is not
    /// finite) has no answer ([`HostError::Fp16Overflow`], `fp16_non_finite`): a typed error, never
    /// an FP16 answer computed from infinities and never a second run at another precision.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch, an input of the wrong size, a program with no FP16 form
    /// (a convolution input that is not a multiple of 8 channels, the max-blur pool) or an FP16
    /// activation that is not finite.
    pub fn run_at(
        &self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, RunError> {
        let answers = match precision {
            Precision::Fp16 => {
                let arena = arena_for_batch(&self.program, batch)?;
                let rows = host::run_fp16(&self.program, &self.weights, &arena, batch, input)?;
                Answer::split(&self.shape, &rows, batch)
            }
            Precision::Fp32 => self.run(batch, input)?,
        };
        Ok(Outcome { answers, precision })
    }
}
