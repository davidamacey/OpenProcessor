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
use gpu_nn::net::session::{SessionError, arena_for_batch, run_host};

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
        let rows = run_host(&self.program, &self.weights, batch, input)?;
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
        let arena = arena_for_batch(&self.program, batch)?;
        let (answers, precision, fell_back) = at_precision(
            precision,
            || match host::run_fp16(&self.program, &self.weights, &arena, batch, input) {
                Ok(rows) => Ok(Attempt::Done(Answer::split(&self.shape, &rows, batch))),
                Err(HostError::Fp16Overflow) => Ok(Attempt::Overflow),
                Err(other) => Err(other.into()),
            },
            || self.run(batch, input),
        )?;
        Ok(Outcome {
            answers,
            precision,
            fell_back,
        })
    }
}

/// What an FP16 attempt came to.
pub(crate) enum Attempt<R> {
    /// It produced a result.
    Done(R),
    /// An activation overflowed FP16: nothing is returned from it.
    Overflow,
}

/// The control flow of a run at a requested precision, shared by the host and the device sessions:
/// an FP32 request runs FP32; an FP16 request tries FP16 and, when an activation overflowed, reruns
/// the same batch in FP32 and says so (`true`), so no answer is ever computed from infinities.
pub(crate) fn at_precision<R, E>(
    requested: plan::Precision,
    fp16: impl FnOnce() -> Result<Attempt<R>, E>,
    fp32: impl FnOnce() -> Result<R, E>,
) -> Result<(R, plan::Precision, bool), E> {
    if requested == plan::Precision::Fp16 {
        if let Attempt::Done(result) = fp16()? {
            return Ok((result, plan::Precision::Fp16, false));
        }
        return Ok((fp32()?, plan::Precision::Fp32, true));
    }
    Ok((fp32()?, plan::Precision::Fp32, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[derive(Debug, PartialEq)]
    struct Boom;

    #[test]
    fn an_fp16_pass_that_overflowed_is_rerun_in_fp32_and_says_so() {
        let reruns = Cell::new(0);
        let got = at_precision(
            plan::Precision::Fp16,
            || Ok::<_, Boom>(Attempt::<u32>::Overflow),
            || {
                reruns.set(reruns.get() + 1);
                Ok(7)
            },
        );
        assert_eq!(got, Ok((7, plan::Precision::Fp32, true)));
        assert_eq!(reruns.get(), 1);
    }

    #[test]
    fn an_fp16_pass_that_finished_is_not_rerun() {
        let got = at_precision(
            plan::Precision::Fp16,
            || Ok::<_, Boom>(Attempt::Done(3)),
            || Err(Boom),
        );
        assert_eq!(got, Ok((3, plan::Precision::Fp16, false)));
    }

    #[test]
    fn an_fp32_request_never_tries_fp16_and_an_error_is_not_a_fallback() {
        let got = at_precision(
            plan::Precision::Fp32,
            || Err::<Attempt<u32>, _>(Boom),
            || Ok(5),
        );
        assert_eq!(got, Ok((5, plan::Precision::Fp32, false)));
        let failed = at_precision(
            plan::Precision::Fp16,
            || Err::<Attempt<u32>, _>(Boom),
            || Ok(5),
        );
        assert_eq!(failed, Err(Boom));
    }
}
