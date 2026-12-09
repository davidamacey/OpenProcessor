//! [`HostSession`]: a lowered CLIP-family tower on the CPU, through `gpu_nn`'s host runner with
//! the arena laid out by the memory plan: the same steps, views and offsets the device runs.

use gpu_nn::net::Program;
use gpu_nn::net::host::{self};

use super::recipe::{Lowered, build};
use crate::exec::RunError;
use crate::plan;
use crate::weights::Checkpoint;

/// A lowered tower with its weights, ready to run on the host.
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
        let weights = build(&lowered.weights, ckpt)?;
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

    /// Runs `batch` images of planar `uint8` input (`[batch][3][size][size]`) and returns the
    /// output buffer, `[batch][rows][c]`.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch, an input of the wrong size or a program fed token ids.
    pub fn run_image(&self, batch: usize, input: &[u8]) -> Result<Vec<f32>, RunError> {
        let arena = self.arena(batch)?;
        Ok(host::run(
            &self.program,
            &self.weights,
            &arena,
            batch,
            input,
        )?)
    }

    /// Runs `batch` rows of token ids (`[batch][len]`) and returns the output buffer.
    ///
    /// # Errors
    ///
    /// [`RunError`] for an empty batch, ids of the wrong count or outside the vocabulary, or a
    /// program fed pixels.
    pub fn run_text(&self, batch: usize, ids: &[i32]) -> Result<Vec<f32>, RunError> {
        let arena = self.arena(batch)?;
        Ok(host::run_tokens(
            &self.program,
            &self.weights,
            &arena,
            batch,
            ids,
        )?)
    }

    fn arena(&self, batch: usize) -> Result<gpu_nn::net::host::Arena, RunError> {
        if batch == 0 {
            return Err(RunError::EmptyBatch);
        }
        Ok(plan::arena(&self.program, batch)?)
    }
}
