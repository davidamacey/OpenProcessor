//! [`DeviceSession::run`] on crops that are already on the card (card P2.4): the region slices a
//! kernel of the frame engine wrote, copied device to device into the session's input.

use gpu_nn::net::cuda::{DeviceSource, expect_total};

use super::{DeviceError, DeviceSession};
use crate::SpecError;
use crate::buckets::Shape;

impl DeviceSession {
    /// [`Self::run`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][h][w]`) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_from_device(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        let largest = self.max_batch;
        if !(1..=largest).contains(&batch) {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {largest}"
            )));
        }
        let Some(at) = self.residents.iter().position(|r| r.shape == shape) else {
            return Err(
                SpecError::Shape(format!("{shape:?} is not one of {:?}", self.shapes())).into(),
            );
        };
        expect_total(parts, batch * shape.input_bytes())?;
        self.runner.copy_input_from_device(parts, &mut self.input)?;
        let resident = &mut self.residents[at];
        let weights: Vec<_> = resident.weights.iter().map(|t| t.buffer()).collect();
        let bound = &mut resident.bound[batch - 1];
        bound.run(&self.runner, &self.input, &weights)?;
        Ok(bound.read_output(&self.runner)?)
    }
}
