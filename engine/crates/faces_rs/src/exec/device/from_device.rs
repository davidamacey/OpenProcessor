//! [`DeviceSession::run`] on images that are already on the card (card P2.4): the region slices a
//! kernel of the frame engine wrote, copied device to device into the session's input.

use gpu_nn::net::cuda::{DeviceSource, expect_total};

use super::{DeviceError, DeviceSession};

impl DeviceSession {
    /// [`Self::run`] with the `batch` images read from `parts` (planar `uint8`) instead of from
    /// host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        if batch == 0 || batch > self.bound.len() {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.bound.len()
            )));
        }
        expect_total(parts, batch * self.per_image)?;
        self.runner.copy_input_from_device(parts, &mut self.input)?;
        let weights: Vec<_> = self.weights.iter().map(|t| t.buffer()).collect();
        let bound = &mut self.bound[batch - 1];
        bound.run(&self.runner, &self.input, &weights)?;
        Ok(bound.read_output(&self.runner)?)
    }
}
