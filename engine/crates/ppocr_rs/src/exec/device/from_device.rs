//! [`DeviceSession::run`] on crops that are already on the card (card P2.4): the region slices a
//! kernel of the frame engine wrote, copied device to device into the session's input.

use gpu_nn::net::cuda::{DeviceSource, expect_total};

use super::{DeviceError, DeviceSession};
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
        self.run_with(shape, batch, |runner, staged| {
            expect_total(parts, batch * shape.input_bytes())?;
            Ok(runner.copy_input_from_device(parts, staged)?)
        })
    }
}
