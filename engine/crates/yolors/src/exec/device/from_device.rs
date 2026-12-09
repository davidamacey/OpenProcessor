//! [`DeviceSession::run`] on images that are already on the card (card P2.4): the region slices a
//! kernel of the frame engine wrote, copied device to device into the session's input and then
//! replayed as a captured graph.

use gpu_nn::net::cuda::DeviceSource;

use super::{DeviceError, DeviceSession};
use crate::Answer;

impl DeviceSession {
    /// [`Self::run`] with the `batch` images read from `parts` (planar `uint8`, `[batch][3][h][w]`)
    /// instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<Answer>, DeviceError> {
        if batch == 0 || batch > self.captured.max_batch() {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.captured.max_batch()
            )));
        }
        let rows = self.captured.run_from_device(batch, parts)?;
        Ok(Answer::split(&self.shape, &rows, batch))
    }
}
