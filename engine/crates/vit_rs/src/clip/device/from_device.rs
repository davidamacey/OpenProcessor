//! [`DeviceSession::run_image`] on pixels that are already on the card (card P2.4): the region
//! slices a kernel of the frame engine wrote, copied device to device into the session's input.

use gpu_nn::net::cuda::DeviceSource;

use super::{DeviceSession, KEY, Tower};
use crate::exec::{DeviceError, Outcome};

impl DeviceSession {
    /// [`Self::run_image`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][size][size]`) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run_image`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_image_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_image_from_device_at(batch, parts)?.rows)
    }

    /// [`Self::run_image_from_device`] with the precision the rows were computed in
    /// ([`Outcome::precision`]).
    ///
    /// # Errors
    ///
    /// As [`Self::run_image_from_device`].
    pub fn run_image_from_device_at(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        match &mut self.tower {
            Tower::Image(set) => set.run_from_device(KEY, (batch, self.per_image), parts),
            Tower::Text(_) => Err(DeviceError::Batch("pixels given to a text tower".into())),
        }
    }
}
