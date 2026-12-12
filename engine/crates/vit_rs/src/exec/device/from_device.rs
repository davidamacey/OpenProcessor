//! Running the PE on input that is already on the card (card P2.4): the region slices a kernel
//! of the frame engine wrote, replayed from the session's captured graph as [`DeviceSession::run_at`]
//! replays an uploaded input.

use gpu_nn::net::cuda::DeviceSource;

use super::{DeviceError, DeviceSession, Outcome};
use crate::SpecError;

impl DeviceSession {
    /// [`Self::run`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][size][size]`, already on the card) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_from_device(
        &mut self,
        size: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_from_device_at(size, batch, parts)?.rows)
    }

    /// [`Self::run_at`] with the images read from `parts` on the card.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`]; parts of another total size are [`DeviceError::Cuda`] or
    /// [`DeviceError::Session`].
    pub fn run_from_device_at(
        &mut self,
        size: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        if self.set.program(size).is_none() {
            return Err(SpecError::UnsupportedBucket {
                size,
                buckets: self.set.keys(),
            }
            .into());
        }
        self.set
            .run_from_device(size, (batch, 3 * size * size), parts)
    }
}
