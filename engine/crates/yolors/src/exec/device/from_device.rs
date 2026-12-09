//! [`DeviceSession::run_at`] on images that are already on the card (card P2.4): the region slices
//! a kernel of the frame engine wrote, copied device to device into the session's input and then
//! replayed as a captured graph, at the requested precision with the FP32 rerun on an overflow.

use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;

use super::{DeviceError, DeviceSession};
use crate::exec::Outcome;

impl DeviceSession {
    /// [`Self::run_at`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][h][w]`) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`]; parts of another total size are [`DeviceError::Session`].
    pub fn run_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        let run = self.sessions.run_from_device_at(precision, batch, parts)?;
        Ok(self.outcome(run, batch))
    }
}
