//! [`DeviceSession::run_from_device_at`] on images that are already on the card (card P2.4): the
//! region slices a kernel of the frame engine wrote, copied device to device into the session's input
//! and replayed as a captured graph, at the requested precision with the FP32 rerun on an overflow.

use gpu_nn::net::cuda::{DeviceSource, Outcome};
use gpu_nn::net::fp16::Precision;

use super::{DeviceError, DeviceSession};

impl DeviceSession {
    /// [`Self::run_at`] with the `batch` images read from `parts` (planar `uint8`) instead of from
    /// host memory.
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
        Ok(self.sessions.run_from_device_at(precision, batch, parts)?)
    }

    /// [`Self::run_from_device_at`] at the session's precision, the output buffer only.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device_at`].
    pub fn run_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_from_device_at(self.precision, batch, parts)?.rows)
    }
}
