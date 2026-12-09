//! [`DeviceSession::run_at`] on images that are already on the card (card P2.4): the region slices
//! a kernel of the frame engine wrote, copied device to device into the session's input and then
//! replayed as a captured graph, at the requested precision with the FP32 rerun on an overflow.

use gpu_nn::net::cuda::{CudaRunError, DeviceSource};

use super::{DeviceError, DeviceSession};
use crate::exec::{Attempt, Outcome, at_precision};
use crate::{Answer, plan};

impl DeviceSession {
    /// [`Self::run_at`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][h][w]`) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_from_device_at(
        &mut self,
        precision: plan::Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        if batch == 0 || batch > self.fp32.max_batch() {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.fp32.max_batch()
            )));
        }
        if precision == plan::Precision::Fp16 && self.fp16.is_none() {
            return Err(DeviceError::Batch(
                "the session was not built for FP16".into(),
            ));
        }
        let (fp16, fp32) = (&mut self.fp16, &mut self.fp32);
        let (rows, precision, fell_back) = at_precision(
            precision,
            || match fp16.as_mut().map(|s| s.run_from_device(batch, parts)) {
                Some(Ok(rows)) => Ok(Attempt::Done(rows)),
                Some(Err(CudaRunError::Fp16Overflow)) | None => Ok(Attempt::Overflow),
                Some(Err(other)) => Err(DeviceError::from(other)),
            },
            || Ok(fp32.run_from_device(batch, parts)?),
        )?;
        Ok(Outcome {
            answers: Answer::split(&self.shape, &rows, batch),
            precision,
            fell_back,
        })
    }
}
