//! [`DeviceSession::run_at`] on images that are already on the card (card P2.4): the region slices
//! a kernel of the frame engine wrote, copied device to device into the session's input and then
//! replayed as a captured graph, at the session's precision.
//! [`DeviceSession::launch_from_device_at`] splits that run in two, so the caller can queue the
//! next batch before it waits for this one (plan 16 V4; `gpu_nn::net::cuda::PrecisionSessions`).

use gpu_nn::net::cuda::{DeviceSource, PendingRun, Started};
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

    /// [`Self::run_from_device_at`] split in two: the batch is queued on the session's stream and
    /// [`Self::finish`] answers it, so the next batch can be queued before this one is waited for.
    /// A batch the session cannot queue (FP32 asked of an FP16 session) is answered here
    /// ([`Started::Done`]).
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device_at`]; [`DeviceError::Session`] when the session already holds
    /// the most batches in flight it takes.
    pub fn launch_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Started<Outcome>, DeviceError> {
        Ok(
            match self
                .sessions
                .launch_from_device_at(precision, batch, parts)?
            {
                Started::Done(run) => Started::Done(self.outcome(run, batch)),
                Started::Queued(pending) => Started::Queued(pending),
            },
        )
    }

    /// Waits for a batch of [`Self::launch_from_device_at`] and answers it as
    /// [`Self::run_from_device_at`] would have.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] when the pass or the copy failed, an image's FP16 pass is not
    /// finite ([`gpu_nn::net::cuda::PrecisionError::NonFinite`]), or `pending` was launched with
    /// another read.
    pub fn finish(&mut self, pending: PendingRun) -> Result<Outcome, DeviceError> {
        let batch = pending.batch();
        let run = self.sessions.finish(pending)?;
        Ok(self.outcome(run, batch))
    }

    /// Batches launched and not yet finished.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.sessions.in_flight()
    }
}
