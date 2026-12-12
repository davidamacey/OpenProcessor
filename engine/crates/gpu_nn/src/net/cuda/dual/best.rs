//! The best-class read of a session ([`PrecisionSessions::best_from_device_at`]): the read of a
//! classifier whose host wants each row's best class and its value only (the OCR recogniser), on
//! the captured graph of an FP32 session.

use super::{PrecisionError, PrecisionSessions};
use crate::net::cuda::DeviceSource;
use crate::net::fp16::Precision;

impl PrecisionSessions {
    /// Copies the `batch` images of `parts` (planar `uint8`) into the session, replays the graph of
    /// `batch` and returns, for every row of `columns` output values, the lowest index of its
    /// maximum and that value ([`Bound::read_best`](crate::net::cuda::Bound::read_best)): two words
    /// per row come back, never the rows.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Batch`] for an empty or too large batch or an FP16 session, whose casts
    /// flag overflowed images that only a read of the rows reports; [`PrecisionError::Cuda`] for
    /// parts of another total size, an output that is not whole rows of `columns`, or a failed copy,
    /// replay or read. After an error the call does not return before the session's stream is idle,
    /// as [`Self::run_from_device_at`].
    pub fn best_from_device_at(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
        columns: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), PrecisionError> {
        let best = self.best_unguarded(batch, parts, columns);
        if best.is_err() {
            // A failed wait leaves nothing more to do than return the first error.
            let _ = self.captured.stream().synchronize();
        }
        best
    }

    fn best_unguarded(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
        columns: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), PrecisionError> {
        self.check(Precision::Fp32, batch)?;
        if self.has_fp16() {
            return Err(PrecisionError::Batch(
                "a best-class read is an FP32 session's: an FP16 pass reports its overflow with its rows"
                    .into(),
            ));
        }
        self.captured.stage_from_device(batch, parts)?;
        Ok(self
            .captured
            .replay_with(batch, |bound, runner| bound.read_best(runner, columns))?)
    }
}
