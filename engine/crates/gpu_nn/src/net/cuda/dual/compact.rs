//! The compact read of a session ([`PrecisionSessions::run_compact_at`]): for each image the rows a
//! pass left at or above a floor, gathered on the card (plan 06 K3, lane E3); a batch whose FP16
//! pass flagged images fails naming them, as a full read does.

use super::{PrecisionError, PrecisionSessions, finite};
use crate::net::cuda::{CompactRead, DeviceSource, ImageRows, RowsReadSpec};
use crate::net::fp16::Precision;

/// What a compact read of a batch came to.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactOutcome {
    /// Each image's rows, in batch order.
    pub images: Vec<ImageRows>,
    /// The precision the rows were computed in, as
    /// [`Outcome::precision`](super::Outcome::precision).
    pub precision: Precision,
}

impl PrecisionSessions {
    /// Makes the compact read of `spec` available to [`Self::run_compact_at`] and
    /// [`Self::run_compact_from_device_at`].
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Cuda`] for a spec the read refuses or a failed allocation.
    pub fn with_rows_read(&mut self, spec: RowsReadSpec) -> Result<(), PrecisionError> {
        Ok(self.captured.with_rows_read(spec)?)
    }

    /// [`Self::run_at`] reading, for each image, the rows the compact read gathers instead of
    /// every row ([`CompactOutcome`]). An image with more rows than the cap is answered whole.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`]; [`PrecisionError::Cuda`] when [`Self::with_rows_read`] was not called.
    pub fn run_compact_at(
        &mut self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<CompactOutcome, PrecisionError> {
        self.check(precision, batch)?;
        self.write_suppression(batch)?;
        let read = self.captured.run_compact(batch, input)?;
        self.settle_compact(read)
    }

    /// [`Self::run_compact_at`] with the `batch` images read from `parts` on the card, as
    /// [`Self::run_from_device_at`] reads them.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device_at`]; [`PrecisionError::Cuda`] when [`Self::with_rows_read`] was
    /// not called.
    pub fn run_compact_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<CompactOutcome, PrecisionError> {
        let outcome = self.run_compact_from_device_unguarded(precision, batch, parts);
        if outcome.is_err() {
            // As `run_from_device_at`: nothing more to do than return the first error.
            let _ = self.captured.stream().synchronize();
        }
        outcome
    }

    fn run_compact_from_device_unguarded(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<CompactOutcome, PrecisionError> {
        self.check(precision, batch)?;
        self.write_suppression(batch)?;
        let read = self.captured.run_compact_from_device(batch, parts)?;
        self.settle_compact(read)
    }

    /// The kept rows of a compact replay, or the images it flagged.
    fn settle_compact(&self, read: CompactRead) -> Result<CompactOutcome, PrecisionError> {
        let CompactRead { images, flagged } = read;
        finite(
            CompactOutcome {
                images: images.into_iter().flatten().collect(),
                precision: self.shape.precision,
            },
            flagged,
        )
    }
}
