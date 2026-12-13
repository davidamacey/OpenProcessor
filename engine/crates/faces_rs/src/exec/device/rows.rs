//! The detector's compact read on a card (plan 06 K3, lane E3): the cells of the output an anchor
//! at or above a floor lives in, instead of every cell.
//!
//! A cell of the detector's output is `[scores (anchors), boxes (4 x anchors), points (10 x
//! anchors)]`, so its anchors' scores are the first `anchors` columns: one launch of the row
//! compaction per score column gathers the cells any anchor of which is at or above the floor
//! (`gpu_nn::net::cuda::RowsRead`). The caller decodes those cells with the threshold of its own
//! pass, which it only asks for when the threshold is at or above the floor: the cells it does not
//! get hold no anchor it would keep.

use gpu_nn::net::cuda::{CompactOutcome, DeviceSource, PendingRun, RowsReadSpec, Started};
use gpu_nn::net::fp16::Precision;

use super::{DeviceError, DeviceSession};

/// What the detector's compact read gathers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactRows {
    /// Anchors per cell of the head ([`crate::scrfd::ScrfdSpec`]'s `head.anchors`).
    pub anchors: usize,
    /// A cell is kept when an anchor's score is at or above this (the manifest's
    /// `decode_score_floor`).
    pub floor: f32,
    /// The most cells read per image and score column; more reads the image whole.
    pub cap: usize,
}

impl CompactRows {
    /// What the read gathers on the card: whole cells, one key column per anchor's score.
    #[must_use]
    pub fn spec(self) -> RowsReadSpec {
        RowsReadSpec {
            width: 15 * self.anchors,
            keys: (0..self.anchors).collect(),
            floor: self.floor,
            cap: self.cap,
        }
    }
}

impl DeviceSession {
    /// This session, able to answer [`Self::run_compact_from_device_at`].
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] for a head with no anchor, a cap of 0, a NaN floor or a failed
    /// allocation.
    pub fn with_compact_rows(mut self, rows: CompactRows) -> Result<Self, DeviceError> {
        self.sessions.with_rows_read(rows.spec())?;
        self.compact = Some(rows);
        Ok(self)
    }

    /// The floor of the compact read, when [`Self::with_compact_rows`] made one.
    #[must_use]
    pub fn compact_floor(&self) -> Option<f32> {
        self.compact.map(|c| c.floor)
    }

    /// [`Self::run_from_device_at`] reading only the cells at or above the floor. An image with
    /// more of them than the cap, and one that overflowed FP16, is answered whole
    /// ([`gpu_nn::net::cuda::ImageRows::Whole`]).
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device_at`]; [`DeviceError::Session`] when [`Self::with_compact_rows`]
    /// was not called.
    pub fn run_compact_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<CompactOutcome, DeviceError> {
        Ok(self
            .sessions
            .run_compact_from_device_at(precision, batch, parts)?)
    }

    /// [`Self::run_compact_from_device_at`] split in two, as [`Self::launch_from_device_at`]:
    /// [`Self::finish_compact`] answers the batch.
    ///
    /// # Errors
    ///
    /// As [`Self::launch_from_device_at`]; [`DeviceError::Session`] when
    /// [`Self::with_compact_rows`] was not called.
    pub fn launch_compact_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Started<CompactOutcome>, DeviceError> {
        Ok(self
            .sessions
            .launch_compact_from_device_at(precision, batch, parts)?)
    }

    /// Waits for a batch of [`Self::launch_compact_from_device_at`] and answers it as
    /// [`Self::run_compact_from_device_at`] would have.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Session`] when the pass or a copy failed, an image's FP16 pass is not finite
    /// (`PrecisionError::NonFinite`), or `pending` was launched with the full read.
    pub fn finish_compact(&mut self, pending: PendingRun) -> Result<CompactOutcome, DeviceError> {
        Ok(self.sessions.finish_compact(pending)?)
    }

    /// [`Self::run_compact_from_device_at`] at the session's precision.
    ///
    /// # Errors
    ///
    /// As [`Self::run_compact_from_device_at`].
    pub fn run_compact_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<CompactOutcome, DeviceError> {
        self.run_compact_from_device_at(self.precision, batch, parts)
    }

    /// [`Self::run_at`] reading only the cells at or above the floor.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`]; [`DeviceError::Session`] when [`Self::with_compact_rows`] was not called.
    pub fn run_compact_at(
        &mut self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<CompactOutcome, DeviceError> {
        if input.len() != batch * self.per_image {
            return Err(gpu_nn::net::cuda::PrecisionError::Batch(format!(
                "{} input bytes for {batch} images of {} bytes",
                input.len(),
                self.per_image
            ))
            .into());
        }
        Ok(self.sessions.run_compact_at(precision, batch, input)?)
    }
}
