//! The compact read of a session ([`PrecisionSessions::run_compact_at`]): for each image the rows a
//! pass left at or above a floor, gathered on the card (plan 06 K3, lane E3), with the FP16
//! overflow rerun and the FP32 request of an FP16 session answered whole as they are for a full
//! read.

use super::{Outcome, PrecisionError, PrecisionSessions};
use crate::net::cuda::{CompactRead, DeviceSource, ImageRows, RowsReadSpec};
use crate::net::fp16::Precision;
use crate::shape::SuppressParams;

/// What a compact read of a batch came to.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactOutcome {
    /// Each image's rows, in batch order.
    pub images: Vec<ImageRows>,
    /// The precision the rows were computed in, as [`Outcome::precision`].
    pub precision: Precision,
    /// Whether an FP16 pass overflowed for at least one image, which was rerun in FP32.
    pub fell_back: bool,
    /// How many images were rerun in FP32.
    pub reran: usize,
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
    /// every row ([`CompactOutcome`]). An image with more rows than the cap, one rerun in FP32 and
    /// every image of an FP32 request on an FP16 session are answered whole.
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
        let suppression = self.write_suppression(batch)?;
        if self.runs_fp32_eagerly(precision) {
            let expected = self.captured.input_bytes(batch)?;
            if input.len() != expected {
                return Err(PrecisionError::Batch(format!(
                    "{} input bytes for a batch of {batch}, {expected} expected",
                    input.len()
                )));
            }
            self.captured.stage(input)?;
            let outcome = self.all_in_fp32(batch, suppression.as_deref())?;
            return self.whole(batch, outcome);
        }
        let read = self.captured.run_compact(batch, input)?;
        self.settle_compact(batch, read, suppression.as_deref())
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
        let suppression = self.write_suppression(batch)?;
        if self.runs_fp32_eagerly(precision) {
            self.captured.stage_from_device(batch, parts)?;
            let outcome = self.all_in_fp32(batch, suppression.as_deref())?;
            return self.whole(batch, outcome);
        }
        let read = self.captured.run_compact_from_device(batch, parts)?;
        self.settle_compact(batch, read, suppression.as_deref())
    }

    /// A full read as the compact one's answer: every image whole.
    fn whole(&self, batch: usize, outcome: Outcome) -> Result<CompactOutcome, PrecisionError> {
        let per_image = self.captured.output_len(batch)? / batch;
        Ok(CompactOutcome {
            images: outcome
                .rows
                .chunks(per_image)
                .map(|rows| ImageRows::Whole(rows.to_vec()))
                .collect(),
            precision: outcome.precision,
            fell_back: outcome.fell_back,
            reran: outcome.reran,
        })
    }

    /// Reruns the flagged images of a compact replay in FP32 and answers them whole.
    fn settle_compact(
        &mut self,
        batch: usize,
        read: CompactRead,
        suppression: Option<&[SuppressParams]>,
    ) -> Result<CompactOutcome, PrecisionError> {
        let CompactRead { images, flagged } = read;
        if flagged.is_empty() {
            return Ok(CompactOutcome {
                images: images.into_iter().flatten().collect(),
                precision: self.shape.precision,
                fell_back: false,
                reran: 0,
            });
        }
        let per_image = self.captured.output_len(batch)? / batch;
        // The rerun writes the flagged images' rows into a batch-sized buffer: a rare path.
        let mut rows = vec![0.0; per_image * batch];
        let rerun = self.rerun.as_mut().ok_or_else(super::overflow_on_fp32)?;
        rerun.fill(
            self.captured.rerun_parts()?,
            (&flagged, suppression),
            &mut rows,
        )?;
        Ok(self.spliced(batch, images, &flagged, &rows))
    }

    /// The compact answer of a batch whose `flagged` images were rerun in FP32 into `rows`: those
    /// images whole, the others as the compact read kept them.
    pub(super) fn spliced(
        &self,
        batch: usize,
        images: Vec<Option<ImageRows>>,
        flagged: &[usize],
        rows: &[f32],
    ) -> CompactOutcome {
        let per_image = rows.len() / batch.max(1);
        let images = images
            .into_iter()
            .enumerate()
            .map(|(image, kept)| {
                kept.unwrap_or_else(|| {
                    ImageRows::Whole(rows[image * per_image..(image + 1) * per_image].to_vec())
                })
            })
            .collect();
        CompactOutcome {
            images,
            precision: if flagged.len() == batch {
                Precision::Fp32
            } else {
                self.shape.precision
            },
            fell_back: true,
            reran: flagged.len(),
        }
    }
}
