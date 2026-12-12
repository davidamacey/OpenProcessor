//! A session's run split in two (plan 16 V4, plan 06a F2): [`PrecisionSessions::launch_from_device_at`]
//! writes the batch's suppression rows, queues its input copies, its graph and the copy of its
//! answer ([`CapturedSession::launch_from_device`](crate::net::cuda::CapturedSession::launch_from_device))
//! and returns; [`PrecisionSessions::finish`] waits for that batch's own pinned block and answers
//! what [`PrecisionSessions::run_from_device_at`] would have, so the caller can launch the next
//! batch in between.
//!
//! The suppression rows are written on the session's stream before the input copies, so they are
//! ordered behind the graph of the batch before (whose kernels read the same buffer) and ahead of
//! this batch's graph (CUDA C++ Programming Guide 13.x, "Streams"; see the launch module of
//! `graph`). The FP32 rerun of the images whose FP16 pass overflowed runs at the finish, behind the
//! next batch already queued: it copies the batch's input again from the calls' slots, since the
//! next batch's copy has replaced the session's input, and it reads through the batch's own block.
//! A batch that asks for FP32 on an FP16 session, or a session read by a pageable copy, is run to
//! its answer at the launch ([`Started::Done`]).

use super::{CompactOutcome, Outcome, PrecisionError, PrecisionSessions, overflow_on_fp32};
use crate::net::cuda::{CompactRead, DeviceSource, Launched, Read};
use crate::net::fp16::Precision;
use crate::shape::SuppressParams;

/// What launching a batch came to.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "the queued batch is the common answer of a launch; boxing it would allocate per launch"
)]
pub enum Started<T> {
    /// The batch was run to its answer at the launch.
    Done(T),
    /// The batch is queued on the card; [`PrecisionSessions::finish`] (or
    /// [`PrecisionSessions::finish_compact`]) answers it.
    Queued(PendingRun),
}

/// A batch a session launched and has not answered.
#[derive(Debug)]
pub struct PendingRun {
    launched: Launched,
    suppression: Option<Vec<SuppressParams>>,
    compact: bool,
}

impl PendingRun {
    /// The images of the batch.
    #[must_use]
    pub fn batch(&self) -> usize {
        self.launched.batch()
    }

    /// Whether the batch's copies out have completed on the card, asked without waiting.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.launched.is_complete()
    }
}

impl PrecisionSessions {
    /// [`Self::run_from_device_at`] split in two: the batch is queued on the session's stream and
    /// [`Self::finish`] answers it.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device_at`]; [`PrecisionError::Cuda`] when the session already holds
    /// [`gpu_runtime::MAX_IN_FLIGHT`] launched batches.
    pub fn launch_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Started<Outcome>, PrecisionError> {
        if !self.queues(precision) {
            return self
                .run_from_device_at(precision, batch, parts)
                .map(Started::Done);
        }
        self.launch(batch, parts, false)
    }

    /// [`Self::run_compact_from_device_at`] split in two; [`Self::finish_compact`] answers it.
    ///
    /// # Errors
    ///
    /// As [`Self::launch_from_device_at`]; [`PrecisionError::Cuda`] when [`Self::with_rows_read`]
    /// was not called.
    pub fn launch_compact_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Started<CompactOutcome>, PrecisionError> {
        if !self.queues(precision) {
            return self
                .run_compact_from_device_at(precision, batch, parts)
                .map(Started::Done);
        }
        self.launch(batch, parts, true)
    }

    /// Whether a batch at `precision` is queued rather than run at the launch.
    fn queues(&self, precision: Precision) -> bool {
        !self.runs_fp32_eagerly(precision) && self.captured.can_launch()
    }

    fn launch<T>(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
        compact: bool,
    ) -> Result<Started<T>, PrecisionError> {
        self.check(self.shape.precision, batch)?;
        let suppression = self.write_suppression(batch)?;
        let launched = if compact {
            self.captured.launch_compact_from_device(batch, parts)
        } else {
            self.captured.launch_from_device(batch, parts)
        }?;
        Ok(Started::Queued(PendingRun {
            launched,
            suppression,
            compact,
        }))
    }

    /// Waits for a batch of [`Self::launch_from_device_at`] and answers it, rerunning in FP32 the
    /// images whose FP16 pass overflowed.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Batch`] for a batch launched with the compact read; [`PrecisionError::Cuda`]
    /// when the pass, the copy or the rerun failed. The batch is ended either way, after the
    /// session's stream is idle when it failed.
    pub fn finish(&mut self, pending: PendingRun) -> Result<Outcome, PrecisionError> {
        let PendingRun {
            mut launched,
            suppression,
            compact,
        } = pending;
        let outcome = if compact {
            Err(PrecisionError::Batch(
                "a full answer asked of a batch launched with the compact read".into(),
            ))
        } else {
            self.finish_full(&mut launched, suppression.as_deref())
        };
        self.land(launched, outcome.is_err());
        outcome
    }

    /// [`Self::finish`] for a batch of [`Self::launch_compact_from_device_at`].
    ///
    /// # Errors
    ///
    /// As [`Self::finish`], for a batch launched with the full read.
    pub fn finish_compact(
        &mut self,
        pending: PendingRun,
    ) -> Result<CompactOutcome, PrecisionError> {
        let PendingRun {
            mut launched,
            suppression,
            compact,
        } = pending;
        let outcome = if compact {
            self.finish_kept(&mut launched, suppression.as_deref())
        } else {
            Err(PrecisionError::Batch(
                "a compact answer asked of a batch launched with the full read".into(),
            ))
        };
        self.land(launched, outcome.is_err());
        outcome
    }

    /// Ends `launched`; after a failure, once nothing queued can still use its slots or block.
    fn land(&mut self, launched: Launched, failed: bool) {
        if failed {
            // A failed wait leaves nothing more to do than return the first error.
            let _ = self.captured.stream().synchronize();
        }
        self.captured.land(launched);
    }

    fn finish_full(
        &mut self,
        launched: &mut Launched,
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Outcome, PrecisionError> {
        let batch = launched.batch();
        let Read { mut rows, flagged } = self.captured.wait_read(launched)?;
        if flagged.is_empty() {
            return Ok(Outcome {
                rows,
                precision: self.shape.precision,
                fell_back: false,
                reran: 0,
            });
        }
        let rerun = self.rerun.as_mut().ok_or_else(overflow_on_fp32)?;
        self.captured.restage(launched)?;
        rerun.fill(
            self.captured.rerun_parts_of(launched)?,
            (&flagged, suppression),
            &mut rows,
        )?;
        Ok(self.reran(batch, rows, flagged.len()))
    }

    fn finish_kept(
        &mut self,
        launched: &mut Launched,
        suppression: Option<&[SuppressParams]>,
    ) -> Result<CompactOutcome, PrecisionError> {
        let batch = launched.batch();
        let CompactRead { images, flagged } = self.captured.wait_compact(launched, suppression)?;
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
        let rerun = self.rerun.as_mut().ok_or_else(overflow_on_fp32)?;
        self.captured.restage(launched)?;
        rerun.fill(
            self.captured.rerun_parts_of(launched)?,
            (&flagged, suppression),
            &mut rows,
        )?;
        Ok(self.spliced(batch, images, &flagged, &rows))
    }

    /// Batches launched on the session and not yet finished.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.captured.in_flight()
    }
}
