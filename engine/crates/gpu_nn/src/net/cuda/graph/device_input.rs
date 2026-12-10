//! [`CapturedSession::run_from_device`]: the replay of [`CapturedSession::run`] with its input
//! read from device memory another stage wrote (card P2.4), copied device to device on the
//! session's stream before the graph of the batch is launched.

use super::{CapturedSession, CompactRead, CudaRunError, Read};
use crate::net::cuda::{DeviceSource, expect_total};

impl CapturedSession {
    /// Copies `parts` (together `batch` images of the program's input) into the session's input,
    /// replays the graph of `batch` and returns the output rows and the overflowed images.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for or parts of the wrong
    /// total size; the driver's error for a failed copy, replay or read.
    pub fn run_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Read, CudaRunError> {
        expect_total(parts, self.input_bytes(batch)?)?;
        self.runner.copy_input_from_device(parts, &mut self.input)?;
        self.replay(batch)
    }

    /// [`Self::run_from_device`] reading the rows the compact read gathers instead of every row.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device`]; [`CudaRunError::Operands`] when [`Self::with_rows_read`] was
    /// not called.
    pub fn run_compact_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<CompactRead, CudaRunError> {
        expect_total(parts, self.input_bytes(batch)?)?;
        self.runner.copy_input_from_device(parts, &mut self.input)?;
        self.replay_compact(batch)
    }

    /// Copies `parts` into the session's input without running it (the images an FP32 run on an
    /// FP16 session reads).
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device`], less the replay.
    pub fn stage_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<(), CudaRunError> {
        expect_total(parts, self.input_bytes(batch)?)?;
        self.runner.copy_input_from_device(parts, &mut self.input)
    }
}
