//! Running a program on input that is already on the card (card P2.4): the region slices a kernel
//! of the frame engine wrote, copied device to device into the session's input and run as
//! [`ProgramSet::run`] runs an uploaded one.

use gpu_nn::net::cuda::{DeviceSource, expect_total};

use super::{DeviceError, DeviceSession, ProgramSet, launch, resident};
use crate::SpecError;

impl ProgramSet {
    /// Runs `batch` inputs of `per_image` bytes each, read from `parts`, through the program of
    /// `key` and returns its output buffer, `[batch][rows][c]`.
    pub(crate) fn run_from_device(
        &mut self,
        key: usize,
        (batch, per_image): (usize, usize),
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        let Self {
            runner,
            residents,
            input: staged,
            max_batch,
            ..
        } = self;
        let resident = resident(residents, *max_batch, key, batch)?;
        expect_total(parts, batch * per_image)?;
        runner.copy_input_from_device(parts, staged)?;
        launch(runner, resident, batch, staged)
    }
}

impl DeviceSession {
    /// [`Self::run`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][size][size]`, already on the card) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_from_device(
        &mut self,
        size: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        if self.set.program(size).is_none() {
            return Err(SpecError::UnsupportedBucket {
                size,
                buckets: self.set.keys(),
            }
            .into());
        }
        self.set
            .run_from_device(size, (batch, 3 * size * size), parts)
    }
}
