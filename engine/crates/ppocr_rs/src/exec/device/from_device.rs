//! [`DeviceSession::run`] on crops that are already on the card (card P2.4): the region slices a
//! kernel of the frame engine wrote, copied device to device into the session's input.

use gpu_nn::net::cuda::{Bound, DeviceSource, expect_total};

use super::{DeviceError, DeviceSession};
use crate::buckets::Shape;

impl DeviceSession {
    /// [`Self::run`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][h][w]`) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`DeviceError::Cuda`].
    pub fn run_from_device(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        self.run_with(
            shape,
            batch,
            |runner, staged| {
                expect_total(parts, batch * shape.input_bytes())?;
                Ok(runner.copy_input_from_device(parts, staged)?)
            },
            Bound::read_output,
        )
    }

    /// The recogniser on `batch` images read from `parts`, answering each time step's best class
    /// and its probability (`[batch][steps]` each) instead of the probabilities: the arg-max runs on
    /// the card ([`Bound::read_best`]), so a batch copies back two words per step where the rows are
    /// thousands of classes (16 lines of width 2048 at 18,712 columns: about 0.1 MB against
    /// 306 MB). The probabilities stay readable through [`Self::run`] and
    /// [`Self::run_from_device`], the parity tools' read.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device`]; [`DeviceError::Spec`] for a detector session.
    pub fn best_classes_from_device(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<(Vec<u32>, Vec<f32>), DeviceError> {
        let columns = self.class_columns()?;
        self.run_with(
            shape,
            batch,
            |runner, staged| {
                expect_total(parts, batch * shape.input_bytes())?;
                Ok(runner.copy_input_from_device(parts, staged)?)
            },
            |bound, runner| bound.read_best(runner, columns),
        )
    }
}
