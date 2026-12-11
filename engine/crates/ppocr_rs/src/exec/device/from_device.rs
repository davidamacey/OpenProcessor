//! [`DeviceSession::run`] on crops that are already on the card (card P2.4): the region slices a
//! kernel of the frame engine wrote, copied device to device into the session's input.

use gpu_nn::net::cuda::{Bound, DeviceSource, Outcome, expect_total};

use gpu_nn::net::fp16::Precision;

use super::fp16::Fp16Session;
use super::fp32::Fp32Session;
use super::{DeviceError, DeviceSession, Path};
use crate::buckets::Shape;
use crate::decode::best_classes;

impl DeviceSession {
    /// [`Self::run`] with the `batch` images read from `parts` (planar `uint8`,
    /// `[batch][3][h][w]`) instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`DeviceError::Cuda`] or
    /// [`DeviceError::Session`]. After an FP16 error the call does not return before the session's
    /// stream is idle, so the producer may reuse the slot.
    pub fn run_from_device(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_from_device_at(shape, batch, parts)?.rows)
    }

    /// [`Self::run_from_device`] with what the pass came to: the precision the rows were computed
    /// in, whether an FP16 pass overflowed and how many images were rerun in FP32, so the engine
    /// can count them. An FP32 session never falls back.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device`].
    pub fn run_from_device_at(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        match &mut self.path {
            Path::Fp32(s) => Ok(Outcome {
                rows: s.run_from_device(shape, batch, parts)?,
                precision: Precision::Fp32,
                fell_back: false,
                reran: 0,
            }),
            Path::Fp16(s) => s.run_from_device(shape, batch, parts),
        }
    }

    /// The recogniser on `batch` images read from `parts`, answering each time step's best class
    /// and its probability (`[batch][steps]` each) instead of the probabilities. At FP32 the
    /// arg-max runs on the card ([`Bound::read_best`]), so a batch copies back two words per step
    /// where the rows are thousands of classes (16 lines of width 2048 at 18,712 columns: about
    /// 0.1 MB against 306 MB). At FP16 the rows are read back and the host takes the first maximum
    /// of each: the same answer, without the saving, until the captured FP16 graphs carry the
    /// arg-max (owed). The probabilities stay readable through [`Self::run`] and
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
        let best = self.best_classes_from_device_at(shape, batch, parts)?;
        Ok((best.classes, best.scores))
    }

    /// [`Self::best_classes_from_device`] with what the pass came to ([`Self::run_from_device_at`]).
    ///
    /// # Errors
    ///
    /// As [`Self::best_classes_from_device`].
    pub fn best_classes_from_device_at(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<BestOutcome, DeviceError> {
        match &mut self.path {
            Path::Fp32(s) => {
                let (classes, scores) = s.best_classes_from_device(shape, batch, parts)?;
                Ok(BestOutcome {
                    classes,
                    scores,
                    fell_back: false,
                    reran: 0,
                })
            }
            Path::Fp16(s) => s.best_classes_from_device(shape, batch, parts),
        }
    }
}

/// The best class of each time step and its probability, with what the pass came to.
#[derive(Debug, Clone, PartialEq)]
pub struct BestOutcome {
    /// The arg-max class of each step, `[batch][steps]`.
    pub classes: Vec<u32>,
    /// Its probability, `[batch][steps]`.
    pub scores: Vec<f32>,
    /// Whether an FP16 pass overflowed and its images were rerun in FP32.
    pub fell_back: bool,
    /// How many images were rerun.
    pub reran: usize,
}

impl Fp32Session {
    pub(super) fn run_from_device(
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

    pub(super) fn best_classes_from_device(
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

impl Fp16Session {
    pub(super) fn run_from_device(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        Ok(self
            .sessions(shape)?
            .run_from_device_at(Precision::Fp16, batch, parts)?)
    }

    pub(super) fn best_classes_from_device(
        &mut self,
        shape: Shape,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<BestOutcome, DeviceError> {
        let spec = self.recogniser()?;
        let columns = (spec.classes, spec.padded_classes());
        let Outcome {
            rows,
            fell_back,
            reran,
            ..
        } = self.run_from_device(shape, batch, parts)?;
        let (classes, scores) = best_classes(&rows, columns);
        Ok(BestOutcome {
            classes,
            scores,
            fell_back,
            reran,
        })
    }
}
