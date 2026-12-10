//! The suppression settings of a session's next run: the program's own, or the rows a call gave.
//!
//! The axis-aligned NMS kernel reads its floor, overlap threshold, class rule and row limit per image
//! from a device buffer ([`super::Runner::set_suppression`]) instead of taking them as launch
//! arguments, so one captured graph serves every setting: a graph replay reuses the kernel arguments
//! of its capture (CUDA C++ Programming Guide, "CUDA Graphs"), and the buffer's address is one of them
//! while its contents are not. A session therefore writes the buffer before every run; this type says
//! what it writes, and a run that was given nothing writes the program's defaults, never what the
//! run before it left there.

use std::sync::PoisonError;

use super::run::{CudaRunError, Runner};
use crate::net::Program;
use crate::shape::SuppressParams;

impl Runner {
    /// Writes the suppression of each image of the next pass, `rows[i]` for image `i`, on the
    /// runner's stream: the replay or eager pass queued after it reads them, a pass queued before it
    /// does not. The buffer is allocated once and never moves, so a graph captured earlier reads
    /// what is written here.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for no rows, more than [`SuppressParams::MAX_IMAGES`] or a row
    /// [`SuppressParams::check`] refuses (named, with its image); [`CudaRunError::Driver`] on a failed
    /// copy.
    pub fn set_suppression(&self, rows: &[SuppressParams]) -> Result<(), CudaRunError> {
        if rows.is_empty() || rows.len() > SuppressParams::MAX_IMAGES {
            return Err(CudaRunError::Operands(format!(
                "suppression for {} images, 1 to {} expected",
                rows.len(),
                SuppressParams::MAX_IMAGES
            )));
        }
        let mut words = Vec::with_capacity(rows.len() * SuppressParams::WORDS);
        for (image, row) in rows.iter().enumerate() {
            row.check().map_err(|why| {
                CudaRunError::Operands(format!("suppression of image {image}: {why}"))
            })?;
            words.extend(row.words());
        }
        let mut buffer = self
            .suppression
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut front = buffer.try_slice_mut(0..words.len()).ok_or_else(|| {
            CudaRunError::Operands("the suppression buffer is smaller than its rows".to_owned())
        })?;
        self.stream.memcpy_htod(&words, &mut front)?;
        Ok(())
    }
}

/// What a session's next run suppresses with.
#[derive(Debug, Clone)]
pub struct SuppressionSlot {
    defaults: Option<SuppressParams>,
    pending: Option<Vec<SuppressParams>>,
}

impl SuppressionSlot {
    /// The slot of a session that runs `program`: its defaults are the program's own
    /// ([`Program::suppression`]), none for a program with no axis-aligned suppression.
    #[must_use]
    pub fn of(program: &Program) -> Self {
        Self {
            defaults: program.suppression(),
            pending: None,
        }
    }

    /// The rows a session's device buffer holds from the moment it is built: the defaults for every
    /// image the buffer has room for, `None` for a program with no suppression. The buffer is
    /// allocated zeroed, and a zero row is a row limit of 0 (nothing kept): a replay before the first
    /// run (the bench's timed replay, the eager pass before a capture) would skip the work the model
    /// does for real.
    #[must_use]
    pub fn primer(&self) -> Option<Vec<SuppressParams>> {
        self.defaults
            .map(|defaults| vec![defaults; SuppressParams::MAX_IMAGES])
    }

    /// Writes [`Self::primer`] to `runner`'s buffer; a later run's own rows replace it.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Driver`] on a failed copy.
    pub fn prime(&self, runner: &Runner) -> Result<(), CudaRunError> {
        match self.primer() {
            Some(rows) => runner.set_suppression(&rows),
            None => Ok(()),
        }
    }

    /// Whether the program suppresses at all (so whether a run has settings to write).
    #[must_use]
    pub fn applies(&self) -> bool {
        self.defaults.is_some()
    }

    /// The program's own settings.
    #[must_use]
    pub fn defaults(&self) -> Option<SuppressParams> {
        self.defaults
    }

    /// Sets the settings of the next run, one row per image; the run after it is back on the
    /// defaults.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a program with no suppression to set, no rows, or a row
    /// [`SuppressParams::check`] refuses (named with its image).
    pub fn set(&mut self, rows: Vec<SuppressParams>) -> Result<(), CudaRunError> {
        if self.defaults.is_none() {
            return Err(CudaRunError::Operands(
                "suppression settings given to a model that has no suppression".to_owned(),
            ));
        }
        if rows.is_empty() {
            return Err(CudaRunError::Operands(
                "suppression settings for no image".to_owned(),
            ));
        }
        for (image, row) in rows.iter().enumerate() {
            row.check().map_err(|why| {
                CudaRunError::Operands(format!("suppression of image {image}: {why}"))
            })?;
        }
        self.pending = Some(rows);
        Ok(())
    }

    /// The rows of a run of `batch` images, taking what [`Self::set`] gave: `None` for a program with
    /// no suppression, else one row per image.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when the rows given are not `batch` many (they are dropped: a
    /// refused run does not leave them for the next).
    pub fn take(&mut self, batch: usize) -> Result<Option<Vec<SuppressParams>>, CudaRunError> {
        let Some(defaults) = self.defaults else {
            return Ok(None);
        };
        match self.pending.take() {
            Some(rows) if rows.len() == batch => Ok(Some(rows)),
            Some(rows) => Err(CudaRunError::Operands(format!(
                "suppression settings for {} images on a batch of {batch}",
                rows.len()
            ))),
            None => Ok(Some(vec![defaults; batch])),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Suppress;

    fn params(iou: f32, max_det: u32) -> SuppressParams {
        SuppressParams {
            rule: Suppress {
                conf: 0.25,
                iou,
                agnostic: false,
            },
            max_det,
        }
    }

    fn slot() -> SuppressionSlot {
        SuppressionSlot {
            defaults: Some(params(0.7, 300)),
            pending: None,
        }
    }

    #[test]
    fn the_buffer_is_primed_with_the_defaults_for_every_image_it_holds() {
        let rows = slot().primer().expect("a program with suppression");
        assert_eq!(rows.len(), SuppressParams::MAX_IMAGES);
        assert!(rows.iter().all(|r| *r == params(0.7, 300)));
        assert!(rows.iter().all(|r| r.max_det > 0), "never a zero row limit");
        let none = SuppressionSlot {
            defaults: None,
            pending: None,
        };
        assert_eq!(none.primer(), None);
    }

    #[test]
    fn a_run_given_nothing_gets_the_defaults_for_every_image() {
        assert_eq!(slot().take(3).unwrap(), Some(vec![params(0.7, 300); 3]));
    }

    #[test]
    fn the_rows_given_serve_one_run_and_the_next_is_back_on_the_defaults() {
        let mut s = slot();
        s.set(vec![params(0.5, 10), params(0.9, 20)]).unwrap();
        assert_eq!(
            s.take(2).unwrap(),
            Some(vec![params(0.5, 10), params(0.9, 20)])
        );
        assert_eq!(s.take(2).unwrap(), Some(vec![params(0.7, 300); 2]));
    }

    #[test]
    fn rows_for_another_batch_are_refused_and_not_kept() {
        let mut s = slot();
        s.set(vec![params(0.5, 10)]).unwrap();
        assert!(s.take(2).is_err());
        assert_eq!(s.take(2).unwrap(), Some(vec![params(0.7, 300); 2]));
    }

    #[test]
    fn out_of_bounds_values_are_refused_naming_the_image() {
        let mut s = slot();
        let Err(CudaRunError::Operands(why)) = s.set(vec![params(0.5, 10), params(1.5, 10)]) else {
            panic!("an iou of 1.5 must be refused");
        };
        assert!(why.contains("image 1") && why.contains("iou"), "{why}");
        assert!(s.set(vec![params(0.5, 0)]).is_err());
        assert!(s.set(vec![params(f32::NAN, 10)]).is_err());
    }

    #[test]
    fn a_model_with_no_suppression_refuses_settings_and_writes_nothing() {
        let mut s = SuppressionSlot {
            defaults: None,
            pending: None,
        };
        assert!(s.set(vec![params(0.5, 10)]).is_err());
        assert_eq!(s.take(2).unwrap(), None);
        assert!(!s.applies());
    }
}
