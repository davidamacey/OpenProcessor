//! The best value of every output row, taken on the card: the read of a classifier whose host wants
//! each row's best class only (the OCR recogniser, 18,712 classes per time step). `norm_argmax_f32`
//! runs on the session's stream after the pass and only its index and value per row are copied, where
//! a full read ([`Bound::read_output`]) copies every row.
//!
//! A session with the guard reads the images it flagged after the arg-max (`Bound::read_best_flagged`).
//!
//! Docs read: cudarc 0.19.10 `CudaStream::alloc_zeros` and `CudaStream::clone_dtoh`; the
//! `norm_argmax_f32` contract in `kernels::norm`.

use cudakit::cudarc::driver::CudaSlice;

use super::{Bound, CudaRunError, Runner};

/// What a best-class read answered: each row's best index and value, and the images a guarded
/// session flagged (a NaN or an infinity in a trunk output): their rows are not an answer.
#[derive(Debug, Clone, PartialEq)]
pub struct BestRead {
    /// The lowest index of each row's maximum, `[batch][rows]`.
    pub index: Vec<u32>,
    /// Each row's maximum, `[batch][rows]`.
    pub value: Vec<f32>,
    /// The images (by position in the batch) whose trunk outputs held a non-finite value. Empty
    /// without the guard.
    pub flagged: Vec<usize>,
}

impl Bound {
    /// Waits for the queued pass and returns, for every row of `d` output values, the lowest index
    /// of its maximum and that value (`norm_argmax_f32`, a row with nothing comparable answering
    /// `(u32::MAX, -inf)`). The arg-max runs on the card after the pass, so only two words per row
    /// are copied back, never the rows: the read of a classifier whose host wants each row's best
    /// class only (the OCR recogniser). [`Self::read_output`] stays the read of the whole buffer.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a plan with casts (its flags are read by [`Self::read`]) or an
    /// output that is not whole rows of `d`; [`CudaRunError::Driver`] when the arg-max, the copy or
    /// the pass failed.
    pub fn read_best(
        &self,
        runner: &Runner,
        d: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), CudaRunError> {
        if self.flag.is_some() {
            return Err(CudaRunError::Operands(
                "a plan with casts reads its flags with its rows".to_owned(),
            ));
        }
        let out = self.plan.output;
        if d == 0 || !out.len.is_multiple_of(d) {
            return Err(CudaRunError::Operands(format!(
                "an output of {} values is not rows of {d}",
                out.len
            )));
        }
        let rows = out.len / d;
        let view = self
            .arena
            .f32_view(out.byte, out.len)
            .ok_or_else(|| CudaRunError::Operands("the output is outside the arena".into()))?;
        let mut index = runner.stream.alloc_zeros::<u32>(rows)?;
        let mut value = runner.stream.alloc_zeros::<f32>(rows)?;
        runner.norm.argmax::<f32>(
            &runner.stream,
            &view,
            d,
            &mut index.as_view_mut(),
            &mut value.as_view_mut(),
        )?;
        Ok((
            runner.stream.clone_dtoh(&index)?,
            runner.stream.clone_dtoh(&value)?,
        ))
    }

    /// [`Self::read_best`] for a session with the non-finite guard: the guard's `flags` (one word
    /// per image of the session's largest batch, zeroed and set on this stream by the pass) come
    /// down after the arg-max, which waited for the pass, so they are final. The flagged images'
    /// rows are not an answer.
    ///
    /// # Errors
    ///
    /// As [`Self::read_best`]; [`CudaRunError::Driver`] when the copy of the flags failed.
    pub(in crate::net::cuda) fn read_best_flagged(
        &self,
        runner: &Runner,
        d: usize,
        flags: &CudaSlice<u32>,
    ) -> Result<BestRead, CudaRunError> {
        let (index, value) = self.read_best(runner, d)?;
        let flagged = runner
            .stream
            .clone_dtoh(flags)?
            .iter()
            .enumerate()
            .filter(|(_, word)| **word != 0)
            .map(|(image, _)| image)
            .collect();
        Ok(BestRead {
            index,
            value,
            flagged,
        })
    }
}
