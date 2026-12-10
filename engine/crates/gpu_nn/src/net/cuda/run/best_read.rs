//! The best value of every output row, taken on the card: the read of a classifier whose host wants
//! each row's best class only (the OCR recogniser, 18,712 classes per time step). `norm_argmax_f32`
//! runs on the session's stream after the pass and only its index and value per row are copied, where
//! a full read ([`Bound::read_output`]) copies every row.
//!
//! Docs read: cudarc 0.19.10 `CudaStream::alloc_zeros` and `CudaStream::clone_dtoh`; the
//! `norm_argmax_f32` contract in `kernels::norm`.

use super::{Bound, CudaRunError, Runner};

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
}
