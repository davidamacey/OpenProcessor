//! The best value of every output row, taken on the card: the read of a classifier whose host wants
//! each row's best class only (the OCR recogniser, 18,712 classes per time step). The arg-max
//! (`kernels::norm::Norm::argmax`, `norm_argmax_f32` at that row length) runs on the session's
//! stream after the pass and only its index and value per row are copied, where a full read
//! ([`Bound::read_output`]) copies every row.
//!
//! A session that takes this read for every pass keeps its buffers ([`BestBuffers`]): the indices,
//! the values and, with the guard, the flags are queued into one pinned block behind the arg-max and
//! waited for once (`Bound::read_best_into`).
//!
//! Docs read: cudarc 0.19.10 `CudaStream::alloc_zeros` and `CudaStream::clone_dtoh`; the
//! `norm_argmax_f32` contract in `kernels::norm`.

use std::sync::Arc;

use cudakit::cudarc::driver::{CudaSlice, CudaStream, CudaViewMut};
use gpu_runtime::TransferSink;

use super::{Bound, CudaRunError, Readback, Runner, wait_for_card};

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

/// The buffers of a session's best-class read, or of several sessions that run one after another on
/// one stream: allocated by the first read, and again only by one of more rows.
pub(in crate::net::cuda) struct BestBuffers {
    held: Option<Held>,
    sink: Arc<dyn TransferSink>,
}

/// Room for one index and one value per row on the card, and for both and the flags on the host.
struct Held {
    index: CudaSlice<u32>,
    value: CudaSlice<f32>,
    block: Readback,
}

impl BestBuffers {
    /// No buffer yet; the block's copies will be reported to `sink`.
    pub(in crate::net::cuda) fn new(sink: Arc<dyn TransferSink>) -> Self {
        Self { held: None, sink }
    }

    /// The buffers, holding at least `rows` rows and `flags` flag words.
    fn holding(
        &mut self,
        stream: &Arc<CudaStream>,
        (rows, flags): (usize, usize),
    ) -> Result<&mut Held, CudaRunError> {
        let bytes = 4 * (2 * rows + flags);
        let kept = self
            .held
            .take()
            .filter(|held| held.index.len() >= rows && held.block.bytes() >= bytes);
        let held = match kept {
            Some(held) => held,
            None => Held {
                index: stream.alloc_zeros::<u32>(rows)?,
                value: stream.alloc_zeros::<f32>(rows)?,
                block: Readback::new(stream, bytes, Arc::clone(&self.sink))?,
            },
        };
        Ok(self.held.insert(held))
    }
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
        let rows = self.rows_of(d)?;
        let mut index = runner.stream.alloc_zeros::<u32>(rows)?;
        let mut value = runner.stream.alloc_zeros::<f32>(rows)?;
        self.queue_argmax(
            runner,
            d,
            (&mut index.as_view_mut(), &mut value.as_view_mut()),
        )?;
        Ok((
            runner.stream.clone_dtoh(&index)?,
            runner.stream.clone_dtoh(&value)?,
        ))
    }

    /// [`Self::read_best`] through `buffers`, with one wait, and with the non-finite guard's `flags`
    /// when the session has it (one word per image of the session's largest batch, zeroed and set
    /// on this stream by the pass, so they are final when the copies behind it are). The flagged
    /// images' rows are not an answer.
    ///
    /// # Errors
    ///
    /// As [`Self::read_best`].
    pub(in crate::net::cuda) fn read_best_into(
        &self,
        runner: &Runner,
        d: usize,
        buffers: &mut BestBuffers,
        flags: Option<&CudaSlice<u32>>,
    ) -> Result<BestRead, CudaRunError> {
        let rows = self.rows_of(d)?;
        // Every session that shares the buffers keeps its output in this arena, so no pass of any
        // of them has more rows than the arena holds.
        let most = self.arena.bytes() / (4 * d);
        let flag_words = flags.map_or(0, CudaSlice::len);
        let Held {
            index,
            value,
            block,
        } = buffers.holding(&runner.stream, (rows.max(most), flag_words))?;
        self.queue_argmax(
            runner,
            d,
            (&mut index.slice_mut(..rows), &mut value.slice_mut(..rows)),
        )?;
        let layout = block.queue_kept(
            &runner.stream,
            flags,
            &[index.slice(..rows)],
            &[value.slice(..rows)],
        )?;
        wait_for_card(block.sink().as_ref(), runner.stream.as_ref())?;
        let kept = block.take_kept(&layout)?;
        Ok(BestRead {
            index: kept.counts.into_iter().next().unwrap_or_default(),
            value: kept.lists.into_iter().next().unwrap_or_default(),
            flagged: kept.flagged,
        })
    }

    /// The rows of `d` values the output holds.
    fn rows_of(&self, d: usize) -> Result<usize, CudaRunError> {
        if self.flag.is_some() {
            return Err(CudaRunError::Operands(
                "a plan with casts reads its flags with its rows".to_owned(),
            ));
        }
        let len = self.plan.output.len;
        if d == 0 || !len.is_multiple_of(d) {
            return Err(CudaRunError::Operands(format!(
                "an output of {len} values is not rows of {d}"
            )));
        }
        Ok(len / d)
    }

    /// Queues the arg-max of every row of `d` output values behind the pass.
    fn queue_argmax(
        &self,
        runner: &Runner,
        d: usize,
        (index, value): (&mut CudaViewMut<'_, u32>, &mut CudaViewMut<'_, f32>),
    ) -> Result<(), CudaRunError> {
        let out = self.plan.output;
        let view = self
            .arena
            .f32_view(out.byte, out.len)
            .ok_or_else(|| CudaRunError::Operands("the output is outside the arena".into()))?;
        runner
            .norm
            .argmax::<f32>(&runner.stream, &view, d, index, value)?;
        Ok(())
    }
}
