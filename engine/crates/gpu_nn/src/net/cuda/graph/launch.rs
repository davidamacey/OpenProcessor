//! A replay split in two (plan 16 V4, plan 06a F2): [`CapturedSession::launch_from_device`] queues
//! the input copies, the graph and the copies of the answer into a pinned block and returns a
//! [`Launched`] batch; the session's next batch can be queued behind it before the host waits for
//! the first one ([`CapturedSession::wait_read`], [`CapturedSession::wait_compact`]).
//!
//! **What keeps the session's fixed buffers safe.** Every command of a session (the input copies,
//! the graph, the suppression rows, the compact gathers, the copies out, the FP32 rerun) is queued
//! on the session's one stream, and the commands of a stream run in the order they were issued,
//! each after the one before has completed (CUDA C++ Programming Guide 13.x, "Streams"; a graph
//! launched into a stream runs as one unit of that order, "CUDA Graphs", `cuGraphLaunch`: "each
//! launch is ordered behind both any previous work in the stream and any previous launches of the
//! graph"). So the next batch's copy into the session's input, its suppression rows and its replay
//! into the arena start only once the batch before has been copied out of the arena. A pageable
//! write (`cuMemcpyHtoDAsync` from a host `Vec`, the suppression rows) is staged by the driver
//! before the call returns and then ordered on the stream like any other copy (CUDA Driver API 13.x,
//! "API synchronization behavior", asynchronous transfers from pageable memory), so no event is
//! needed for it.
//!
//! **What the host waits for.** Each batch in flight owns one of the session's pinned blocks and
//! that block's own event, recorded behind its copies (CUDA C++ Programming Guide 13.x, "Events");
//! the wait is `cuEventSynchronize` on that event, which does not wait for the batch queued after
//! it. A session holds at most [`MAX_IN_FLIGHT`] blocks: the first is made at load, the second
//! when a batch is launched while the first is out, then both are kept; no call allocates. Blocks
//! come from the free list of [`Readback`].
//!
//! **What a late read needs.** By the time a batch is waited for, the batch after it may already
//! have overwritten the session's input and the arena. A batch whose FP16 pass overflowed, or
//! whose compact read found an image above its cap, therefore copies its own input again from the
//! calls' slots ([`CapturedSession::restage`]); the slots are still the calls', because the read
//! of them is reported to each part's [`Consumed`] only when the batch lands
//! ([`CapturedSession::land`]): the event after the launch's copies, or after the copy again.
//!
//! Docs read: CUDA C++ Programming Guide 13.x, "Streams", "Events", "CUDA Graphs"; CUDA Driver API
//! 13.x, "Event Management" (`cuEventRecord`, `cuEventSynchronize`, `cuEventQuery`,
//! `CU_EVENT_BLOCKING_SYNC`), "API synchronization behavior"; cudakit 0.3.0 `Graph::launch`
//! ("replays record no cudarc events, so until a queued replay has finished its buffers must stay
//! allocated and be used only on this GPU's stream"); cudakit-cudarc 0.19.10
//! `CudaContext::new_event`, `CudaEvent::{record, synchronize, try_is_complete}`,
//! `CudaContext::alloc_pinned_with_flags`.

use std::sync::Arc;

use cudakit::cudarc::driver::sys::CUevent_flags;
use cudakit::cudarc::driver::{CudaEvent, CudaStream};
use gpu_runtime::{MAX_IN_FLIGHT, TransferSink};

use super::{CapturedSession, ReadMode};
use crate::net::cuda::run::{KeptLayout, ReadLayout};
use crate::net::cuda::{
    CompactRead, Completion, Consumed, CudaRunError, DeviceInput, DeviceSource, Read, Readback,
    Runner, expect_total,
};
use crate::shape::SuppressParams;

/// A pinned block and the event recorded behind the copies into it.
pub(super) struct Block {
    readback: Readback,
    done: CudaEvent,
}

impl Block {
    fn new(readback: Readback, stream: &CudaStream) -> Result<Self, CudaRunError> {
        let done = stream
            .context()
            .new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))?;
        Ok(Self { readback, done })
    }
}

/// The pinned blocks of a session: those no launched batch holds, and how many are out.
pub(super) struct Blocks {
    free: Vec<Block>,
    out: usize,
    bytes: usize,
    sink: Arc<dyn TransferSink>,
}

impl Blocks {
    /// The pool of a session whose first block is `first`.
    pub(super) fn new(first: Readback, stream: &CudaStream) -> Result<Self, CudaRunError> {
        let (bytes, sink) = (first.bytes(), Arc::clone(first.sink()));
        Ok(Self {
            free: vec![Block::new(first, stream)?],
            out: 0,
            bytes,
            sink,
        })
    }

    /// The bytes each block holds.
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    /// A block no launched batch holds, for a read waited for at once: a free one, else a new
    /// one while fewer than [`MAX_IN_FLIGHT`] blocks exist.
    pub(super) fn idle(&mut self, stream: &CudaStream) -> Result<&mut Readback, CudaRunError> {
        self.ensure_free(stream)?;
        self.free
            .last_mut()
            .map(|b| &mut b.readback)
            .ok_or_else(|| CudaRunError::Operands("a session with no free pinned block".into()))
    }

    /// A block for a batch about to be launched, as [`Self::idle`] finds one.
    fn take(&mut self, stream: &CudaStream) -> Result<Block, CudaRunError> {
        self.ensure_free(stream)?;
        let block = self
            .free
            .pop()
            .ok_or_else(|| CudaRunError::Operands("a session with no free pinned block".into()))?;
        self.out += 1;
        Ok(block)
    }

    /// Makes one block free, allocating the session's second when every block is out and fewer
    /// than [`MAX_IN_FLIGHT`] are; at most one allocation in a session's life.
    fn ensure_free(&mut self, stream: &CudaStream) -> Result<(), CudaRunError> {
        if !self.free.is_empty() {
            return Ok(());
        }
        if self.out >= MAX_IN_FLIGHT {
            return Err(CudaRunError::Operands(format!(
                "every pinned block of the session is held by one of {} launched batches",
                self.out
            )));
        }
        let readback = Readback::new(stream, self.bytes, Arc::clone(&self.sink))?;
        self.free.push(Block::new(readback, stream)?);
        Ok(())
    }

    fn give_back(&mut self, block: Block) {
        self.out = self.out.saturating_sub(1);
        self.free.push(block);
    }

    /// Launched batches holding a block.
    pub(super) fn out(&self) -> usize {
        self.out
    }
}

/// Where a launched batch's answer lies in its block.
#[derive(Debug)]
enum Queued {
    Full(ReadLayout),
    Compact(KeptLayout),
}

/// A batch queued on the session and not yet waited for. It owns its pinned block until
/// [`CapturedSession::land`] gives the block back; dropped without landing, it waits for its own
/// copies first, so the block and the calls' slots are never released under queued work.
pub struct Launched {
    block: Option<Block>,
    batch: usize,
    queued: Queued,
    /// The calls' slots, without their writers' events: the stream already waited for those.
    parts: Vec<DeviceSource>,
    consumed: Vec<Arc<Consumed>>,
    read_done: Arc<dyn Completion>,
    restaged: bool,
}

impl std::fmt::Debug for Launched {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Launched")
            .field("batch", &self.batch)
            .field("queued", &self.queued)
            .field("restaged", &self.restaged)
            .finish_non_exhaustive()
    }
}

impl Launched {
    /// The images of the batch.
    #[must_use]
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Whether the batch's copies out have completed on the card, asked without waiting
    /// (`cuEventQuery`); a batch already landed counts as complete.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.block
            .as_ref()
            .is_none_or(|b| b.done.try_is_complete().unwrap_or(true))
    }

    /// Whether the batch's input was copied again from the calls' slots for a late read.
    #[must_use]
    pub fn restaged(&self) -> bool {
        self.restaged
    }

    /// Hands the event of the last read of the calls' slots to each part's [`Consumed`], once.
    fn report(&mut self) {
        for consumed in std::mem::take(&mut self.consumed) {
            consumed.queued(Arc::clone(&self.read_done));
        }
    }
}

impl Drop for Launched {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            // The copies out, and the copies in before them, are complete once this returns, so
            // the block can go back to the free list and the slots to their writer. A failure
            // here (a lost context) leaves nothing to protect.
            let _ = block.done.synchronize();
        }
        self.report();
    }
}

impl CapturedSession {
    /// Copies `parts` (together `batch` images of the program's input) into the session's input,
    /// replays the graph of `batch` and queues the copy of its answer and overflow words into a
    /// pinned block of the session, without waiting for any of it. [`Self::wait_read`] returns
    /// what [`Self::run_from_device`] would have; [`Self::land`] ends the batch.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for, parts of the wrong
    /// total size, a [`ReadMode::Pageable`] session, or [`MAX_IN_FLIGHT`] batches already in
    /// flight; the driver's error for a failed copy or replay, after the stream is idle again.
    pub fn launch_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Launched, CudaRunError> {
        self.launch(batch, parts, false)
    }

    /// [`Self::launch_from_device`] with the compact read of [`Self::with_rows_read`] queued
    /// instead of the whole answer; [`Self::wait_compact`] returns it.
    ///
    /// # Errors
    ///
    /// As [`Self::launch_from_device`]; [`CudaRunError::Operands`] when [`Self::with_rows_read`]
    /// was not called.
    pub fn launch_compact_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Launched, CudaRunError> {
        if self.rows.is_none() {
            return Err(CudaRunError::Operands(
                "a compact read asked of a session built without one".into(),
            ));
        }
        self.launch(batch, parts, true)
    }

    /// Whether a batch can be launched: the session reads through pinned blocks.
    #[must_use]
    pub fn can_launch(&self) -> bool {
        self.read == ReadMode::Pinned
    }

    /// Launched batches not yet landed.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.blocks.out()
    }

    fn launch(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
        compact: bool,
    ) -> Result<Launched, CudaRunError> {
        if !self.can_launch() {
            return Err(CudaRunError::Operands(
                "a launched batch is read through a pinned block a pageable session does not hold"
                    .into(),
            ));
        }
        expect_total(parts, self.input_bytes(batch)?)?;
        let mut block = self.blocks.take(self.runner.stream())?;
        match self.queue(batch, parts, compact, &mut block) {
            Ok((queued, read_done)) => Ok(Launched {
                block: Some(block),
                batch,
                queued,
                parts: parts
                    .iter()
                    .map(|p| DeviceSource::new(p.addr, p.bytes))
                    .collect(),
                consumed: parts.iter().filter_map(|p| p.consumed.clone()).collect(),
                read_done,
                restaged: false,
            }),
            Err(e) => {
                // A copy queued before the failure may still read a part or write the block.
                let _ = self.runner.stream().synchronize();
                self.blocks.give_back(block);
                Err(e)
            }
        }
    }

    fn queue(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
        compact: bool,
        block: &mut Block,
    ) -> Result<(Queued, Arc<dyn Completion>), CudaRunError> {
        self.runner.copy_input_holding(parts, &mut self.input)?;
        let read_done = self.runner.record_read()?;
        let (graph, bound) = self
            .graphs
            .get(batch)
            .map_err(|e| CudaRunError::Operands(e.to_string()))?;
        graph.launch()?;
        let queued = match self.rows.as_mut().filter(|_| compact) {
            Some(rows) => Queued::Compact(bound.queue_compact(
                &self.runner,
                &mut block.readback,
                rows,
                bound.flags(),
            )?),
            None => Queued::Full(bound.queue_read(&self.runner, &mut block.readback)?),
        };
        block.done.record(self.runner.stream())?;
        Ok((queued, read_done))
    }

    /// Waits for `launched`'s own event and returns its answer and overflowed images, as
    /// [`Self::run_from_device`] would have.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch launched with the compact read or already landed;
    /// the driver's error when the batch failed.
    pub fn wait_read(&mut self, launched: &mut Launched) -> Result<Read, CudaRunError> {
        let Queued::Full(layout) = launched.queued else {
            return Err(CudaRunError::Operands(
                "a full read waited for on a batch launched with the compact read".into(),
            ));
        };
        let block = landed_block(launched)?;
        block.done.synchronize()?;
        block.readback.take_read(layout)
    }

    /// [`Self::wait_read`] for a batch of [`Self::launch_compact_from_device`]. An image above the
    /// cap is read whole, as [`Self::run_compact_from_device`] reads it; since the arena holds the
    /// next batch's output by now, the batch's input is copied again from the calls' slots
    /// ([`Self::restage`]) and its graph replayed with `suppression` (the rows it was launched
    /// with) before the image is read.
    ///
    /// # Errors
    ///
    /// As [`Self::wait_read`], for a batch launched with the full read.
    pub fn wait_compact(
        &mut self,
        launched: &mut Launched,
        suppression: Option<&[SuppressParams]>,
    ) -> Result<CompactRead, CudaRunError> {
        let batch = launched.batch;
        let kept = {
            let block = launched
                .block
                .as_mut()
                .ok_or_else(|| CudaRunError::Operands("a batch already landed".into()))?;
            block.done.synchronize()?;
            let Queued::Compact(layout) = &launched.queued else {
                return Err(CudaRunError::Operands(
                    "a compact read waited for on a batch launched with the full read".into(),
                ));
            };
            let rows = self.rows.as_ref().ok_or_else(|| {
                CudaRunError::Operands("a compact read asked of a session built without one".into())
            })?;
            self.entry(batch)?
                .1
                .take_compact(&mut block.readback, rows, layout)?
        };
        if kept.crowded.is_empty() {
            return Ok(CompactRead {
                images: kept.images,
                flagged: kept.flagged,
            });
        }
        self.restage(launched)?;
        if let Some(rows) = suppression {
            self.runner.set_suppression(rows)?;
        }
        let block = landed_block(launched)?;
        let (graph, bound) = self.entry(batch)?;
        graph.launch()?;
        bound.fill_crowded(&self.runner, &mut block.readback, kept)
    }

    /// Copies `launched`'s input again from the calls' slots into the session's input, behind
    /// everything already queued on the stream (the batch launched after it read the input
    /// first), for a read that needs the batch's own input after the next batch's copy replaced
    /// it. Done once per batch; the slots' read is then reported after this copy.
    ///
    /// # Errors
    ///
    /// The driver's error for a failed copy.
    pub fn restage(&mut self, launched: &mut Launched) -> Result<(), CudaRunError> {
        if launched.restaged {
            return Ok(());
        }
        self.runner
            .copy_input_holding(&launched.parts, &mut self.input)?;
        launched.read_done = self.runner.record_read()?;
        launched.restaged = true;
        Ok(())
    }

    /// What an FP32 rerun of `launched`'s images needs: the runner, the session's input (copied
    /// again by [`Self::restage`] first) and the batch's own pinned block.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch already landed or whose input was not copied again.
    pub fn rerun_parts_of<'a>(
        &'a mut self,
        launched: &'a mut Launched,
    ) -> Result<(&'a Runner, &'a DeviceInput, &'a mut Readback), CudaRunError> {
        if !launched.restaged {
            return Err(CudaRunError::Operands(
                "a launched batch reruns from its own input, which was not copied again".into(),
            ));
        }
        let block = landed_block(launched)?;
        Ok((&self.runner, &self.input, &mut block.readback))
    }

    /// Ends `launched`: its block goes back to the session once its copies are complete, and each
    /// call's slot is reported read with the event of its last copy.
    pub fn land(&mut self, mut launched: Launched) {
        if let Some(block) = launched.block.take() {
            // A failure here (a lost context) leaves nothing to protect.
            let _ = block.done.synchronize();
            self.blocks.give_back(block);
        }
        launched.report();
    }
}

/// The block of a batch not yet landed.
fn landed_block(launched: &mut Launched) -> Result<&mut Block, CudaRunError> {
    launched
        .block
        .as_mut()
        .ok_or_else(|| CudaRunError::Operands("a batch already landed".into()))
}
