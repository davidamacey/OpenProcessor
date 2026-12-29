//! The read of a finished pass into a pinned host block (plan 06, lane B2).
//!
//! A pageable `clone_dtoh` is a synchronous staged copy that the driver may serialise against other
//! work of the context; a copy into page-locked memory is a plain asynchronous copy on the
//! session's stream, followed by one wait for that stream and nothing else. A block is sized for
//! the session's largest pass: the overflow words of the images and then the output rows are
//! copied into it one after the other and read after a single wait. The copies can be queued
//! without the wait ([`Readback::queue_download`], [`Readback::queue_kept`]) and the block read
//! later ([`Readback::take_read`], [`Readback::take_kept`]) once an event behind them is complete:
//! a session that keeps a batch in flight holds a second block for it (`graph::launch`).
//!
//! **Blocks are pooled, never freed while the process runs.** `cuMemFreeHost` waits for the work
//! queued on every stream of the context (measured: a free next to a stream held back by a host
//! function took exactly the hold, 60 s, while a device free and a pinned allocation took
//! microseconds and 2 ms), so a model unload that freed its block would stall behind another
//! model's pending hand-off. A dropped [`Readback`] hands its block to a free list for the next
//! session of the same card to take. Every read reports its bytes to the engine's
//! [`TransferSink`] (the weight store's), so the transfer metrics count it as pinned.
//!
//! Docs read: CUDA Driver API, "Memory management" (`cuMemHostAlloc`, `cuMemFreeHost`,
//! `cuMemcpyDtoHAsync`: a copy into pinned memory is asynchronous with respect to the host) and
//! "Stream management"; CUDA Programming Guide, "Implicit synchronization"; cudarc 0.19.10
//! `CudaContext::alloc_pinned_with_flags`, `PinnedHostSlice::as_mut_slice` (waits for the block's
//! own event first), `result::memcpy_dtoh_async`.

use std::sync::{Arc, Mutex, PoisonError};

use cudakit::cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, CudaView, DevicePtr, DriverError, PinnedHostSlice, result,
};
use gpu_runtime::{Direction, TransferSink};

use super::CudaRunError;

/// What a model call waits on for its answer: its session's stream, or an event recorded on it.
pub(in crate::net::cuda) trait CardWait {
    /// Blocks the host until the work queued before it is complete.
    ///
    /// # Errors
    ///
    /// The driver's.
    fn synchronize(&self) -> Result<(), DriverError>;
}

impl CardWait for CudaStream {
    fn synchronize(&self) -> Result<(), DriverError> {
        Self::synchronize(self)
    }
}

impl CardWait for CudaEvent {
    fn synchronize(&self) -> Result<(), DriverError> {
        Self::synchronize(self)
    }
}

/// Reports the wait to `sink` ([`TransferSink::stream_wait`]), then makes it on `card`. A wait of a
/// model call goes through here, so that it is counted.
///
/// # Errors
///
/// The wait's.
pub(in crate::net::cuda) fn wait_for_card(
    sink: &dyn TransferSink,
    card: &impl CardWait,
) -> Result<(), DriverError> {
    sink.stream_wait();
    card.synchronize()
}

/// Blocks no session holds, by the card ordinal they were allocated for.
static FREE_BLOCKS: Mutex<Vec<(usize, PinnedHostSlice<u8>)>> = Mutex::new(Vec::new());

/// Blocks are rounded up to this, so a block a small model gave back fits a slightly larger one.
const GRANULE: usize = 1 << 16;

/// What one pass answered: its output rows and the images that overflowed FP16.
#[derive(Debug, Clone, PartialEq)]
pub struct Read {
    /// The output buffer, `[batch][rows][c]`.
    pub rows: Vec<f32>,
    /// The images (by position in the batch) whose casts flagged a value FP16 cannot hold: their
    /// rows are not an answer. Empty for a pass with no casts.
    pub flagged: Vec<usize>,
}

/// A pinned host block the passes of one session are read into.
pub struct Readback {
    /// `None` for a block of zero bytes, and while `drop` hands it to the free list.
    block: Option<PinnedHostSlice<u8>>,
    ordinal: usize,
    sink: Arc<dyn TransferSink>,
}

impl std::fmt::Debug for Readback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Readback")
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

impl Drop for Readback {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            FREE_BLOCKS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((self.ordinal, block));
        }
    }
}

impl Readback {
    /// A block of at least `bytes` of page-locked memory on `stream`'s context, from the free list
    /// when one fits, else newly allocated. Its reads are reported to `sink`. Zero `bytes` (a
    /// session that reads by a pageable copy) holds no block at all: it neither allocates one nor
    /// takes a pooled one another session could use, and every read through it is refused.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Driver`] when the allocation fails.
    #[expect(
        unsafe_code,
        reason = "cudarc hands out the pinned block uninitialised; it is zeroed before anything reads it"
    )]
    pub fn new(
        stream: &CudaStream,
        bytes: usize,
        sink: Arc<dyn TransferSink>,
    ) -> Result<Self, CudaRunError> {
        let ordinal = stream.context().ordinal();
        if bytes == 0 {
            return Ok(Self {
                block: None,
                ordinal,
                sink,
            });
        }
        let wanted = bytes.next_multiple_of(GRANULE);
        let reused = {
            let mut free = FREE_BLOCKS.lock().unwrap_or_else(PoisonError::into_inner);
            free.iter()
                .enumerate()
                .filter(|(_, (card, block))| *card == ordinal && block.len() >= wanted)
                .min_by_key(|(_, (_, block))| block.len())
                .map(|(at, _)| at)
                .map(|at| free.swap_remove(at).1)
        };
        let block = if let Some(block) = reused {
            block
        } else {
            // SAFETY: the block is zero-filled below before it is ever read; flags 0 make it plain
            // page-locked memory (not write-combined), which the host reads.
            let mut block = unsafe { stream.context().alloc_pinned_with_flags::<u8>(wanted, 0) }?;
            block.as_mut_slice()?.fill(0);
            block
        };
        Ok(Self {
            block: Some(block),
            ordinal,
            sink,
        })
    }

    /// The bytes the block holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.block.as_ref().map_or(0, PinnedHostSlice::len)
    }

    /// Copies the overflow `flags` (when the pass has casts) and the output `region` into the
    /// block on `stream`, waits once and splits them.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when the block is smaller than the two parts together;
    /// [`CudaRunError::Driver`] when a copy or the pass failed.
    pub(super) fn download(
        &mut self,
        stream: &CudaStream,
        flags: Option<&CudaSlice<u32>>,
        region: &CudaView<'_, u8>,
    ) -> Result<Read, CudaRunError> {
        let layout = self.queue_download(stream, flags, region)?;
        wait_for_card(self.sink.as_ref(), stream)?;
        self.take_read(layout)
    }

    /// [`Self::download`] without the wait: the copies are queued on `stream` and the block is not
    /// to be read before they are complete ([`Self::take_read`] after an event recorded behind
    /// them, or a synchronise of `stream`).
    ///
    /// # Errors
    ///
    /// As [`Self::download`], less the wait's.
    #[expect(
        unsafe_code,
        reason = "two asynchronous copies into the pinned block, which nothing reads until a wait behind them"
    )]
    pub(in crate::net::cuda) fn queue_download(
        &mut self,
        stream: &CudaStream,
        flags: Option<&CudaSlice<u32>>,
        region: &CudaView<'_, u8>,
    ) -> Result<ReadLayout, CudaRunError> {
        let flag_bytes = flags.map_or(0, |f| f.len() * 4);
        let total = flag_bytes + region.len();
        let host = self.host(total, "a read")?;
        let (flag_dst, rows_dst) = host[..total].split_at_mut(flag_bytes);
        stream.context().bind_to_thread()?;
        // A copy that fails after the first was queued leaves that copy in flight into the block;
        // it is ordered on this stream before the next call's work, and the block goes back to
        // the free list only after the session's stream has been synchronised (`Drop`).
        if let Some(flags) = flags {
            let (ptr, _guard) = flags.device_ptr(stream);
            // SAFETY: `ptr` addresses `flag_bytes` bytes of the flag buffer, queued on `stream`;
            // `flag_dst` is exactly that long and pinned, the block outlives the copy (it is freed
            // only through the free list, after a wait), and no reference to these bytes is made
            // before a wait behind the copy (`take_read`'s caller's contract).
            unsafe { result::memcpy_dtoh_async(flag_dst, ptr, stream.cu_stream()) }?;
        }
        let (ptr, _guard) = region.device_ptr(stream);
        // SAFETY: as above, for the output region and `rows_dst`.
        unsafe { result::memcpy_dtoh_async(rows_dst, ptr, stream.cu_stream()) }?;
        Ok(ReadLayout {
            flag_bytes,
            rows_bytes: region.len(),
        })
    }

    /// The rows and flagged images of the copies [`Self::queue_download`] queued, which the caller
    /// has waited for.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a layout larger than the block.
    pub(in crate::net::cuda) fn take_read(
        &mut self,
        layout: ReadLayout,
    ) -> Result<Read, CudaRunError> {
        let ReadLayout {
            flag_bytes,
            rows_bytes,
        } = layout;
        let total = flag_bytes + rows_bytes;
        let host = self.host(total, "a read")?;
        let (flag_src, rows_src) = host[..total].split_at(flag_bytes);
        let read = Read {
            rows: rows_src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            flagged: flagged_images(flag_src),
        };
        self.sink.pinned_copy(Direction::Download, total as u64);
        Ok(read)
    }

    /// The first `total` bytes of the block, refused when it is smaller.
    fn host(&mut self, total: usize, what: &str) -> Result<&mut [u8], CudaRunError> {
        let capacity = self.bytes();
        let block = self
            .block
            .as_mut()
            .filter(|_| total <= capacity)
            .ok_or_else(|| {
                CudaRunError::Operands(format!(
                    "{what} of {total} bytes into a pinned block of {capacity}"
                ))
            })?;
        Ok(block.as_mut_slice()?)
    }

    /// Where the block's reads are reported: a second block of the same session reports there too.
    pub(in crate::net::cuda) fn sink(&self) -> &Arc<dyn TransferSink> {
        &self.sink
    }
}

/// Where [`Readback::queue_download`] put its parts in the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::net::cuda) struct ReadLayout {
    flag_bytes: usize,
    rows_bytes: usize,
}

/// The positions of the non-zero overflow words of `bytes`.
fn flagged_images(bytes: &[u8]) -> Vec<usize> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, w)| u32::from_le_bytes(**w) != 0)
        .map(|(image, _)| image)
        .collect()
}

/// What [`Readback::queue_kept`] copied: the overflowed images, the row counts of every key
/// and the row lists of every key.
pub(super) struct KeptBytes {
    pub flagged: Vec<usize>,
    pub counts: Vec<Vec<u32>>,
    pub lists: Vec<Vec<f32>>,
}

/// Where [`Readback::queue_kept`] put its parts in the block: the overflow words, then each key's
/// counts, then each key's row list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::net::cuda) struct KeptLayout {
    /// Bytes of the overflow words.
    flags: usize,
    /// Bytes of each key's counts.
    counts: Vec<usize>,
    /// Bytes of each key's row list.
    lists: Vec<usize>,
}

impl KeptLayout {
    fn total(&self) -> usize {
        self.flags + self.counts.iter().sum::<usize>() + self.lists.iter().sum::<usize>()
    }
}

impl Readback {
    /// Copies the overflow `flags` (when the pass has casts), every key's `counts` and every key's
    /// row `lists` into the block on `stream`, without the wait, as [`Self::queue_download`]: the
    /// compact read of [`super::Bound::read_compact`].
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when the block is smaller than the parts together;
    /// [`CudaRunError::Driver`] when a copy cannot be queued.
    #[expect(
        unsafe_code,
        reason = "asynchronous copies into the pinned block, which nothing reads until a wait behind them"
    )]
    pub(super) fn queue_kept(
        &mut self,
        stream: &CudaStream,
        flags: Option<&CudaSlice<u32>>,
        counts: &[CudaView<'_, u32>],
        lists: &[CudaView<'_, f32>],
    ) -> Result<KeptLayout, CudaRunError> {
        let layout = KeptLayout {
            flags: flags.map_or(0, |f| f.len() * 4),
            counts: counts.iter().map(|c| c.len() * 4).collect(),
            lists: lists.iter().map(|l| l.len() * 4).collect(),
        };
        let total = layout.total();
        let host = self.host(total, "a compact read")?;
        stream.context().bind_to_thread()?;
        let mut rest = &mut host[..total];
        let mut take = |bytes: usize| {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(bytes);
            rest = tail;
            head
        };
        let flag_dst = take(layout.flags);
        let mut count_dst: Vec<&mut [u8]> = layout.counts.iter().map(|b| take(*b)).collect();
        let mut list_dst: Vec<&mut [u8]> = layout.lists.iter().map(|b| take(*b)).collect();
        if let Some(flags) = flags {
            let (ptr, _guard) = flags.device_ptr(stream);
            // SAFETY: `ptr` addresses `flag_bytes` bytes of the flag buffer queued on `stream`;
            // `flag_dst` is exactly that long and pinned, the block outlives the copy, and no
            // reference to these bytes is made before a wait behind the copy.
            unsafe { result::memcpy_dtoh_async(&mut *flag_dst, ptr, stream.cu_stream()) }?;
        }
        for (view, dst) in counts.iter().zip(count_dst.iter_mut()) {
            let (ptr, _guard) = view.device_ptr(stream);
            // SAFETY: as above, for one key's counts and its slice of the block.
            unsafe { result::memcpy_dtoh_async(dst, ptr, stream.cu_stream()) }?;
        }
        for (view, dst) in lists.iter().zip(list_dst.iter_mut()) {
            let (ptr, _guard) = view.device_ptr(stream);
            // SAFETY: as above, for one key's row list.
            unsafe { result::memcpy_dtoh_async(dst, ptr, stream.cu_stream()) }?;
        }
        Ok(layout)
    }

    /// What the copies [`Self::queue_kept`] queued hold, once the caller has waited for them.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a layout larger than the block.
    pub(super) fn take_kept(&mut self, layout: &KeptLayout) -> Result<KeptBytes, CudaRunError> {
        let total = layout.total();
        let host = self.host(total, "a compact read")?;
        let mut rest = &host[..total];
        let mut take = |bytes: usize| {
            let (head, tail) = rest.split_at(bytes);
            rest = tail;
            head
        };
        let words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect()
        };
        let flagged = flagged_images(take(layout.flags));
        let counts = layout.counts.iter().map(|b| words(take(*b))).collect();
        let lists = layout
            .lists
            .iter()
            .map(|b| words(take(*b)).into_iter().map(f32::from_bits).collect())
            .collect();
        self.sink.pinned_copy(Direction::Download, total as u64);
        Ok(KeptBytes {
            flagged,
            counts,
            lists,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, PoisonError};

    use cudakit::cudarc::driver::DriverError;
    use cudakit::cudarc::driver::sys::CUresult;
    use gpu_runtime::{Direction, TransferSink};

    use super::{CardWait, wait_for_card};

    /// What the sink and the card were asked, in order.
    #[derive(Default)]
    struct Log(Mutex<Vec<&'static str>>);

    impl Log {
        fn push(&self, what: &'static str) {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(what);
        }

        fn taken(&self) -> Vec<&'static str> {
            std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }

    impl TransferSink for Log {
        fn pinned_copy(&self, _direction: Direction, _bytes: u64) {}

        fn stream_wait(&self) {
            self.push("counted");
        }
    }

    /// A card whose wait ends as told.
    struct Card<'a>(&'a Log, Result<(), DriverError>);

    impl CardWait for Card<'_> {
        fn synchronize(&self) -> Result<(), DriverError> {
            self.0.push("waited");
            self.1
        }
    }

    #[test]
    fn a_wait_for_the_card_is_counted_once_before_it_is_made() {
        let log = Log::default();
        assert_eq!(wait_for_card(&log, &Card(&log, Ok(()))), Ok(()));
        assert_eq!(log.taken(), ["counted", "waited"]);
        // A wait that fails was still a wait, and its error reaches the caller.
        let lost = Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
        assert_eq!(wait_for_card(&log, &Card(&log, lost)), lost);
        assert_eq!(log.taken(), ["counted", "waited"]);
    }
}
