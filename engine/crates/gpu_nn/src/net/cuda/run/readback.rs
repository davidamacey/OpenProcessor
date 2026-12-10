//! The read of a finished pass into a pinned host block (plan 06, lane B2).
//!
//! A pageable `clone_dtoh` is a synchronous staged copy that the driver may serialise against other
//! work of the context; a copy into page-locked memory is a plain asynchronous copy on the
//! session's stream, followed by one wait for that stream and nothing else. A session owns one
//! block, sized for its largest pass: the overflow words of the images and then the output rows
//! are copied into it one after the other and read after a single wait. The FP32 rerun of an FP16
//! session reads through the same block (the passes never overlap).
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
    CudaSlice, CudaStream, CudaView, DevicePtr, PinnedHostSlice, result,
};
use gpu_runtime::{Direction, TransferSink};

use super::CudaRunError;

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
    /// `None` only while `drop` hands it to the free list.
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
    /// when one fits, else newly allocated. Its reads are reported to `sink`.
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
        let wanted = bytes.max(1).next_multiple_of(GRANULE);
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
    #[expect(
        unsafe_code,
        reason = "two asynchronous copies into the pinned block, which stays borrowed until the stream is synchronised"
    )]
    pub(super) fn download(
        &mut self,
        stream: &CudaStream,
        flags: Option<&CudaSlice<u32>>,
        region: &CudaView<'_, u8>,
    ) -> Result<Read, CudaRunError> {
        let flag_bytes = flags.map_or(0, |f| f.len() * 4);
        let total = flag_bytes + region.len();
        let capacity = self.bytes();
        let block = self
            .block
            .as_mut()
            .filter(|_| total <= capacity)
            .ok_or_else(|| {
                CudaRunError::Operands(format!(
                    "a read of {total} bytes into a pinned block of {capacity}"
                ))
            })?;
        let host = block.as_mut_slice()?;
        let (flag_dst, rows_dst) = host[..total].split_at_mut(flag_bytes);
        stream.context().bind_to_thread()?;
        // A copy that fails after the first was queued leaves that copy in flight into the block;
        // it is ordered on this stream before the next call's work, and the block goes back to
        // the free list only after the session's stream has been synchronised (`Drop`).
        if let Some(flags) = flags {
            let (ptr, _guard) = flags.device_ptr(stream);
            // SAFETY: `ptr` addresses `flag_bytes` bytes of the flag buffer, queued on `stream`;
            // `flag_dst` is exactly that long, pinned, and not read before the synchronise below.
            unsafe { result::memcpy_dtoh_async(flag_dst, ptr, stream.cu_stream()) }?;
        }
        let (ptr, _guard) = region.device_ptr(stream);
        // SAFETY: as above, for the output region and `rows_dst`.
        unsafe { result::memcpy_dtoh_async(rows_dst, ptr, stream.cu_stream()) }?;
        stream.synchronize()?;
        self.sink.pinned_copy(Direction::Download, total as u64);
        Ok(Read {
            rows: rows_dst
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            flagged: flag_dst
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .filter(|(_, w)| u32::from_le_bytes(**w) != 0)
                .map(|(image, _)| image)
                .collect(),
        })
    }
}

/// What [`Readback::download_kept`] copied: the overflowed images, the row counts of every key
/// and the row lists of every key.
pub(super) struct KeptBytes {
    pub flagged: Vec<usize>,
    pub counts: Vec<Vec<u32>>,
    pub lists: Vec<Vec<f32>>,
}

impl Readback {
    /// Copies the overflow `flags` (when the pass has casts), every key's `counts` and every key's
    /// row `lists` into the block on `stream` and waits once: the compact read of
    /// [`super::Bound::read_compact`].
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when the block is smaller than the parts together;
    /// [`CudaRunError::Driver`] when a copy or the pass failed.
    #[expect(
        unsafe_code,
        reason = "asynchronous copies into the pinned block, which stays borrowed until the stream is synchronised"
    )]
    pub(super) fn download_kept(
        &mut self,
        stream: &CudaStream,
        flags: Option<&CudaSlice<u32>>,
        counts: &[CudaView<'_, u32>],
        lists: &[CudaView<'_, f32>],
    ) -> Result<KeptBytes, CudaRunError> {
        let flag_bytes = flags.map_or(0, |f| f.len() * 4);
        let count_bytes: Vec<usize> = counts.iter().map(|c| c.len() * 4).collect();
        let list_bytes: Vec<usize> = lists.iter().map(|l| l.len() * 4).collect();
        let total =
            flag_bytes + count_bytes.iter().sum::<usize>() + list_bytes.iter().sum::<usize>();
        let capacity = self.bytes();
        let block = self
            .block
            .as_mut()
            .filter(|_| total <= capacity)
            .ok_or_else(|| {
                CudaRunError::Operands(format!(
                    "a compact read of {total} bytes into a pinned block of {capacity}"
                ))
            })?;
        let host = block.as_mut_slice()?;
        stream.context().bind_to_thread()?;
        let mut rest = &mut host[..total];
        let mut take = |bytes: usize| {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(bytes);
            rest = tail;
            head
        };
        let flag_dst = take(flag_bytes);
        let mut count_dst: Vec<&mut [u8]> = count_bytes.iter().map(|b| take(*b)).collect();
        let mut list_dst: Vec<&mut [u8]> = list_bytes.iter().map(|b| take(*b)).collect();
        if let Some(flags) = flags {
            let (ptr, _guard) = flags.device_ptr(stream);
            // SAFETY: `ptr` addresses `flag_bytes` bytes of the flag buffer queued on `stream`;
            // `flag_dst` is exactly that long, pinned, and not read before the synchronise below.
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
        stream.synchronize()?;
        self.sink.pinned_copy(Direction::Download, total as u64);
        let words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect()
        };
        Ok(KeptBytes {
            flagged: words(flag_dst)
                .iter()
                .enumerate()
                .filter(|(_, w)| **w != 0)
                .map(|(image, _)| image)
                .collect(),
            counts: count_dst.iter().map(|b| words(b)).collect(),
            lists: list_dst
                .iter()
                .map(|b| words(b).into_iter().map(f32::from_bits).collect())
                .collect(),
        })
    }
}
