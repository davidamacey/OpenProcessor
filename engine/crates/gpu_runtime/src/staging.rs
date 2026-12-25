// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/staging.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: blocking acquire with a timeout on a condition variable (the runtime's threads are OS
// threads, not tokio tasks); `upload_all` stages a whole slice through the pool in block-sized
// pieces, the way a weight tensor reaches the card.

//! Pinned staging: the only way the engine copies between host and device.
//!
//! A [`PinnedPool`] allocates a fixed number of page-locked blocks at start. [`PinnedPool::acquire`]
//! is the backpressure point: when every block is out, the producer waits up to its timeout. Upload
//! blocks are write-combined and expose only [`PinnedBlock::fill_from`]; the host cannot read them.
//! Download blocks expose [`PinnedBlock::as_slice`] once their copy has landed. Every copy reports
//! to a [`TransferSink`], so the engine counts each one as pinned; a pageable engine-issued copy
//! cannot be written, because nothing here takes a host slice to copy from.
//!
//! The direction is part of the type, so reading an upload block does not compile:
//!
//! ```compile_fail
//! use gpu_runtime::{DeviceBackend, PinnedPool, Upload};
//! fn read_back<D: DeviceBackend>(pool: &PinnedPool<D, Upload>) {
//!     if let Ok(block) = pool.acquire(std::time::Duration::from_secs(1)) {
//!         let _ = block.as_slice();
//!     }
//! }
//! ```
//!
//! while the same code over a download pool does:
//!
//! ```
//! use gpu_runtime::{DeviceBackend, Download, PinnedPool};
//! fn read_back<D: DeviceBackend>(pool: &PinnedPool<D, Download>) {
//!     if let Ok(block) = pool.acquire(std::time::Duration::from_secs(1)) {
//!         let _ = block.as_slice();
//!     }
//! }
//! ```

use std::fmt;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::GpuError;
use crate::device::{CopySpan, CopyToken, DeviceBackend, Direction};

/// Where each copy is reported. The engine implements it over its transfer metrics.
pub trait TransferSink: Send + Sync {
    /// One copy of `bytes` through pinned memory.
    fn pinned_copy(&self, direction: Direction, bytes: u64);

    /// The host is about to wait for the card to answer a model call: for the session's stream
    /// (`cuStreamSynchronize`) or for an event recorded on it (`cuEventSynchronize`).
    ///
    /// Only tests read this, to hold a call to the number of waits it should make; the engine's
    /// sinks keep the empty default, so a wait costs one virtual call more. Not reported: the
    /// waits of a load or a capture, of an error path, of the end of a batch already waited for,
    /// and those cudarc makes itself (inside a pageable copy such as `clone_dtoh`, or before it
    /// lends out a pinned slice).
    fn stream_wait(&self) {}
}

/// A sink that counts nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoSink;

impl TransferSink for NoSink {
    fn pinned_copy(&self, _direction: Direction, _bytes: u64) {}
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Upload {}
    impl Sealed for super::Download {}
}

/// The direction of a pool, at the type level.
pub trait Mode: sealed::Sealed + Send + Sync + 'static {
    /// The same direction as a value.
    const DIRECTION: Direction;
}

/// Host to device, write-combined.
#[derive(Debug)]
pub enum Upload {}

/// Device to host.
#[derive(Debug)]
pub enum Download {}

impl Mode for Upload {
    const DIRECTION: Direction = Direction::Upload;
}

impl Mode for Download {
    const DIRECTION: Direction = Direction::Download;
}

/// A fixed set of pinned blocks of one direction.
pub struct PinnedPool<D: DeviceBackend, M: Mode> {
    dev: Arc<D>,
    free: Mutex<Vec<D::Pinned>>,
    returned: Condvar,
    block_bytes: usize,
    blocks: usize,
    mode: PhantomData<fn() -> M>,
}

impl<D: DeviceBackend, M: Mode> fmt::Debug for PinnedPool<D, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedPool")
            .field("direction", &M::DIRECTION)
            .field("block_bytes", &self.block_bytes)
            .field("blocks", &self.blocks)
            .field("available", &self.available())
            .finish_non_exhaustive()
    }
}

impl<D: DeviceBackend, M: Mode> PinnedPool<D, M> {
    /// Allocate `blocks` pinned blocks of `block_bytes` each, once.
    ///
    /// # Errors
    ///
    /// [`GpuError::EmptyPool`] for zero blocks or zero-byte blocks; a failed allocation.
    pub fn new(dev: Arc<D>, block_bytes: usize, blocks: usize) -> Result<Self, GpuError> {
        if blocks == 0 || block_bytes == 0 {
            return Err(GpuError::EmptyPool);
        }
        let free = (0..blocks)
            .map(|_| dev.alloc_pinned(CopyToken::new(), block_bytes, M::DIRECTION))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            dev,
            free: Mutex::new(free),
            returned: Condvar::new(),
            block_bytes,
            blocks,
            mode: PhantomData,
        })
    }

    /// Bytes per block.
    #[must_use]
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// Blocks not in use.
    #[must_use]
    pub fn available(&self) -> usize {
        self.lock().len()
    }

    fn lock(&self) -> MutexGuard<'_, Vec<D::Pinned>> {
        // Every update is one push or pop, so a poisoned list is still whole.
        self.free.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Take a block, waiting up to `timeout` while every block is in use.
    ///
    /// # Errors
    ///
    /// [`GpuError::PoolTimeout`] when no block came free in time.
    pub fn acquire(&self, timeout: Duration) -> Result<PinnedBlock<'_, D, M>, GpuError> {
        let start = Instant::now();
        let mut free = self.lock();
        let pinned = loop {
            if let Some(p) = free.pop() {
                break p;
            }
            let left = timeout.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(GpuError::PoolTimeout { waited: timeout });
            }
            free = self
                .returned
                .wait_timeout(free, left)
                .map_or_else(|e| e.into_inner().0, |(guard, _)| guard);
        };
        drop(free);
        Ok(PinnedBlock {
            pool: self,
            pinned: Some(pinned),
            filled: 0,
        })
    }
}

impl<D: DeviceBackend> PinnedPool<D, Upload> {
    /// Copy all of `data` to the front of `dst` through this pool, one block at a time, and wait
    /// for the last copy to land. Each piece reports to `sink`.
    ///
    /// # Errors
    ///
    /// No block came free within `block_wait`; `data` does not fit `dst`; a failed driver call.
    pub fn upload_all(
        &self,
        data: &[u8],
        dst: &mut D::Buffer,
        block_wait: Duration,
        sink: &dyn TransferSink,
    ) -> Result<(), GpuError> {
        let mut last = None;
        for (i, piece) in data.chunks(self.block_bytes).enumerate() {
            let mut block = self.acquire(block_wait)?;
            block.fill_from(piece)?;
            last = Some(block.upload(dst, i * self.block_bytes, sink)?);
        }
        if let Some(event) = last {
            self.dev.synchronize(&event)?;
        }
        Ok(())
    }
}

/// A block taken from a [`PinnedPool`]; goes back to the pool when dropped.
///
/// A copy queued from or into it may still be in flight when it is dropped: the next user's
/// [`fill_from`](Self::fill_from) or [`as_slice`](Self::as_slice) waits for it first.
pub struct PinnedBlock<'a, D: DeviceBackend, M: Mode> {
    pool: &'a PinnedPool<D, M>,
    /// `None` only while `drop` hands it back.
    pinned: Option<D::Pinned>,
    filled: usize,
}

impl<D: DeviceBackend, M: Mode> fmt::Debug for PinnedBlock<'_, D, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedBlock")
            .field("direction", &M::DIRECTION)
            .field("len", &self.filled)
            .finish_non_exhaustive()
    }
}

impl<D: DeviceBackend, M: Mode> Drop for PinnedBlock<'_, D, M> {
    fn drop(&mut self) {
        if let Some(pinned) = self.pinned.take() {
            self.pool.lock().push(pinned);
            self.pool.returned.notify_one();
        }
    }
}

impl<D: DeviceBackend, M: Mode> PinnedBlock<'_, D, M> {
    /// Bytes the block holds.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.pool.block_bytes
    }

    /// Bytes of data in the block: what the last fill or download put there.
    #[must_use]
    pub fn len(&self) -> usize {
        self.filled
    }

    /// Whether the block holds no data.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    fn parts(&mut self) -> Result<(&D, &mut D::Pinned), GpuError> {
        let pinned = self.pinned.as_mut().ok_or(GpuError::EmptyPool)?;
        Ok((&self.pool.dev, pinned))
    }
}

impl<D: DeviceBackend> PinnedBlock<'_, D, Upload> {
    /// Write `data` to the front of the block, after the block's previous upload has finished
    /// (which may block). Replaces what the block held.
    ///
    /// # Errors
    ///
    /// `data` is larger than the block; waiting on the previous upload failed.
    pub fn fill_from(&mut self, data: &[u8]) -> Result<(), GpuError> {
        let (dev, pinned) = self.parts()?;
        dev.write_pinned(CopyToken::new(), pinned, data)?;
        self.filled = data.len();
        Ok(())
    }

    /// Queue an upload of the block's data to `dst[offset..]`, and report it to `sink`.
    ///
    /// # Errors
    ///
    /// [`GpuError::CopyOutOfBounds`]; a failed driver call. Nothing is reported on error.
    pub fn upload(
        &mut self,
        dst: &mut D::Buffer,
        offset: usize,
        sink: &dyn TransferSink,
    ) -> Result<D::Event, GpuError> {
        let len = self.filled;
        let (dev, pinned) = self.parts()?;
        let span = CopySpan {
            len,
            device_offset: offset,
        };
        let event = dev.upload(CopyToken::new(), pinned, span, dst)?;
        sink.pinned_copy(Direction::Upload, len as u64);
        Ok(event)
    }
}

impl<D: DeviceBackend> PinnedBlock<'_, D, Download> {
    /// Queue a download of `src[range]` into the block, and report it to `sink`.
    ///
    /// # Errors
    ///
    /// [`GpuError::CopyOutOfBounds`]; a failed driver call. Nothing is reported on error.
    pub fn download(
        &mut self,
        src: &D::Buffer,
        range: Range<usize>,
        sink: &dyn TransferSink,
    ) -> Result<D::Event, GpuError> {
        let len = range.len();
        let (dev, pinned) = self.parts()?;
        let span = CopySpan {
            len,
            device_offset: range.start,
        };
        let event = dev.download(CopyToken::new(), src, span, pinned)?;
        self.filled = len;
        sink.pinned_copy(Direction::Download, len as u64);
        Ok(event)
    }

    /// The downloaded bytes, once the download has landed (this may block on it).
    ///
    /// # Errors
    ///
    /// Waiting on the download failed.
    pub fn as_slice(&self) -> Result<&[u8], GpuError> {
        let pinned = self.pinned.as_ref().ok_or(GpuError::EmptyPool)?;
        let bytes = self.pool.dev.read_pinned(CopyToken::new(), pinned)?;
        bytes.get(..self.filled).ok_or(GpuError::CopyOutOfBounds {
            len: self.filled,
            offset: 0,
            capacity: bytes.len(),
        })
    }
}
