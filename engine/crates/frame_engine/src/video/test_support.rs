//! What the video tree's tests share: host slots for the ring, the host track side, and the
//! detectors' output tensors.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use gpu_frame::OutputTensor;
use gpu_track::dcf::{CpuBackend, DcfParams, RgbFrame};

use super::analyser::TrackCard;
use super::ring::{Fence, HostContract, Lease, Release, RingError, SlotMemory, rgb_bytes};
use super::sampling::FrameSize;
use super::service::AnalyseError;

/// Slots on the host: a shown frame is an RGB frame, a host reader needs no fence; the slots
/// alive are counted, and slots and charges share a cap (unbounded by default).
#[derive(Debug, Clone)]
pub struct HostSlots {
    /// Slots allocated and not yet dropped.
    pub live: Arc<AtomicUsize>,
    /// The most slots alive at once.
    pub peak: Arc<AtomicUsize>,
    /// The cap slots and charges share.
    pub cap: Arc<HostCap>,
}

impl Default for HostSlots {
    fn default() -> Self {
        Self::capped(usize::MAX)
    }
}

impl HostSlots {
    /// Host slots under a cap of `limit` bytes.
    #[must_use]
    pub fn capped(limit: usize) -> Self {
        Self {
            live: Arc::default(),
            peak: Arc::default(),
            cap: Arc::new(HostCap {
                limit,
                in_use: AtomicUsize::new(0),
            }),
        }
    }
}

/// A byte cap on the host, as the frame pool's on the card.
#[derive(Debug)]
pub struct HostCap {
    limit: usize,
    /// Bytes counted now.
    pub in_use: AtomicUsize,
}

impl HostCap {
    /// Counts `bytes`, or refuses them without counting.
    ///
    /// # Errors
    ///
    /// [`RingError::Busy`] past the limit.
    pub fn reserve(&self, bytes: usize) -> Result<(), RingError> {
        self.in_use
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
                used.checked_add(bytes).filter(|&n| n <= self.limit)
            })
            .map(drop)
            .map_err(|used| {
                RingError::Busy(format!(
                    "{bytes} bytes asked with {used} of {} in use",
                    self.limit
                ))
            })
    }

    /// Gives back bytes counted by [`HostCap::reserve`].
    pub fn release(&self, bytes: usize) {
        self.in_use.fetch_sub(bytes, Ordering::SeqCst);
    }
}

/// Bytes counted against a [`HostCap`] until dropped.
#[derive(Debug)]
pub struct HostCharge {
    cap: Arc<HostCap>,
    /// The bytes held.
    pub bytes: usize,
}

impl Drop for HostCharge {
    fn drop(&mut self) {
        self.cap.release(self.bytes);
    }
}

/// One host slot.
#[derive(Debug)]
pub struct HostBuf {
    /// The shown frame, once converted.
    pub frame: Option<RgbFrame>,
    live: Arc<AtomicUsize>,
    cap: Arc<HostCap>,
    bytes: usize,
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
        self.cap.release(self.bytes);
    }
}

/// The fence of a host reader: complete when it exists.
#[derive(Debug)]
pub struct Done;

impl Fence for Done {
    fn is_complete(&self) -> bool {
        true
    }
}

impl SlotMemory for HostSlots {
    type Buf = HostBuf;
    type Fence = Done;
    type Charge = HostCharge;

    fn alloc(&self, size: FrameSize) -> Result<HostBuf, RingError> {
        let bytes = rgb_bytes(size);
        self.cap.reserve(bytes)?;
        let live = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(live, Ordering::SeqCst);
        Ok(HostBuf {
            frame: None,
            live: Arc::clone(&self.live),
            cap: Arc::clone(&self.cap),
            bytes,
        })
    }

    fn slot_bytes(&self, size: FrameSize) -> usize {
        rgb_bytes(size)
    }

    fn limit(&self) -> usize {
        self.cap.limit
    }

    fn charge(&self, bytes: usize) -> Result<HostCharge, RingError> {
        self.cap.reserve(bytes)?;
        Ok(HostCharge {
            cap: Arc::clone(&self.cap),
            bytes,
        })
    }

    fn order_writer_after(&self, _fences: &[Done]) -> Result<(), RingError> {
        Ok(())
    }
}

/// The frame a host slot holds.
///
/// # Panics
///
/// When the slot was never converted into.
#[must_use]
pub fn held(slot: &Lease<HostSlots>) -> &RgbFrame {
    slot.buf().frame.as_ref().expect("a converted slot")
}

/// The track side's card on the host: the correlation filter's host backend over host slots.
#[derive(Debug, Default)]
pub struct HostTrack;

impl TrackCard for HostTrack {
    type Memory = HostSlots;
    type Backend = CpuBackend;

    fn backend(&mut self, params: DcfParams) -> Result<CpuBackend, AnalyseError> {
        Ok(CpuBackend::new(params))
    }

    fn await_convert(&self, _slot: &Lease<HostSlots>) -> Result<(), AnalyseError> {
        Ok(())
    }

    fn step_with<R>(&self, slot: &Lease<HostSlots>, step: impl FnOnce(&RgbFrame) -> R) -> R {
        step(held(slot))
    }

    fn release_of_step(&self) -> Release<Done> {
        Release::HostComplete(HostContract::TrackerStepReturned)
    }
}

/// An FP32 output tensor.
#[must_use]
pub fn tensor(name: &str, shape: &[i64], values: &[f32]) -> OutputTensor {
    OutputTensor {
        name: name.to_owned(),
        datatype: "FP32".to_owned(),
        shape: shape.to_vec(),
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }
}

/// The object detector's `output0`: rows `[x1, y1, x2, y2, score, class]` in letterboxed
/// pixels, zero padded to 300.
#[must_use]
pub fn yolo(rows: &[[f32; 6]]) -> Vec<OutputTensor> {
    let mut values = vec![0.0; 300 * 6];
    for (i, r) in rows.iter().enumerate() {
        values[i * 6..(i + 1) * 6].copy_from_slice(r);
    }
    vec![tensor("output0", &[1, 300, 6], &values)]
}
