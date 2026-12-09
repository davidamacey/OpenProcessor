//! What travels between the prep jobs and the model calls (card P2.4): the decoded [`Frame`] a
//! launch job reads, the [`Input`] slot it writes, and the [`WaitOnDrop`] guard that makes the
//! host wait for a stream unless the job handed its work off by event.
//!
//! Every stream that touched a frame or a slice is waited for before either is let go
//! (`engine.py`'s rule made a guard), or the job hands off by event and the same rule holds
//! on the device: the frame's stream waits for the readers' events before its stream-ordered free
//! ([`Frame::fence`]), and the slot goes back to the region behind the model's read of it
//! ([`Input`]'s drop).

use std::sync::{Arc, Mutex, PoisonError};

use gpu_frame::{DeviceBuf, DeviceRange, Event, Stream};

use crate::kernels::FrameRef;
use crate::models::{EventHandle, Handoff};

/// A decoded, oriented frame: interleaved RGB on the card, and the budget it holds.
pub struct Frame {
    buf: DeviceBuf,
    width: u32,
    height: u32,
    /// Events of other streams that read the frame and were not waited for by the host.
    fences: Mutex<Vec<Arc<Event>>>,
    // after `buf`: the bytes are freed (in order on their stream) before the budget is credited
    _hold: Box<dyn Send + Sync>,
}

impl Frame {
    /// The frame `buf` of `width` x `height`, which holds `hold` (its budget) until it is freed.
    pub(super) fn new(
        buf: DeviceBuf,
        (width, height): (u32, u32),
        hold: Box<dyn Send + Sync>,
    ) -> Self {
        Self {
            buf,
            width,
            height,
            fences: Mutex::default(),
            _hold: hold,
        }
    }

    /// A stream other than the frame's own reads it until `event`: the frame is not freed before.
    pub(super) fn fence(&self, event: Arc<Event>) {
        let mut fences = self.fences.lock().unwrap_or_else(PoisonError::into_inner);
        fences.retain(|e| !e.is_complete());
        fences.push(event);
    }
}

impl Drop for Frame {
    /// The buffer is freed in order on the stream it was allocated on; that stream first waits, on
    /// the device, for every reader on another stream that the host did not wait for.
    fn drop(&mut self) {
        let fences = std::mem::take(
            self.fences
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for event in fences {
            if let Err(e) = self.buf.stream().wait_event(&event) {
                tracing::error!("a frame's readers could not be waited for before its free: {e}");
            }
        }
    }
}

impl EventHandle for Event {
    fn raw_handle(&self) -> usize {
        self.as_usize()
    }

    fn wait_host(&self) -> Result<(), String> {
        self.synchronize().map_err(|e| e.to_string())
    }
}

impl DeviceRange for Frame {
    fn device_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

impl FrameRef for Frame {
    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }
}

/// Waits for a stream when dropped, unless the job handed its work off by event.
pub(super) struct WaitOnDrop(Arc<Stream>, bool);

impl WaitOnDrop {
    pub(super) fn new(stream: Arc<Stream>) -> Self {
        Self(stream, true)
    }

    /// The work was handed off: its readers wait for the event, not the host for the stream.
    pub(super) fn disarm(&mut self) {
        self.1 = false;
    }
}

impl Drop for WaitOnDrop {
    fn drop(&mut self) {
        if self.1 {
            let _ = self.0.synchronize();
        }
    }
}

/// One model input: its slice of the region and, with the body transport, the slice's bytes
/// copied to the host by the job that wrote it, after that job's stream wait (`with_body`).
pub struct Input {
    pub(super) slice: gpu_frame::Slice,
    pub(super) body: Option<bytes::Bytes>,
    /// Set when the job that wrote the slice handed its work off by event instead of waiting for
    /// its stream: the model's stream waits for it, and the slot goes back to the region only
    /// once the model's read of it is done.
    pub(super) ready: Option<Arc<Handoff>>,
}

impl Input {
    /// A slot of the region, not written by a job that handed off by event.
    pub(super) fn new(slice: gpu_frame::Slice) -> Self {
        Self {
            slice,
            body: None,
            ready: None,
        }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        if let Some(gate) = self.ready.as_ref().and_then(|h| h.slot_gate()) {
            self.slice.release_after(gate);
        }
    }
}

impl DeviceRange for Input {
    fn device_addr(&self) -> u64 {
        self.slice.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.slice.byte_len()
    }
}
