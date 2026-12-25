//! What travels between the prep jobs and the model calls (card P2.4): the decoded [`Frame`] a
//! launch job reads and the [`Input`] slot it writes.
//!
//! Every stream that touched a frame or a slice is waited for before either is let go
//! (`engine.py`'s rule, made the [`gpu_frame::WaitOnDrop`] guard), or the job hands off by event and
//! the same rule holds on the device: the frame's stream waits for the readers' events before its
//! stream-ordered free ([`Frame::fence`]), and the slot goes back to the region behind its writer's
//! event and the model's read of it, whatever way the call ended ([`Input`]'s drop).

use std::sync::{Arc, Mutex, PoisonError};

use gpu_frame::{DeviceBuf, DeviceRange, Event};

use crate::admission::FrameHold;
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
    hold: Box<dyn FrameHold>,
}

impl Frame {
    /// The frame `buf` of `width` x `height`, which holds `hold` (its budget) until it is freed.
    pub(super) fn new(
        buf: DeviceBuf,
        (width, height): (u32, u32),
        hold: Box<dyn FrameHold>,
    ) -> Self {
        Self {
            buf,
            width,
            height,
            fences: Mutex::default(),
            hold,
        }
    }

    /// Lowers the budget the frame holds to `bytes`: the decode's own memory is no longer in use.
    pub(super) fn shrink_hold(&mut self, bytes: u64) {
        self.hold.shrink_to(bytes);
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

    fn is_complete(&self) -> bool {
        Self::is_complete(self)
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

/// One model input: its slot of the input arena.
pub struct Input {
    pub(super) slice: gpu_frame::InputSlot,
    /// Set when the job that wrote the slice handed its work off by event instead of waiting for
    /// its stream: the model's stream waits for it, and the slot goes back to the region only
    /// once that event and the model's read of it are done.
    pub(super) ready: Option<Arc<Handoff>>,
}

impl Input {
    /// A slot of the arena, not written by a job that handed off by event.
    pub(super) fn new(slice: gpu_frame::InputSlot) -> Self {
        Self { slice, ready: None }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        if let Some(handoff) = &self.ready {
            self.slice.release_after(handoff.slot_gate());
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
