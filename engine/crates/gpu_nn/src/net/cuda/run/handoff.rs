//! The event hand-off between the stage that wrote a model's input and the model's stream
//! (card P2.4, plan 6.1 "device-to-device hand-off by event").
//!
//! A writer (`prep.cu` on a launch thread's stream) records an event after it filled an input slot;
//! the model's stream waits for it on the device ([`ReadyEvent`], `cuStreamWaitEvent`), so the host
//! never blocks between the two. When the model has queued its copy out of the slot it records a
//! second event on its own stream and hands it back ([`Consumed`]): the slot is not the writer's to
//! reuse until that event is complete.
//!
//! Docs read: cudarc 0.19.10 `driver::result::stream::wait_event` and `CudaStream::{wait,
//! record_event}`, `CudaEvent::is_complete`; the CUDA driver API, "Event Management" and "Stream
//! Management" (`cuStreamWaitEvent`: the wait takes the event's state at the call, so the event
//! may be destroyed once the call returned).

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

/// A device event a writer recorded, as its raw handle: valid for the life of the writer's
/// handle that lent it, which outlives the model call that waits on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadyEvent(usize);

impl ReadyEvent {
    /// The event whose `CUevent` handle is `raw`.
    ///
    /// # Safety
    ///
    /// `raw` is a live `CUevent` of the engine's context, and stays live until the model's stream
    /// has enqueued its wait (the model call it travels with has not ended).
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "a raw CUevent handle: the caller promises it is live, which is why the function is unsafe"
    )]
    pub unsafe fn from_raw(raw: usize) -> Self {
        Self(raw)
    }

    /// The `CUevent` handle.
    #[must_use]
    pub fn raw(self) -> usize {
        self.0
    }
}

/// Whether the device work behind an event is done; asked without waiting.
pub trait Completion: Send + Sync {
    /// True once every command recorded before the event has completed.
    fn is_complete(&self) -> bool;
}

/// Where the model leaves the event of its read of a slot: set once the copy out of the slot is
/// queued, it completes when the slot's bytes are no longer needed.
#[derive(Default)]
pub struct Consumed(Mutex<Option<Arc<dyn Completion>>>);

impl Consumed {
    /// An empty place: the model has not queued its read yet.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The model queued its read of the slot; `done` completes when the read has.
    pub fn queued(&self, done: Arc<dyn Completion>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(done);
    }

    /// The event of the read, once queued; `None` while the model has not read the slot (or never
    /// will: the call failed first), in which case the slot has no reader.
    #[must_use]
    pub fn completion(&self) -> Option<Arc<dyn Completion>> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl fmt::Debug for Consumed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Consumed")
            .field("queued", &self.completion().is_some())
            .finish()
    }
}

impl PartialEq for Consumed {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for Consumed {}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    struct Flag(AtomicBool);

    impl Completion for Flag {
        fn is_complete(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
    }

    #[test]
    fn a_slot_nobody_read_has_no_event_and_a_read_slot_reports_when_it_is_done() {
        let consumed = Consumed::new();
        assert!(consumed.completion().is_none());
        let flag = Arc::new(Flag(AtomicBool::new(false)));
        consumed.queued(flag.clone());
        let done = consumed.completion().expect("queued");
        assert!(!done.is_complete());
        flag.0.store(true, Ordering::SeqCst);
        assert!(done.is_complete());
    }

    #[test]
    #[expect(
        unsafe_code,
        reason = "the handle is only compared, never given to the driver"
    )]
    fn a_ready_event_is_its_handle() {
        // SAFETY: the value is only compared, never given to the driver.
        let e = unsafe { ReadyEvent::from_raw(0x10) };
        assert_eq!(e.raw(), 0x10);
        assert_eq!(e, e);
    }
}
