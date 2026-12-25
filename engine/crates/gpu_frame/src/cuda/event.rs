//! The device event: the writer's side of a hand-off between streams.

use std::fmt;
use std::sync::Arc;

use cudakit::cudarc::driver::{CudaStream, result, sys};

use super::{Context, CudaError};

/// A device event on the context, recorded on a stream: the writer's side of a hand-off (card P2.4).
///
/// Another stream makes itself wait for it on the device ([`Stream::wait_event`](super::Stream::wait_event)) and the host can
/// ask whether its work is done without waiting ([`Event::is_complete`]). It is created without
/// timing, the cheaper kind (`CU_EVENT_DISABLE_TIMING`).
pub struct Event {
    pub(super) ctx: Arc<Context>,
    pub(super) raw: sys::CUevent,
}

// SAFETY: a CUevent is a driver handle the driver API accepts from any thread of the process; this
// type adds no state and destroys the handle once, on drop.
unsafe impl Send for Event {}
// SAFETY: as above; recording once and then querying, waiting on or synchronising an event from
// several threads is allowed by the driver.
unsafe impl Sync for Event {}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Event")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Event {
    /// Record an event after everything queued so far on `stream`, a stream another crate owns and
    /// hands over as cudarc's stream (the visual tracker's): the same event [`Stream::record`](super::Stream::record)
    /// makes, for a stream this crate did not create (`cuEventCreate` without timing, then
    /// `cuEventRecord`; CUDA Programming Guide 13.x, "Events").
    ///
    /// # Errors
    ///
    /// [`CudaError::Invalid`] when `stream` belongs to another context than `ctx`;
    /// [`CudaError::Driver`] when the context cannot be bound or the driver refuses the event.
    pub fn record_on(ctx: &Arc<Context>, stream: &CudaStream) -> Result<Self, CudaError> {
        if stream.context().cu_ctx() != ctx.inner.cu_ctx() {
            return Err(CudaError::invalid(
                "the stream belongs to another context than the event's",
            ));
        }
        Self::record_raw(ctx, stream.cu_stream())
    }

    /// Make `stream`, a stream another crate owns and hands over as cudarc's stream (the visual
    /// tracker's), wait on the device for the work this event recorded; the host does not wait.
    /// The same wait [`Stream::wait_event`](super::Stream::wait_event) makes, for a stream this crate did not create
    /// (`cuStreamWaitEvent` with flags 0; CUDA Driver API, "Stream Management"): the wait takes
    /// the event's state at the call, so the event may be dropped as soon as this returns.
    ///
    /// # Errors
    ///
    /// [`CudaError::Invalid`] when `stream` or this event belongs to another context than `ctx`;
    /// [`CudaError::Driver`] when the context cannot be bound or the driver refuses the wait.
    pub fn order(&self, ctx: &Arc<Context>, stream: &CudaStream) -> Result<(), CudaError> {
        let expected = ctx.inner.cu_ctx();
        if stream.context().cu_ctx() != expected || self.ctx.inner.cu_ctx() != expected {
            return Err(CudaError::invalid(
                "the stream and the event do not belong to the given context",
            ));
        }
        ctx.bind()?;
        // SAFETY: the event is live (owned by this value) and so is the stream (borrowed for the
        // call); both are of `ctx`, checked above, which is bound. The driver takes the event's
        // state in the call and keeps no pointer to the handle's owner after it returns.
        ctx.check("cuStreamWaitEvent", unsafe {
            result::stream::wait_event(
                stream.cu_stream(),
                self.raw,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        })
    }

    /// The one place an event is created and recorded: `cuEventCreate` without timing, then
    /// `cuEventRecord` after everything queued on `stream` so far. The caller has checked that
    /// `stream` belongs to `ctx`.
    pub(super) fn record_raw(ctx: &Arc<Context>, stream: sys::CUstream) -> Result<Self, CudaError> {
        ctx.bind()?;
        let raw = ctx.check(
            "cuEventCreate",
            result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING),
        )?;
        let event = Self {
            ctx: ctx.clone(),
            raw,
        };
        // SAFETY: the event was just created, and the caller keeps `stream` live for the call.
        ctx.check("cuEventRecord", unsafe {
            result::event::record(event.raw, stream)
        })?;
        Ok(event)
    }

    /// The handle as an integer, for a stage in another crate that makes its own stream wait on it.
    /// Valid while this value lives.
    pub fn as_usize(&self) -> usize {
        self.raw as usize
    }

    /// Whether every command recorded before the event has completed, asked without waiting. An
    /// error other than "not ready" counts as complete: a lost context frees nothing to protect.
    pub fn is_complete(&self) -> bool {
        if self.ctx.bind().is_err() {
            return true;
        }
        // SAFETY: the event is live (owned by this value).
        match unsafe { result::event::query(self.raw) } {
            Ok(()) => true,
            Err(e) => e.0 != sys::cudaError_enum::CUDA_ERROR_NOT_READY,
        }
    }

    /// Block until the event completes (the host-side wait of a consumer that cannot wait on the
    /// device).
    ///
    /// # Errors
    ///
    /// [`CudaError::Driver`] when the context cannot be bound or the wait fails.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.bind()?;
        // SAFETY: the event is live (owned by this value).
        self.ctx.check("cuEventSynchronize", unsafe {
            result::event::synchronize(self.raw)
        })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.ctx.bind().is_ok() {
            // SAFETY: the event is live and destroyed once; the driver releases it when the work it
            // marks completes, without blocking.
            let _ = unsafe { result::event::destroy(self.raw) };
        }
    }
}
