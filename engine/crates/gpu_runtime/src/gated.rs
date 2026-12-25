//! The cudakit and cudarc calls that must take turns with a stream capture.
//!
//! A capture and a context-wide call (a whole-context synchronize, a library handle) cannot overlap in
//! one process ([`gpu_ctx_gate`]): the call is refused or the capture is invalidated. Five calls of the
//! engine do one, directly or inside the library, so they go through here and nowhere else (the
//! guard test `gpu_ctx_gate/tests/call_sites.rs` fails on a raw call in product source):
//!
//! * [`open_runtime`]: `cudakit::Runtime::open` makes a new cudarc context object, whose first
//!   stream synchronizes the context (cudarc 0.19.10 `CudaContext::new_stream`);
//! * [`new_stream`]: the same call on a context object of the caller's own;
//! * [`prepare`]: `Gpu::prepare` creates the cuBLAS or cuBLASLt handle and its workspace, which
//!   invalidated a capture on another thread when measured (cuDNN's handle goes through the same call and was not measured: the card's host has no cuDNN);
//! * `close_runtime`: dropping a runtime that prepared cuBLAS handles waits for the context;
//! * [`capture_nonempty`]: the capture itself, which holds the gate until the graph is made, or the
//!   capture that failed is ended.
//!
//! Docs read: CUDA Programming Guide, "Stream Capture", "Prohibited and Unhandled Operations";
//! cudakit 0.3.0 `Gpu::capture` and `Runtime::open`; cudarc 0.19.10 `CudaContext::new_stream`.

use std::sync::Arc;

use cudakit::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureStatus};
use cudakit::cudarc::driver::{CudaContext, CudaStream, DriverError};
use cudakit::{Error, Gpu, Graph, KernelArea, Library, Options, Runtime};

/// Opens `ordinal` and its kernel runtime, with no capture running in the process.
///
/// # Errors
///
/// cudakit's, as `Runtime::open`.
pub fn open_runtime<K: KernelArea>(ordinal: usize, options: Options) -> Result<Runtime<K>, Error> {
    gpu_ctx_gate::context_wide(|| Runtime::open(ordinal, options))
}

/// A stream of `context`, made with no capture running in the process.
///
/// # Errors
///
/// The driver's, as `CudaContext::new_stream`.
pub fn new_stream(context: &Arc<CudaContext>) -> Result<Arc<CudaStream>, DriverError> {
    gpu_ctx_gate::context_wide(|| context.new_stream())
}

/// Loads `library` on `gpu` and makes its handle, with no capture running in the process.
///
/// # Errors
///
/// cudakit's, as `Gpu::prepare`.
pub fn prepare(gpu: &Gpu, library: Library) -> Result<(), Error> {
    gpu_ctx_gate::context_wide(|| gpu.prepare(library))
}

/// Drops `runtime`, with no capture running in the process.
///
/// Destroying the cuBLAS and cuBLASLt handles of a runtime that prepared them waits for the context,
/// which invalidated a capture on another thread when measured (a runtime without libraries drops
/// without effect). The engine keeps its runtimes for its life, so no serving path drops one; a
/// caller that ends a runtime while models may load goes through here.
#[cfg(any(test, feature = "test-support"))]
pub fn close_runtime<K: KernelArea>(runtime: Runtime<K>) {
    gpu_ctx_gate::context_wide(|| drop(runtime));
}

/// The times [`end_left_open`] asks. Each time ends the capture or takes one error cudarc had
/// stored; another thread may store one between two calls, so once is not enough.
const END_TRIES: usize = 4;

/// Ends a capture that `open` still finds with `end`, and hands back an error `open` returned
/// instead of its answer: cudarc gives an error another call had stored before it asks the driver.
/// `end` may be stopped by such an error too, so `open` is asked again after it.
fn end_left_open<E>(
    mut open: impl FnMut() -> Result<bool, E>,
    mut end: impl FnMut(),
) -> Result<(), E> {
    let mut stored = Ok(());
    for _ in 0..END_TRIES {
        match open() {
            Ok(false) => break,
            Ok(true) => end(),
            Err(error) => stored = Err(error),
        }
    }
    stored
}

/// Ends the capture that `Gpu::capture` left open on its stream. It does when `enqueue` panics, and
/// when another call's error is stored on the context object: cudarc's `end_capture` returns that
/// error before it asks the driver. A stream left capturing refuses every later use, and makes every
/// whole-context synchronize of the process illegal.
struct EndsCapture<'a>(&'a Arc<CudaStream>);

impl Drop for EndsCapture<'_> {
    fn drop(&mut self) {
        let stream = self.0;
        let stored = end_left_open(
            || {
                let status = stream.capture_status()?;
                Ok(status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
            },
            // The abandoned graph is dropped. Why it was abandoned is already the caller's error or
            // panic, so the answer of this call is not kept.
            || drop(stream.end_capture(CUgraphInstantiate_flags(0))),
        );
        // A stored error belongs to a call before this one: the next call still has to see it.
        stream.context().record_err(stored);
    }
}

/// Captures what `enqueue` queues on `gpu`'s stream, with no context-wide call running in the process.
///
/// The capture is ended, inside the gate, before this returns or unwinds, whatever `enqueue` did: a
/// capture that failed leaves the stream usable for the next one.
///
/// # Safety
///
/// As [`Gpu::capture_nonempty`]: the buffers the capture touches stay allocated at their captured
/// addresses for every replay, no other thread uses the stream during the capture, and a queued
/// replay finishes before the buffers go.
///
/// # Errors
///
/// `enqueue`'s error, or cudakit's, including an empty capture.
#[expect(unsafe_code, reason = "stream capture is cudakit's unsafe call")]
pub unsafe fn capture_nonempty<E: From<Error>>(
    gpu: &Gpu,
    enqueue: impl FnOnce() -> Result<(), E>,
) -> Result<Graph, E> {
    gpu_ctx_gate::capture(|| {
        // Dropped on this thread, which began the capture, and before the gate opens.
        let _ends = EndsCapture(gpu.stream());
        // SAFETY: the caller's contract is cudakit's, unchanged.
        unsafe { gpu.capture_nonempty(enqueue) }
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::end_left_open;

    /// A stream as cudarc shows it: either call returns the stored error, once, before it does
    /// anything.
    #[derive(Default)]
    struct Stream {
        capturing: Cell<bool>,
        stored: Cell<Option<&'static str>>,
        /// Stored by another thread once the status has been asked.
        stored_after_status: Cell<Option<&'static str>>,
        ends: Cell<usize>,
    }

    impl Stream {
        fn end_left_open(&self) -> Result<(), &'static str> {
            end_left_open(
                || {
                    if let Some(error) = self.stored.take() {
                        return Err(error);
                    }
                    self.stored.set(self.stored_after_status.take());
                    Ok(self.capturing.get())
                },
                || {
                    self.ends.set(self.ends.get() + 1);
                    if self.stored.take().is_none() {
                        self.capturing.set(false);
                    }
                },
            )
        }
    }

    #[test]
    fn a_capture_already_ended_is_left_alone_and_a_stored_error_is_handed_back() {
        for (stored, want) in [
            (None, Ok(())),
            (Some("a failed free"), Err("a failed free")),
        ] {
            let stream = Stream::default();
            stream.stored.set(stored);
            assert_eq!(stream.end_left_open(), want);
            assert_eq!(stream.ends.get(), 0);
        }
    }

    #[test]
    fn a_capture_left_open_is_ended_whenever_an_error_is_stored() {
        let stored = Some("a failed free");
        for (before, between, ends) in [
            (None, None, 1),
            (stored, None, 1),
            (None, stored, 2),
            (stored, stored, 2),
        ] {
            let stream = Stream::default();
            stream.capturing.set(true);
            stream.stored.set(before);
            stream.stored_after_status.set(between);
            assert_eq!(stream.end_left_open().err(), before);
            assert!(!stream.capturing.get(), "{before:?}, {between:?}");
            assert_eq!(stream.ends.get(), ends, "{before:?}, {between:?}");
        }
    }
}
