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
//! * [`capture_nonempty`]: the capture itself, which holds the gate until the graph is made.
//!
//! Docs read: CUDA Programming Guide, "Stream Capture", "Prohibited and Unhandled Operations";
//! cudakit 0.3.0 `Gpu::capture` and `Runtime::open`; cudarc 0.19.10 `CudaContext::new_stream`.

use std::sync::Arc;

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

/// Captures what `enqueue` queues on `gpu`'s stream, with no context-wide call running in the process.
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
    // SAFETY: the caller's contract is cudakit's, unchanged.
    gpu_ctx_gate::capture(|| unsafe { gpu.capture_nonempty(enqueue) })
}
