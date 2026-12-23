//! TensorRT 11.5 engines inside the native engine (plan `docs/design/v080_rust/09_tensorrt_executor_plan.md`,
//! sections 3.3 to 3.6).
//!
//! - **The shim.** TensorRT exports no C ABI, so `shim/op_trt_shim.cpp` wraps the runtime's C++ classes
//!   in 24 C functions over opaque handles, compiled by build.rs against the vendored TensorRT 11.5
//!   headers (`include/`, Apache-2.0, tag v11.5). Nothing links `libnvinfer`.
//! - **The library.** [`Library::open`] loads `libnvinfer.so.11` from a directory at run time and refuses
//!   any major or minor other than the vendored headers' (11.5), naming both.
//! - **The objects.** [`Runtime`] (`IRuntime`, one per model, with its logger, error recorder and
//!   weights [`Allocator`] leased from the VRAM governor), [`Engine`] (`ICudaEngine`) and [`Context`]
//!   (`IExecutionContext` with user-managed scratch). Each holds what TensorRT requires it to outlive.
//!   Streams and device addresses are the caller's, as raw `u64` values; this crate holds no CUDA
//!   binding.
//! - **Failing closed.** A call fails when TensorRT answers failure or records an error meanwhile; the
//!   error names the call and carries TensorRT's codes and text ([`TrtError`]). Callbacks never unwind
//!   into C++.
//! - **Captures.** Making or destroying a TensorRT object takes turns with every CUDA stream capture of
//!   the process ([`gpu_ctx_gate::context_wide`]). `enqueueV3` and the setters before it are not
//!   gated: they run on the session's own stream, `enqueueV3` inside the capture itself.
//! - **Tests.** [`TrtApi`] is implemented by [`Library`] and by [`fake::FakeTrt`], which stands in for
//!   TensorRT at the level of the shim, so every rule above the FFI runs without a card or TensorRT.

#![deny(unsafe_code)]

pub mod allocator;
pub mod context;
pub mod engine;
pub mod errors;
pub mod fake;
#[expect(
    unsafe_code,
    reason = "the C ABI of the shim and the callbacks TensorRT calls are FFI"
)]
mod ffi;
#[expect(
    unsafe_code,
    reason = "opening libnvinfer and resolving its entry points is FFI"
)]
pub mod library;
pub mod runtime;

pub use allocator::{Allocator, DeviceBlock, DeviceMemory, MAX_ALIGNMENT};
pub use context::{ADDRESS_ALIGNMENT, Context, DEVICE_MEMORY_ALIGNMENT};
pub use engine::{DataType, Engine, IoMode, IoTensor, Profile, ProfileShape, TensorFormat};
pub use errors::{AllocError, ErrorCode, Recorded, RecordedError, TrtError};
pub use library::{LIBRARY_FILE, Library, TrtVersion};
pub use runtime::{Logger, Runtime, Severity};

/// A TensorRT runtime library: [`Library`] for the real one, [`fake::FakeTrt`] for tests. Sealed: the
/// operations behind it are this crate's.
pub trait TrtApi: ffi::ShimSource + Send + Sync + 'static {
    /// The library's version.
    fn version(&self) -> TrtVersion;
}
