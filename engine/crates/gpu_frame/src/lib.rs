//! The general part of the native frame engine: nothing here knows the plan, the wire, a branch
//! or a product kernel (plan 17 section 2.0).
//!
//! | Plan 17 item | Here |
//! |---|---|
//! | `Lanes::decode` | [`nvjpeg::Lanes::decode`], [`nvjpeg::Lane::decode`] |
//! | `FramePool::alloc` | [`frame_pool::FramePool::alloc`] |
//! | `Admission::admit` | [`budget::Admission::admit`] |
//! | `Region::slice` | [`input_arena::InputArena::slice`], [`input_arena::InputArena::slice_blocking`] |
//! | `Kernels::load`, `Module::launch` | [`kernels::Kernels::load`], [`kernels::Module::launch`] |
//! | `ModelCalls::infer` | [`model_calls::ModelCalls::infer`], filled by the engine's in-process runtime |
//!
//! Under them: [`cuda`] (context, streams, copies, errors with their fault class), [`pool`]
//! (OS-thread pools with panic isolation and cancellation at the hand-off) and
//! [`input_arena::free_list`] (first fit, coalescing). Every `unsafe` block is in `cuda.rs`,
//! `nvjpeg/ffi.rs` or `input_arena.rs`.
//!
//! CUDA and nvJPEG are loaded at run time; nothing is linked at build time, so the crate
//! builds and its tests run on a machine without a GPU.

pub mod budget;
pub mod cuda;
pub mod frame_pool;
pub mod input_arena;
pub mod kernels;
pub mod model_calls;
pub mod nvjpeg;
pub mod pool;

pub use budget::{
    Admission, AdmitError, ByteCount, CapExceeded, Charge, DeviceCap, OverloadCause, Permit,
};
pub use cuda::{Context, CudaError, DeviceRange, Event, Fault, PinnedBuf, Stream, device_identity};
pub use frame_pool::{AllocError, DeviceBuf, FramePool};
pub use input_arena::free_list::{GATE_POLL, Gate, Refused, SlabState, SliceError};
pub use input_arena::{InputArena, InputSlot};
pub use kernels::{ArchImages, Kernel, KernelArg, KernelError, Kernels, LaunchConfig, Module};
pub use model_calls::{CallError, InferCall, InputTensor, ModelCalls, OutputTensor};
pub use nvjpeg::{
    Backend, Chroma, DecodeError, Decoded, DeviceFrame, EncodeError, Encoder, Encoders, Lane, Lanes,
};
pub use pool::{CancelToken, JobError, JobHandle, PoolError, WorkerPool};
// The video service's names until its card side takes the new ones (the next commit).
pub use input_arena::{InputArena as Region, InputSlot as Slice};
