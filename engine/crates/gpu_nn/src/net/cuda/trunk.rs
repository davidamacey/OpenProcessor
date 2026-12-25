//! A network whose trunk runs in another engine (`TensorRT`, plan 09 section 3) and whose tail runs
//! here: the trunk writes its output maps into the session's arena on the session's stream, and the
//! tail program ([`ProgramInput::Maps`](crate::net::ProgramInput)) decodes them.
//!
//! The engine is behind the [`Trunk`] trait, so this crate holds no FFI and the layout rules are
//! tested with a fake. [`layout`] is the arithmetic (the arena, the offsets, the bindings of every
//! `(shape, batch)` context); [`session`] is the device side: it binds the contexts and runs
//! `[trunk enqueue] + [non-finite guard] + [tail launches]` as one CUDA graph per context; [`pass`]
//! is that pass and when it is captured, after one eager run of it.
//!
//! Docs read: `TensorRT` 11.5 "Inference with CUDA Graphs" (`enqueueV3`
//! is capturable when the network has no CPU work in the pipeline; call it once after a shape
//! change before capturing; a graph is bound to the addresses of its context's tensors and device
//! memory; one execution context per captured graph) and `IExecutionContext::setTensorAddress`
//! (256-byte alignment); CUDA C++ Programming Guide, "CUDA Graphs", stream capture.

mod layout;
mod pass;
mod session;

use gpu_runtime::VramError;

use crate::net::BufferId;

pub use layout::{
    ContextLayout, LayoutError, ShapeSpec, SharedSizes, TrunkLayout, bind_batches, bind_contexts,
};
pub use session::{
    TrunkBuffers, TrunkLoad, TrunkRead, TrunkSession, TrunkSessionError, TrunkWeights,
    check_scratch_alignment,
};

/// One execution context of the engine: an input shape (an index into [`Trunk::shapes`]) at a
/// batch size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContextKey {
    /// The input shape.
    pub shape: usize,
    /// Images in the batch.
    pub batch: usize,
}

impl std::fmt::Display for ContextKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "shape {} at batch {}", self.shape, self.batch)
    }
}

/// What one output tensor of the engine is: the map it fills, a buffer of the tail program, NHWC
/// `f32`. The identity comes from the engine's own record (the cut tensor name the build wrote to
/// `engine.json`, mapped to a buffer id by the same lowering that made the tail), so two maps of
/// one size are never told apart by position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrunkOutput {
    /// The engine's name for the tensor.
    pub name: String,
    /// The buffer of the tail it fills.
    pub map: BufferId,
    /// Bytes of one image of it.
    pub bytes_per_image: u64,
}

/// One input shape of the engine: its optimisation profile, its input and its outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeProfile {
    /// The smallest batch the profile covers; the session serves from 1, so a profile above 1 is
    /// refused.
    pub min_batch: usize,
    /// The largest batch the profile covers.
    pub max_batch: usize,
    /// Bytes of one image of the engine's `uint8` input.
    pub input_bytes_per_image: usize,
    /// The output tensors, in the engine's order.
    pub outputs: Vec<TrunkOutput>,
}

/// The device addresses of one context, fixed before its graph is captured. Each is a multiple of
/// 256 ([`gpu_runtime::planner::ALIGNMENT`]) except the input, which is the start of an allocation
/// (cuMemAlloc aligns to at least 256).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bindings {
    /// The engine's `uint8` input: the session's input buffer.
    pub input: u64,
    /// Each output, in the engine's output order, at the offset of the map it declares.
    pub outputs: Vec<u64>,
    /// The engine's scratch (device memory the engine's context uses while it runs).
    pub scratch: u64,
}

/// Why the engine refused or failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TrunkError {
    /// The VRAM governor refused device memory the engine asked for while a context was bound.
    #[error("binding {key}: {source}")]
    Refused {
        /// The context.
        key: ContextKey,
        /// The governor's refusal.
        source: VramError,
    },
    /// The engine refused a binding (a context it cannot make, an address it cannot take).
    #[error("binding {key}: {reason}")]
    Bind {
        /// The context.
        key: ContextKey,
        /// The engine's reason.
        reason: String,
    },
    /// An enqueue failed.
    #[error("enqueue {key}: {reason}")]
    Enqueue {
        /// The context.
        key: ContextKey,
        /// The engine's reason.
        reason: String,
    },
}

/// The network trunk, as the session needs it. The frame engine implements it over `gpu_trt`.
///
/// The session calls [`Self::bind`] once per context before anything runs, then [`Self::enqueue`]
/// for a context once eagerly, again inside its stream capture (at load, or on the context's second
/// use), and no more: replays are graph launches that never come back here.
///
/// For the `TensorRT` implementation: a captured graph must hold every launch of the pass on the
/// session's one stream, so the engine must not use auxiliary streams while it is captured. Build the
/// contexts so that `setMaxAuxStreams(0)` holds for them (and `setAuxStreams` is not called with
/// streams of its own), or the capture fails or the graph forks work the session does not
/// wait for.
pub trait Trunk: Send {
    /// The input shapes, in the order of the session's tail programs.
    fn shapes(&self) -> &[ShapeProfile];

    /// Bytes of scratch the largest context needs.
    fn scratch_bytes(&self) -> u64;

    /// Fixes the addresses of `key`'s context. `stream` is the raw `CUstream` the session runs on:
    /// an engine that queues its optimisation-profile switch (`setOptimizationProfileAsync`) does
    /// it on that stream, so the switch is ordered with the enqueue and never races it.
    ///
    /// # Errors
    ///
    /// [`TrunkError::Refused`] when the VRAM governor refuses the engine memory,
    /// [`TrunkError::Bind`] when the engine refuses.
    fn bind(&mut self, key: ContextKey, at: &Bindings, stream: u64) -> Result<(), TrunkError>;

    /// Queues the trunk of `key` on `stream` (a raw `CUstream`): reads the bound input, writes the
    /// bound outputs.
    ///
    /// # Errors
    ///
    /// [`TrunkError::Enqueue`] when the engine fails; the session then synchronises its stream
    /// before it returns.
    fn enqueue(&mut self, key: ContextKey, stream: u64) -> Result<(), TrunkError>;
}
