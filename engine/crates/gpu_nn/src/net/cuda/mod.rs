//! The device runner: issues the launchers of [`crate::kernels`] for a [`super::Program`] on the arena
//! offsets of a memory plan, one arena allocation for the whole session.
//!
//! It is the GPU twin of [`super::host`]: the same views, the same offsets, the same order of
//! steps. Three layers, so everything that can be proved without a card is:
//!
//! - [`lower`] (safe, tested on any machine) turns a program, a plan and a batch size into a
//!   [`LaunchPlan`]: one [`Op`] per step with the byte span of every view it reads or writes and
//!   the strides the launcher takes, and the list of distinct spans ([`Pools`]).
//! - `views` (the only `unsafe` of the module) makes one device slice per span at its address
//!   in the arena. A concatenation is several channel ranges of one buffer, so a step's views
//!   overlap in address; cudarc's safe `CudaSlice::slice` / `slice_mut` cannot lend a read view and
//!   a write view of one allocation at once, so each span is its own slice made from a raw device
//!   pointer (`CudaStream::upgrade_device_ptr`) and given back with `CudaSlice::leak` instead of
//!   being freed. Its invariant, enforced before any slice exists: every span lies inside the
//!   arena allocation and is aligned for its element type; [`super::Program::validate`] proved every view
//!   lies inside its buffer and [`lower`] checked every buffer lies inside the arena.
//! - [`Runner`] and [`Bound`] launch the ops: the `conv`, `yolo` and `norm` launchers and, once the runner
//!   has `with_transformer` (the `gelu`, `attn` and `elementwise` launchers), `with_linear` (the cuBLASLt products),
//!   `with_obb` (the oriented-box area) or `with_clip` (the CLIP family's `clip` area), which check
//!   every view against the shape before they launch.
//!
//! One stream runs a session (cudakit's `Gpu` stream of the runtime the session was loaded on; the
//! engine opens one runtime per session, so two models never share a stream), so the order of the
//! ops is the order of the work, whatever the aliasing of the slices. `graph` captures one graph
//! per batch size at load and replays it (card P2.3); the weights are replayed through aliases on
//! the session's own stream. The FP16 programs (the `convmma` kernels) are lowered by `lower16`
//! from an [`crate::net::fp16::Fp16Program`] and run by the same `Bound` and graphs; the casts set
//! one overflow word per image, and [`PrecisionSessions`] fails the images that flagged a value
//! FP16 cannot hold ([`PrecisionError::NonFinite`]).
//!
//! Docs read: cudarc 0.19.10 `driver::safe::core` (`CudaSlice`, `CudaView`, `CudaStream::
//! upgrade_device_ptr` ("Useful in conjunction with `CudaSlice::leak()`"), `CudaSlice::leak`,
//! `CudaSlice::transmute`, `DevicePtr` and `DevicePtrMut` ("ensure `stream` waits for any previous
//! writes")), cudakit 0.3.0 `Runtime`, `Gpu` and `KernelArea`.
//!
//! Shape of the session after sam3rs `src/cuda/gpu.rs` (one stream, private pool) as the card
//! names it, which is not on this host; the sibling engine's `ot-engine-gpu/src/cuda.rs` (stream
//! owned by the device, every copy and launch on it, a `// SAFETY:` note per call) was read in its
//! place.

mod anchor;
mod clip;
mod clip_ops;
mod dual;
mod face_ops;
mod fuse16;
mod fused_ops;
mod graph;
mod heads;
pub mod lower;
mod lower16;
mod lower_vit;
mod nms;
mod op_info;
mod run;
mod run16;
mod run_heads;
mod run_ops;
mod segpose;
mod seq16;
mod suppression;
mod transformer;
mod trunk;
mod values_ops;
#[expect(
    unsafe_code,
    reason = "slices at raw device addresses and an f32 reading of weight bytes; invariant in the module docs"
)]
mod views;

pub use anchor::AnchorOp;
pub use clip_ops::{EotOp, GatherOp, ScaleOp};
pub use dual::{
    CompactOutcome, FP16_NON_FINITE, LoadReport, Model, Outcome, PendingRun, PrecisionError,
    PrecisionSessions, SessionOptions, SessionShape, Started, resident_weights,
    session_arena_bytes, shared_arena_bytes,
};
pub use face_ops::PreluOp;
pub use fused_ops::{DwPairOp, GateConvOp, PointwiseOp, SeGateOp};
pub use graph::{
    BatchOutOfRange, CapturedSession, EagerRule, Launched, LoadCounts, PerBatch, ReadMode,
    graphs_captured,
};
pub use heads::{AvgPoolOp, DflOp, ObbDecodeOp, ObbNmsOp, SoftmaxOp};
pub use lower::{
    AttnOp, ConvOp, DecodeOp, FirstOp, GeluOp, L2NormOp, LaunchPlan, LayerNormOp, LinearOp,
    LowerError, MaxBlurOp, Op, Operand, PoolOp, Pools, RopeOp, RowsOp, Rw, SdpaOp, Span, Spans,
    TransposeOp, WindowOp, launches,
};
pub use lower16::{CastOp, ConvMmaOp, ConvT2MmaOp, TileChoice, launches_fp16};
pub use nms::{BoxDecodeOp, NmsOp};
pub use run::{
    BestRead, Bound, CompactRead, Completion, Consumed, CudaRunError, DeviceArena, DeviceInput,
    DeviceSource, ImageRows, KeptRows, Read, Readback, ReadyEvent, RowsRead, RowsReadSpec, Runner,
    expect_total,
};
pub use segpose::{ConvT2Op, KeypointsOp, MasksOp, RowsExtraOp};
pub use suppression::SuppressionSlot;
pub use trunk::{
    Bindings, ContextKey, ContextLayout, LayoutError, ShapeProfile, ShapeSpec, SharedSizes, Trunk,
    TrunkBuffers, TrunkError, TrunkLayout, TrunkLoad, TrunkOutput, TrunkRead, TrunkSession,
    TrunkSessionError, TrunkWeights, bind_batches, bind_contexts, check_scratch_alignment,
};
pub use values_ops::LoadOp;
