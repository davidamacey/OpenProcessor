//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch size
//! (plan section 6.3). The planner is `gpu_nn`'s, shared by every family: [`arena`] packs the FP32
//! program and [`arena_fp16`] the FP16 form of it (two bytes for what the tensor-core kernels touch,
//! four for the FP32 island, plus the casts' scratch).

pub use gpu_nn::net::fp16::Precision;
pub use gpu_nn::net::session::{arena, arena_fp16};
