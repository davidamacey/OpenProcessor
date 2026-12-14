//! Parity measurement for GPU kernels and models, with no CUDA anywhere in its dependencies.
//!
//! One home for the arithmetic of "does this agree with the oracle", so a number means the same
//! thing in a kernel test, a model gate and the planted-defect checks (plan section 7, rungs 2 and
//! 3):
//!
//! - [`compare_f16`] and [`compare_f32`] give an [`Agreement`] (ulp distance, relative L2, max abs,
//!   differing share) and [`scaled_excess`] judges accumulated FP16 values against the terms they sum;
//! - [`ToleranceFile`] reads the per-kernel tolerance file: the six classes `exact`, `one_rounding`,
//!   `accumulation_order`, `fused`, `fp32_reduction` and `probability`, a row for every kernel (a
//!   kernel without one fails), and a `reason` for every row that loosens its class;
//! - [`Tolerance::check_planted`] and [`limit_from_figures`] carry the two margin rules: a limit is
//!   twice the largest of three figures, and a planted defect must miss its limit by at least
//!   [`PLANTED_MARGIN`].
//! - [`NpyArray`] reads the frozen golden tensors the Python oracles write (numpy `.npy`).
//! - [`bars`] holds the precision bars of the reduced-precision forms (`engine/kernels/precision_bars.toml`), read
//!   by the device tests and the real-weights judges;
//! - [`inputs`] reads the inputs of the device tests (a card, a model folder, a photo set) and fails
//!   a test whose input is missing, so that no device test returns early and passes.
//!
//! Source: `engine/crates/ot-whisper/src/parity/{metrics,tolerance,mod}.rs` and
//! `engine/crates/ot-nn/tests/kernel_numerics/main.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`), without its ASR token and report modules.

#![forbid(unsafe_code)]

pub mod bars;
mod error;
pub mod inputs;
mod metrics;
mod npy;
mod tolerance;

pub use error::ParityError;
pub use metrics::{Agreement, Scale, compare_f16, compare_f32, scaled_excess, ulp_distance_f16};
pub use npy::{MAX_NPY_BYTES, NpyArray, NpyData, NpyError};
pub use tolerance::{PLANTED_MARGIN, Tolerance, ToleranceFile, Verdict, limit_from_figures};
