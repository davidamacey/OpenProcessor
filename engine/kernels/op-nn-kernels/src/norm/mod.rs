// SPDX-License-Identifier: AGPL-3.0-or-later
//! Row reductions: layer norm, L2 normalisation, softmax, arg-max and top-k, and the compaction of
//! the rows of a matrix whose key column is at or above a floor ([`rows`]), and the per-image flag of a
//! non-finite value ([`finite`]).
//!
//! One thread block per row of a row-major `[rows, d]` matrix ([`layernorm`], [`l2`], [`softmax`],
//! `select::norm_argmax_{f16,f32}`), blocks of [`ROW_THREADS`] threads (the narrow arg-max
//! `select::norm_argmax_small_f32` is one thread per row instead). A reduction keeps a row in one
//! block with a fixed order (strided partial sums per thread, then an xor butterfly inside each
//! warp and across the warps), so a row's result does not depend on how many rows share the
//! launch: batch invariance by construction.

pub mod finite;
pub mod l2;
pub mod layernorm;
pub mod rows;
pub mod select;
pub mod softmax;

/// Threads per block of every kernel in this area; the launcher uses exactly this many, and the
/// host emulation (`gpu_nn::reference::emulate`) assumes it.
pub const ROW_THREADS: usize = 256;
