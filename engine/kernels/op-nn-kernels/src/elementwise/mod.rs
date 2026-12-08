// SPDX-License-Identifier: AGPL-3.0-or-later
//! Element-wise kernels: epilogues, layout and im2col.
//!
//! - [`activation`]: ReLU, SiLU and PReLU in place.
//! - [`epilogue`]: per-channel bias and the residual add in place.
//! - [`layout`]: NCHW to NHWC and back.
//! - [`im2col`]: the convolution operand of an NHWC input.
//!
//! Every kernel is one thread per element over any 1-D grid that covers the buffer it writes, and
//! takes FP16 or FP32 storage through [`crate::common::Act`]. Elements, not packed pairs, so odd
//! feature-map sizes need no padding. A kernel indexes unchecked beyond the slice bounds Rust
//! adds; the launcher checks every buffer against the shape first.

pub mod activation;
pub mod epilogue;
pub mod im2col;
pub mod layout;
