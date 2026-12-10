// SPDX-License-Identifier: AGPL-3.0-or-later
//! Video prep (plan 06 K4): a decoded frame to RGB ([`convert`], a port of
//! `crates/frame_engine/kernels/video.cu`) and a frame to model-input canvases ([`letterbox`], the
//! two passes of `prep.cu`'s resample); both write the same bytes as the code they replace. No tensor cores and no libdevice call, so every tier runs them.

pub mod convert;
pub mod letterbox;

/// `2^23 + 2^22`: added to a value of magnitude below `2^22` and subtracted again it rounds the value
/// to the nearest integer, ties to even, in the FP32 adder (an integer written without a library
/// call, so the area stays libdevice-free).
const ROUND_MAGIC: f32 = 12_582_912.0;

/// `v` clamped to `0..=255` and rounded to the nearest integer, ties to even; NaN is 0. Clamping
/// first gives what rounding first gives, because both bounds are integers.
#[inline(always)]
pub(crate) fn to_u8(v: f32) -> u8 {
    if !(v > 0.0) {
        0
    } else if v >= 255.0 {
        255
    } else {
        ((v + ROUND_MAGIC) - ROUND_MAGIC) as u8
    }
}
