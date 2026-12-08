// SPDX-License-Identifier: AGPL-3.0-or-later
//! Bias and residual adds in place.
//!
//! One FP32 addition of two FP16 (or FP32) values rounded once to the storage type is the
//! correctly rounded sum (a double rounding through FP32 is innocuous for the sum of two FP16
//! values, and FP64 for two FP32), so both kernels are bit-exact against the f64 reference.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::Act;

/// `x[i] += bias[(i / plane) % channels]`; `plane` is `H * W` for NCHW and 1 for a channels-last
/// layout or a matrix whose columns are the channels.
#[inline(always)]
fn bias<A: Act>(x: &mut DisjointSlice<A>, bias: &[A], plane: u32, channels: u32) {
    let i = thread::index_1d().get();
    if let Some(slot) = x.get_mut(thread::index_1d()) {
        let channel = (i / plane as usize) % channels as usize;
        *slot = A::store((*slot).load() + bias[channel].load());
    }
}

/// `x[i] += residual[i]`.
#[inline(always)]
fn residual<A: Act>(x: &mut DisjointSlice<A>, residual: &[A]) {
    let i = thread::index_1d().get();
    if let Some(slot) = x.get_mut(thread::index_1d()) {
        *slot = A::store((*slot).load() + residual[i].load());
    }
}

/// Per-channel bias add in place over FP16 values.
///
/// The launcher checks `bias` holds `channels` values and `plane * channels` divides `x`.
#[kernel]
pub fn elementwise_bias_f16(
    mut x: DisjointSlice<u16>,
    bias_values: &[u16],
    plane: u32,
    channels: u32,
) {
    bias(&mut x, bias_values, plane, channels);
}

/// Per-channel bias add in place over FP32 values.
#[kernel]
pub fn elementwise_bias_f32(
    mut x: DisjointSlice<f32>,
    bias_values: &[f32],
    plane: u32,
    channels: u32,
) {
    bias(&mut x, bias_values, plane, channels);
}

/// Residual add in place over FP16 values: `x = x + r`. The launcher checks `r` is as long as `x`.
#[kernel]
pub fn elementwise_residual_f16(mut x: DisjointSlice<u16>, r: &[u16]) {
    residual(&mut x, r);
}

/// Residual add in place over FP32 values: `x = x + r`.
#[kernel]
pub fn elementwise_residual_f32(mut x: DisjointSlice<f32>, r: &[f32]) {
    residual(&mut x, r);
}
