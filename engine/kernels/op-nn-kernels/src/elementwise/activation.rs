// SPDX-License-Identifier: AGPL-3.0-or-later
//! Activations in place: ReLU, SiLU and PReLU.
//!
//! The arithmetic is FP32 and an FP16 store rounds once. ReLU only compares, so it is bit-exact
//! in both precisions; it keeps a NaN and a `-0.0` as they are, as `max(x, 0)` of ONNX's `Relu`
//! does for a NaN and PyTorch's `relu` does for both.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::Act;

/// `f` over one element, written back as `A`; a thread past the buffer does nothing.
#[inline(always)]
fn map_in_place<A: Act>(x: &mut DisjointSlice<A>, f: impl Fn(f32) -> f32) {
    if let Some(slot) = x.get_mut(thread::index_1d()) {
        *slot = A::store(f((*slot).load()));
    }
}

#[inline(always)]
fn relu(value: f32) -> f32 {
    if value < 0.0 { 0.0 } else { value }
}

/// `x / (1 + e^-x)`, the FP32 expression of `torch.nn.SiLU`.
#[inline(always)]
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// `x` where it is not negative, `x * slope` where it is. `channel` is
/// `(i / plane) % channels`: `plane` is `H * W` for NCHW and 1 for a channels-last layout.
#[inline(always)]
fn prelu<A: Act>(x: &mut DisjointSlice<A>, slope: &[A], plane: u32, channels: u32) {
    let i = thread::index_1d().get();
    if let Some(slot) = x.get_mut(thread::index_1d()) {
        let value = (*slot).load();
        let channel = (i / plane as usize) % channels as usize;
        *slot = A::store(if value < 0.0 {
            value * slope[channel].load()
        } else {
            value
        });
    }
}

/// ReLU in place over FP16 values; one thread per element.
#[kernel]
pub fn elementwise_relu_f16(mut x: DisjointSlice<u16>) {
    map_in_place(&mut x, relu);
}

/// ReLU in place over FP32 values; one thread per element.
#[kernel]
pub fn elementwise_relu_f32(mut x: DisjointSlice<f32>) {
    map_in_place(&mut x, relu);
}

/// SiLU in place over FP16 values; one thread per element.
#[kernel]
pub fn elementwise_silu_f16(mut x: DisjointSlice<u16>) {
    map_in_place(&mut x, silu);
}

/// SiLU in place over FP32 values; one thread per element.
#[kernel]
pub fn elementwise_silu_f32(mut x: DisjointSlice<f32>) {
    map_in_place(&mut x, silu);
}

/// PReLU in place over FP16 values with one FP16 slope per channel (`channels` slopes).
///
/// The launcher checks `slope` holds `channels` values and `plane * channels` divides `x`.
#[kernel]
pub fn elementwise_prelu_f16(mut x: DisjointSlice<u16>, slope: &[u16], plane: u32, channels: u32) {
    prelu(&mut x, slope, plane, channels);
}

/// PReLU in place over FP32 values with one FP32 slope per channel.
#[kernel]
pub fn elementwise_prelu_f32(mut x: DisjointSlice<f32>, slope: &[f32], plane: u32, channels: u32) {
    prelu(&mut x, slope, plane, channels);
}
