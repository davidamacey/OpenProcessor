// SPDX-License-Identifier: AGPL-3.0-or-later
//! NCHW and NHWC transposes: a pure gather, one thread per destination element.
//!
//! The batch size is not a parameter: the launcher checks both buffers hold `n * c * h * w`
//! elements, and a thread's batch index follows from its position.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::Act;

/// `dst[n][h][w][c] = src[n][c][h][w]`, one thread per element of the NHWC destination.
#[inline(always)]
fn to_nhwc<A: Act>(src: &[A], dst: &mut DisjointSlice<A>, c: u32, h: u32, w: u32) {
    let (c, h, w) = (c as usize, h as usize, w as usize);
    let i = thread::index_1d().get();
    if let Some(slot) = dst.get_mut(thread::index_1d()) {
        let (channel, rest) = (i % c, i / c);
        let (x, rest) = (rest % w, rest / w);
        let (y, n) = (rest % h, rest / h);
        *slot = src[((n * c + channel) * h + y) * w + x];
    }
}

/// `dst[n][c][h][w] = src[n][h][w][c]`, one thread per element of the NCHW destination.
#[inline(always)]
fn to_nchw<A: Act>(src: &[A], dst: &mut DisjointSlice<A>, c: u32, h: u32, w: u32) {
    let (c, h, w) = (c as usize, h as usize, w as usize);
    let i = thread::index_1d().get();
    if let Some(slot) = dst.get_mut(thread::index_1d()) {
        let (x, rest) = (i % w, i / w);
        let (y, rest) = (rest % h, rest / h);
        let (channel, n) = (rest % c, rest / c);
        *slot = src[((n * h + y) * w + x) * c + channel];
    }
}

/// NCHW to NHWC over FP16 values.
#[kernel]
pub fn elementwise_nchw_to_nhwc_f16(
    src: &[u16],
    mut dst: DisjointSlice<u16>,
    c: u32,
    h: u32,
    w: u32,
) {
    to_nhwc(src, &mut dst, c, h, w);
}

/// NCHW to NHWC over FP32 values.
#[kernel]
pub fn elementwise_nchw_to_nhwc_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    c: u32,
    h: u32,
    w: u32,
) {
    to_nhwc(src, &mut dst, c, h, w);
}

/// NHWC to NCHW over FP16 values.
#[kernel]
pub fn elementwise_nhwc_to_nchw_f16(
    src: &[u16],
    mut dst: DisjointSlice<u16>,
    c: u32,
    h: u32,
    w: u32,
) {
    to_nchw(src, &mut dst, c, h, w);
}

/// NHWC to NCHW over FP32 values.
#[kernel]
pub fn elementwise_nhwc_to_nchw_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    c: u32,
    h: u32,
    w: u32,
) {
    to_nchw(src, &mut dst, c, h, w);
}
