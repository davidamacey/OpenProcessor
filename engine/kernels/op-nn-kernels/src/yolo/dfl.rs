// SPDX-License-Identifier: AGPL-3.0-or-later
//! Distribution focal loss decode: per box side, a softmax over `reg_max` bins and the expected
//! bin index, `sum_i i * softmax(x)_i` (`DFL` of Ultralytics' `nn/modules/block.py`, whose fixed
//! `arange` convolution is this sum in ascending order). Written from that module as one fused
//! kernel (yolo.cu's `k_softmax_ch` and `k_decode` are separate passes there).
//!
//! The YOLO26 end-to-end head has `reg_max = 1` and no DFL; the YOLO11 head (card P4.1) is the
//! caller. Input channel `side * reg_max + i` of a pixel is bin `i` of side `side`
//! (`left, top, right, bottom`); the output has the four expected distances.

use cuda_device::{DisjointSlice, kernel, thread};

/// One thread per `(pixel, side)`: the bins in ascending order, two passes for the maximum and
/// the sum as `softmax(dim=1)` does, then the expectation.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_dfl_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    pixels: u32,
    reg_max: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
) {
    let i = thread::index_1d().get();
    let (pixels, reg_max) = (pixels as usize, reg_max as usize);
    if i >= batch as usize * pixels * 4 {
        return;
    }
    let (side, rest) = (i % 4, i / 4);
    let (pixel, n) = (rest % pixels, rest / pixels);
    let bins = n * src_img as usize + pixel * src_pix as usize + side * reg_max;
    let mut largest = f32::NEG_INFINITY;
    let mut b = 0;
    while b < reg_max {
        largest = largest.max(src[bins + b]);
        b += 1;
    }
    let mut sum = 0.0f32;
    let mut b = 0;
    while b < reg_max {
        sum += (src[bins + b] - largest).exp();
        b += 1;
    }
    let mut expected = 0.0f32;
    let mut b = 0;
    while b < reg_max {
        expected += ((src[bins + b] - largest).exp() / sum) * b as f32;
        b += 1;
    }
    let at = n * dst_img as usize + pixel * dst_pix as usize + side;
    // SAFETY: `i` is below the output count the launcher sized `dst` for; this thread owns `at`.
    unsafe { *dst.as_mut_ptr().add(at) = expected };
}
