// SPDX-License-Identifier: AGPL-3.0-or-later
//! Global average pool (`nn.AdaptiveAvgPool2d(1)`), the pooling of the classification head's tail
//! (K13, Ultralytics 8.4.220 `nn/modules/head.py` `Classify.forward`: `Conv`, pool, flatten, `Linear`,
//! `softmax(1)`; the `Conv` is the conv area's, the `Linear` is cuBLASLt and the softmax the `norm`
//! area's).
//!
//! One thread per `(image, channel)`: the pixels are summed in order and divided once by their
//! count, so neighbouring threads read neighbouring channels of one pixel (coalesced).

use cuda_device::{DisjointSlice, kernel, thread};

/// `dst[n][0][c] = mean over the pixels of src[n][pixel][c]`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_avgpool_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    pixels: u32,
    c: u32,
    src_pix: u32,
    src_img: u32,
    dst_img: u32,
) {
    let i = thread::index_1d().get();
    let (pixels, c) = (pixels as usize, c as usize);
    if i >= batch as usize * c {
        return;
    }
    let (ch, n) = (i % c, i / c);
    let mut sum = 0.0f32;
    let mut p = 0;
    while p < pixels {
        sum += src[n * src_img as usize + p * src_pix as usize + ch];
        p += 1;
    }
    // SAFETY: `i` is below the `batch * c` outputs the launcher sized `dst` for; this thread owns
    // its element `n * dst_img + ch`.
    unsafe { *dst.as_mut_ptr().add(n * dst_img as usize + ch) = sum / pixels as f32 };
}
