// SPDX-License-Identifier: AGPL-3.0-or-later
//! The per-channel product that applies a squeeze-excite gate to a feature map.
//!
//! A squeeze-excite block is the global average pool (`yolo_avgpool_f32`), two 1x1 convolutions on
//! the `[1][c]` result (the `conv` area, ReLU then sigmoid) and `clip_scale_f32`.

use cuda_device::{DisjointSlice, kernel, thread};

/// `x[image][pixel][channel] *= gate[image][channel]`, in place. One thread per element over a
/// 1-D grid covering `batch * pixels * c` threads.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn clip_scale_f32(
    mut x: DisjointSlice<f32>,
    gate: &[f32],
    batch: u32,
    pixels: u32,
    c: u32,
    pix: u32,
    img: u32,
    gate_img: u32,
) {
    let i = thread::index_1d().get();
    let (c, pixels) = (c as usize, pixels as usize);
    if i >= batch as usize * pixels * c {
        return;
    }
    let (channel, rest) = (i % c, i / c);
    let (pixel, image) = (rest % pixels, rest / pixels);
    let wanted = gate[image * gate_img as usize + channel];
    // SAFETY: the launcher checks `x` covers `batch` images of `pixels` pixels of `c` channels at
    // these strides; this thread owns element `at`.
    unsafe {
        let slot = x
            .as_mut_ptr()
            .add(image * img as usize + pixel * pix as usize + channel);
        *slot *= wanted;
    }
}
