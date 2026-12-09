// SPDX-License-Identifier: AGPL-3.0-or-later
//! The 2x upsample of the prototype head (card P4.1, `Proto.upsample` of Ultralytics 8.4.220
//! `nn/modules/block.py`): `nn.ConvTranspose2d(c, c, 2, 2, 0, bias=True)`, no activation.
//!
//! Kernel side equals stride, so the output pixels `(2y + a, 2x + b)` are the input pixel `(y, x)`
//! times the 1x1 matrix of tap `(a, b)`: no two input pixels write the same output, nothing is
//! summed across pixels. The weights are `[a * 2 + b][oc][wc]` (`wc` the input-channel stride, the
//! channel count rounded up to a multiple of 8, the padding zero), the host's re-lay of the
//! checkpoint's `[ic][oc][a][b]`. One thread per output element, the channel sum in ascending
//! order, then the bias, as `conv_nhwc_f32` does.

use cuda_device::{DisjointSlice, kernel, thread};

/// `dst[2y + a][2x + b][o] = bias[o] + sum_c src[y][x][c] * weight[a * 2 + b][o][c]`.
///
/// `h` and `width` are the *input* size; the output is `2h` by `2 * width` pixels of `c_out`
/// channels. Launch: one thread per output element, `batch * 4 * h * width * c_out` threads.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_convt2_f32(
    src: &[f32],
    weight: &[f32],
    bias: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    c_in: u32,
    c_out: u32,
    wc: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
) {
    let i = thread::index_1d().get();
    let (oh, ow, c_out) = (2 * h as usize, 2 * width as usize, c_out as usize);
    if i >= batch as usize * oh * ow * c_out {
        return;
    }
    let (o, rest) = (i % c_out, i / c_out);
    let (x, rest) = (rest % ow, rest / ow);
    let (y, n) = (rest % oh, rest / oh);
    let tap = (y % 2) * 2 + x % 2;
    let (c_in, wc) = (c_in as usize, wc as usize);
    let s = n * src_img as usize + ((y / 2) * width as usize + x / 2) * src_pix as usize;
    let w = (tap * c_out + o) * wc;
    let mut acc = 0.0f32;
    let mut c = 0;
    while c < c_in {
        acc += src[s + c] * weight[w + c];
        c += 1;
    }
    // SAFETY: `i` is below the output count the launcher sized `dst` for, so the element
    // `(n, y, x, o)` of the view is in bounds; this thread owns it.
    unsafe {
        *dst.as_mut_ptr()
            .add(n * dst_img as usize + (y * ow + x) * dst_pix as usize + o) = acc + bias[o];
    }
}
