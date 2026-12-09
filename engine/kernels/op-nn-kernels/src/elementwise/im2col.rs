// SPDX-License-Identifier: AGPL-3.0-or-later
//! The convolution operand of an NHWC input, tap-major.
//!
//! `dst[(n, oh, ow)][(ky, kx, c)] = src[n][oh * sh + ky * dh - ph][ow * sw + kx * dw - pw][c]`,
//! zero where the tap falls outside the image: a matrix of `n * oh * ow` rows and `kh * kw * c`
//! columns, the order of an `[o][ky][kx][c]` weight matrix, so a convolution is one GEMM of the
//! two. Each tap is a contiguous run of `c` channels, so reads and writes coalesce.
//!
//! The same layout as the sibling transcription project's `wenc_im2col1` ("tap-major"), widened
//! to two dimensions, strides, padding and dilation.

use cuda_device::{DisjointSlice, device, kernel, thread};

use crate::common::Act;

/// One thread per element of `dst`; `oh` and `ow` are the output size the launcher computed.
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
#[device]
fn run<A: Act>(
    src: &[A],
    dst: &mut DisjointSlice<A>,
    h: u32,
    w: u32,
    c: u32,
    kh: u32,
    kw: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
    oh: u32,
    ow: u32,
) {
    let (h, w, c) = (h as usize, w as usize, c as usize);
    let (kh, kw) = (kh as usize, kw as usize);
    let (oh, ow) = (oh as usize, ow as usize);
    let i = thread::index_1d().get();
    if let Some(slot) = dst.get_mut(thread::index_1d()) {
        let columns = kh * kw * c;
        let (row, column) = (i / columns, i % columns);
        let (channel, tap) = (column % c, column / c);
        let (ky, kx) = (tap / kw, tap % kw);
        let (x_out, rest) = (row % ow, row / ow);
        let (y_out, n) = (rest % oh, rest / oh);
        let y = (y_out * stride_h as usize + ky * dilation_h as usize) as i64 - pad_h as i64;
        let x = (x_out * stride_w as usize + kx * dilation_w as usize) as i64 - pad_w as i64;
        *slot = if y >= 0 && (y as usize) < h && x >= 0 && (x as usize) < w {
            src[((n * h + y as usize) * w + x as usize) * c + channel]
        } else {
            A::store(0.0)
        };
    }
}

/// im2col over FP16 values.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn elementwise_im2col_f16(
    src: &[u16],
    mut dst: DisjointSlice<u16>,
    h: u32,
    w: u32,
    c: u32,
    kh: u32,
    kw: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
    oh: u32,
    ow: u32,
) {
    run(
        src, &mut dst, h, w, c, kh, kw, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        oh, ow,
    );
}

/// im2col over FP32 values.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn elementwise_im2col_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    h: u32,
    w: u32,
    c: u32,
    kh: u32,
    kw: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
    oh: u32,
    ow: u32,
) {
    run(
        src, &mut dst, h, w, c, kh, kw, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        oh, ow,
    );
}
