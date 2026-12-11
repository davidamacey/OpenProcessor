// SPDX-License-Identifier: AGPL-3.0-or-later
//! The pooling window in FP16: `conv_window_f32` of the `conv` area with FP16 storage.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::{Act, f32_of, split};

/// A `kh x kw` window moved by `(sy, sx)` over an FP16 map: its maximum (`mode` 0; a position past
/// the end is skipped, a NaN is kept) or its mean (`mode` 1, over the positions inside the map, as
/// `count_include_pad = 0`; the sum is FP32 over exact FP16 inputs, in window order, and is
/// rounded once). A 1 x 1 window is a strided pick. The launcher passes the output size `oh x ow`.
/// Launch: one thread per output element, `c` fastest.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn ocr16_window_f16(
    src: &[u16],
    mut dst: DisjointSlice<u16>,
    batch: u32,
    h: u32,
    width: u32,
    c: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    oh: u32,
    ow: u32,
    mode: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
) {
    let i = thread::index_1d().get();
    let (c, ow, oh) = (c as usize, ow as usize, oh as usize);
    if i >= batch as usize * oh * ow * c {
        return;
    }
    let (ch, x, y, n) = split(i, c, ow, oh);
    let (h, width) = (h as usize, width as usize);
    let mut best = f32::NEG_INFINITY;
    let mut winner = <u16 as Act>::store(f32::NEG_INFINITY);
    let mut sum = 0.0f32;
    let mut count = 0u32;
    let mut dy = 0;
    while dy < kh as usize {
        let mut dx = 0;
        while dx < kw as usize {
            let (iy, ix) = (y * sy as usize + dy, x * sx as usize + dx);
            if iy < h && ix < width {
                let e = src[n * src_img as usize + (iy * width + ix) * src_pix as usize + ch];
                let v = f32_of(e);
                if v > best || v.is_nan() {
                    best = v;
                    winner = e;
                }
                sum += v;
                count += 1;
            }
            dx += 1;
        }
        dy += 1;
    }
    let value = if mode == 0 {
        winner
    } else {
        <u16 as Act>::store(sum / count as f32)
    };
    // SAFETY: the thread index is below the output count the launcher sized `dst` for; this thread
    // owns the element `(n, y, x, ch)` of the view.
    unsafe {
        *dst.as_mut_ptr()
            .add(n * dst_img as usize + (y * ow + x) * dst_pix as usize + ch) = value;
    }
}
