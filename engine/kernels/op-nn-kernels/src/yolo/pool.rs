// SPDX-License-Identifier: AGPL-3.0-or-later
//! Max pool 5x5 (stride 1, padding 2) and nearest-neighbour upsample by 2.
//!
//! Both are pure data movement and comparison, so they are bit-exact against any reference.
//! The pool pads with `-inf`, as `torch.nn.MaxPool2d` does, and keeps a NaN. Written from
//! PyTorch's semantics as one thread per output element over strided views; the tuned versions
//! of yolo.cu's `k_maxpool5` and `k_upsample2` (<https://github.com/Soju06/yolo.cu>, MIT) are the
//! card of the FP16 path (P2.3), not copied here.

use cuda_device::{DisjointSlice, kernel, thread};

/// The pool's side and half side.
const K: usize = 5;
const HALF: usize = K / 2;

/// `max` over the 5x5 window around `(y, x)`, `-inf` outside the image, a NaN propagated.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_maxpool5_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    c: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
) {
    let i = thread::index_1d().get();
    let (h, width, c) = (h as usize, width as usize, c as usize);
    if i >= batch as usize * h * width * c {
        return;
    }
    let (ch, rest) = (i % c, i / c);
    let (x, rest) = (rest % width, rest / width);
    let (y, n) = (rest % h, rest / h);
    let mut best = f32::NEG_INFINITY;
    let mut dy = 0;
    while dy < K {
        let mut dx = 0;
        while dx < K {
            let (iy, ix) = ((y + dy) as i64 - HALF as i64, (x + dx) as i64 - HALF as i64);
            if iy >= 0 && (iy as usize) < h && ix >= 0 && (ix as usize) < width {
                let v = src[n * src_img as usize
                    + (iy as usize * width + ix as usize) * src_pix as usize
                    + ch];
                if v > best || v.is_nan() {
                    best = v;
                }
            }
            dx += 1;
        }
        dy += 1;
    }
    let at = n * dst_img as usize + (y * width + x) * dst_pix as usize + ch;
    // SAFETY: `i` is below the output count the launcher sized `dst` for, so `at` is in bounds;
    // this thread owns that element.
    unsafe { *dst.as_mut_ptr().add(at) = best };
}

/// `dst[2y + a][2x + b] = src[y][x]` for `a, b` in `0..2`: one thread per output element.
///
/// `h` and `width` are the *input* size; the output is `2h` by `2 * width`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_upsample2_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    c: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
) {
    let i = thread::index_1d().get();
    let (oh, ow, c) = (2 * h as usize, 2 * width as usize, c as usize);
    if i >= batch as usize * oh * ow * c {
        return;
    }
    let (ch, rest) = (i % c, i / c);
    let (x, rest) = (rest % ow, rest / ow);
    let (y, n) = (rest % oh, rest / oh);
    let v = src[n * src_img as usize + ((y / 2) * width as usize + x / 2) * src_pix as usize + ch];
    let at = n * dst_img as usize + (y * ow + x) * dst_pix as usize + ch;
    // SAFETY: as in `yolo_maxpool5_f32`.
    unsafe { *dst.as_mut_ptr().add(at) = v };
}
