// SPDX-License-Identifier: AGPL-3.0-or-later
//! `vprep_letterbox_u8`: up to eight model-input canvases from one interleaved RGB frame in a single
//! launch (plan 06 K4b). The canvas of a detector is a planar `u8` tensor `[3][height][width]` whose
//! window holds the frame resampled and whose rest is a constant, which the frame engine made with
//! a fill and the two passes `resample_h` and `resample_v` of `crates/frame_engine/kernels/prep.cu`
//! (the encoded values only; the linear-light pair stays there for the stored renditions). The bytes
//! here are those bytes.
//!
//! A thread owns one canvas pixel. Outside the window it writes the fill. Inside, it adds, over the
//! at most `kmax` source rows its output row reads, each row's horizontal sum (over the at most
//! `kmax` source columns of its output column; a column outside the frame adds nothing, a row
//! outside it contributes a zero) times the row's weight, every product folded into its sum with
//! a fused multiply-add in ascending order as the two passes do, then rounds half to even and clamps
//! to `0..=255`, NaN to 0.
//!
//! The weight sets are the packed blobs the frame engine caches: `first i32[n] | count i32[n] |
//! weights f32[n * kmax]`, indexed by the output column (or row) of the window. A canvas is described
//! by [`CANVAS_WORDS`] 64-bit words.

use cuda_device::{kernel, thread};

use super::to_u8;

/// Threads along the x axis of a block; the launcher mirrors this value
/// (`tests/kernel_abi.rs` keeps the two equal).
pub const BLOCK_THREADS: usize = 128;
/// 64-bit words that describe one canvas: the destination address of the first plane, the bytes from
/// a plane to the next (signed), the canvas width and height (rows are `width` bytes), the window
/// `left, top, width, height`, the fill byte, the frame rectangle's `x0, y0`, and for each axis the
/// weight set's address, its output count and its `kmax`.
pub const CANVAS_WORDS: usize = 17;

/// The canvases of one launch. Launch `ceil(widest / BLOCK_THREADS)` by `tallest` by `canvases`
/// blocks of [`BLOCK_THREADS`] threads, one z layer per canvas; a thread past its canvas's size
/// returns. `descriptors` holds `canvases * CANVAS_WORDS` words. The frame is `frame_w x frame_h`
/// interleaved RGB.
#[kernel]
pub fn vprep_letterbox_u8(frame: *const u8, frame_w: i32, frame_h: i32, descriptors: &[u64]) {
    let d = thread::blockIdx_z() as usize * CANVAS_WORDS;
    let (width, height) = (descriptors[d + 2] as usize, descriptors[d + 3] as usize);
    let cx = thread::blockIdx_x() as usize * BLOCK_THREADS + thread::threadIdx_x() as usize;
    let cy = thread::blockIdx_y() as usize;
    if cx >= width || cy >= height {
        return;
    }
    let (plane, base) = (descriptors[d + 1] as i64, descriptors[d] as usize);
    let (left, top) = (descriptors[d + 4] as usize, descriptors[d + 5] as usize);
    let (win_w, win_h) = (descriptors[d + 6] as usize, descriptors[d + 7] as usize);
    let at = cy * width + cx;
    let fill = descriptors[d + 8] as u8;
    let (mut l0, mut l1, mut l2) = (fill, fill, fill);
    if cx >= left && cx < left + win_w && cy >= top && cy < top + win_h {
        let (ox, oy) = (cx - left, cy - top);
        let (x0, y0) = (descriptors[d + 9] as i64, descriptors[d + 10] as i64);
        let (kx, ky) = (descriptors[d + 13] as usize, descriptors[d + 16] as usize);
        let (nx, ny) = (descriptors[d + 12] as usize, descriptors[d + 15] as usize);
        let (xset, yset) = (descriptors[d + 11] as usize, descriptors[d + 14] as usize);
        // SAFETY: the launcher checks that each set is `n` firsts, `n` counts and `n * kmax`
        // weights, that `ox < win_w = nx` and `oy < win_h = ny`, and that the frame holds
        // `frame_w * frame_h * 3` bytes; a source row or column is read only inside the frame.
        unsafe {
            let (xfirst, xcount) = (xset as *const i32, (xset + 4 * nx) as *const i32);
            let xweight = (xset + 8 * nx) as *const f32;
            let (yfirst, ycount) = (yset as *const i32, (yset + 4 * ny) as *const i32);
            let yweight = (yset + 8 * ny) as *const f32;
            let (first_col, cols) = (*xfirst.add(ox) as i64, *xcount.add(ox) as usize);
            let (first_row, rows) = (*yfirst.add(oy) as i64, *ycount.add(oy) as usize);
            let (mut a0, mut a1, mut a2) = (0.0f32, 0.0f32, 0.0f32);
            let mut r = 0;
            while r < rows {
                let sy = y0 + first_row + r as i64;
                let (mut h0, mut h1, mut h2) = (0.0f32, 0.0f32, 0.0f32);
                if sy >= 0 && sy < i64::from(frame_h) {
                    let row = frame.add(sy as usize * frame_w as usize * 3);
                    let mut c = 0;
                    while c < cols {
                        let sx = x0 + first_col + c as i64;
                        if sx >= 0 && sx < i64::from(frame_w) {
                            let wk = *xweight.add(ox * kx + c);
                            let p = row.add(sx as usize * 3);
                            h0 = wk.mul_add(f32::from(*p), h0);
                            h1 = wk.mul_add(f32::from(*p.add(1)), h1);
                            h2 = wk.mul_add(f32::from(*p.add(2)), h2);
                        }
                        c += 1;
                    }
                }
                let wr = *yweight.add(oy * ky + r);
                a0 = wr.mul_add(h0, a0);
                a1 = wr.mul_add(h1, a1);
                a2 = wr.mul_add(h2, a2);
                r += 1;
            }
            (l0, l1, l2) = (to_u8(a0), to_u8(a1), to_u8(a2));
        }
    }
    // SAFETY: the launcher checks that the canvas is `3 * width * height` bytes laid out by `plane`
    // from `base`; this thread owns pixel `at` of each plane.
    unsafe {
        *(base as *mut u8).add(at) = l0;
        *((base as i64 + plane) as usize as *mut u8).add(at) = l1;
        *((base as i64 + 2 * plane) as usize as *mut u8).add(at) = l2;
    }
}
