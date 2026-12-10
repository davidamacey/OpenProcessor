// SPDX-License-Identifier: AGPL-3.0-or-later
//! A decoded video frame to interleaved RGB: the two kernels `vprep_nv12_rgb_u8` and
//! `vprep_p016_rgb_u8` (plan 06 K4a), a port of `crates/frame_engine/kernels/video.cu` that gives
//! the same bytes.
//!
//! The planes are the ones NVDEC wrote: luma, then interleaved Cb Cr at half the width and height,
//! one byte (NV12) or one little-endian 16-bit sample with the value in the high bits (P016) per
//! sample. The output pixel `(ox, oy)` is the pixel of the cut-out turned clockwise by `turns`
//! quarter turns; the chroma is interpolated bilinearly at the sample positions of the unrotated
//! picture, then the pixel is converted in FP32 and rounded to nearest even.
//!
//! The arithmetic is `video.cu`'s as compiled (its cubin has the same fused multiply-adds): the
//! chroma blend and the luma and chroma offsets are exact in FP32 for any input (samples times
//! weights of two fractional bits), the scalings `(luma - offset) * mul` are a subtraction then a
//! multiplication, and each colour is `y + coefficient * chroma` with the product not rounded
//! first, the green one the fused chain `(y - gu * cb) - gv * cr`. `gpu_nn::reference::vprep` is the
//! host form.
//!
//! A frame turned a quarter or three quarters is read by threads along a source row (the grid's x
//! axis follows the output's rows then), so the luma loads of a warp are contiguous; the 3-byte
//! stores are then the strided ones.

use cuda_device::{kernel, thread};

use super::to_u8;

/// Threads along the x axis of a block; the launcher mirrors this value
/// (`tests/kernel_abi.rs` keeps the two equal).
pub const BLOCK_THREADS: usize = 128;

/// One plane sample as FP32: a byte, or 16 bits.
trait Sample: Copy {
    /// The scale from the sample to the 8-bit range: 1, or 1 / 256 for the high-bits 16-bit form.
    const SCALE: f32;

    /// The sample at element `index` of the row starting `byte` bytes into `planes`.
    ///
    /// # Safety
    ///
    /// The element must lie inside the planes.
    unsafe fn load(planes: *const u8, byte: usize, index: usize) -> f32;
}

impl Sample for u8 {
    const SCALE: f32 = 1.0;

    #[inline(always)]
    unsafe fn load(planes: *const u8, byte: usize, index: usize) -> f32 {
        // SAFETY: the caller keeps the element inside the planes.
        f32::from(unsafe { *planes.add(byte + index) })
    }
}

impl Sample for u16 {
    const SCALE: f32 = 1.0 / 256.0;

    #[inline(always)]
    unsafe fn load(planes: *const u8, byte: usize, index: usize) -> f32 {
        // SAFETY: the caller keeps the element inside the planes; rows are 2-byte aligned.
        f32::from(unsafe { *planes.add(byte).cast::<u16>().add(index) })
    }
}

/// The source pixel, in the cut-out, of output pixel `(ox, oy)`: the cut rotated clockwise by
/// `turns` quarter turns.
#[inline(always)]
fn source_of(ox: i32, oy: i32, turns: i32, cut_w: i32, cut_h: i32) -> (i32, i32) {
    match turns {
        1 => (oy, cut_h - 1 - ox),
        2 => (cut_w - 1 - ox, cut_h - 1 - oy),
        3 => (cut_w - 1 - oy, ox),
        _ => (ox, oy),
    }
}

/// Clamps `v` to `0..=hi`.
#[inline(always)]
fn clamp_to(v: i32, hi: i32) -> i32 {
    if v < 0 {
        0
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// One chroma component (`k` 0 Cb, 1 Cr) bilinearly interpolated from the four samples at the two
/// rows and two columns (the offsets of the first of each pair of components).
///
/// # Safety
///
/// The four samples must lie inside the planes.
#[inline(always)]
unsafe fn blend<T: Sample>(
    planes: *const u8,
    (row0, row1): (usize, usize),
    (col0, col1): (usize, usize),
    (wx, wy): (f32, f32),
    k: usize,
) -> f32 {
    // SAFETY: the caller keeps the samples inside the planes.
    let (a, b, d, e) = unsafe {
        (
            T::load(planes, row0, col0 + k),
            T::load(planes, row0, col1 + k),
            T::load(planes, row1, col0 + k),
            T::load(planes, row1, col1 + k),
        )
    };
    let t0 = a * (1.0 - wx) + b * wx;
    let t1 = d * (1.0 - wx) + e * wx;
    t0 * (1.0 - wy) + t1 * wy
}

/// The geometry and the colour coefficients of one conversion, in the kernels' parameter order.
#[derive(Clone, Copy)]
struct Convert {
    pitch: i32,
    chroma_offset: i64,
    coded_w: i32,
    coded_h: i32,
    left: i32,
    top: i32,
    cut_w: i32,
    cut_h: i32,
    turns: i32,
    out_w: i32,
    out_h: i32,
    y_off: f32,
    y_mul: f32,
    c_mul: f32,
    rv: f32,
    gu: f32,
    gv: f32,
    bu: f32,
}

#[inline(always)]
fn planes_to_rgb<T: Sample>(planes: *const u8, dst: *mut u8, c: Convert) {
    // A quarter or three quarters of a turn swaps which output axis the warp's lanes walk.
    let along =
        thread::blockIdx_x() as i32 * thread::blockDim_x() as i32 + thread::threadIdx_x() as i32;
    let across = thread::blockIdx_y() as i32;
    let (ox, oy) = if c.turns & 1 == 1 {
        (across, along)
    } else {
        (along, across)
    };
    if ox >= c.out_w || oy >= c.out_h {
        return;
    }
    let (sx, sy) = source_of(ox, oy, c.turns, c.cut_w, c.cut_h);
    let (ax, ay) = (c.left + sx, c.top + sy);
    let pitch = c.pitch as usize;

    // SAFETY (every load below): the launcher's contract is that the planes hold `coded_h` luma
    // rows and `ceil(coded_h / 2)` chroma rows of `pitch` bytes at `chroma_offset`, the cut lies
    // inside the coded picture, and the chroma indices are clamped to the half-size plane.
    let luma = unsafe { T::load(planes, ay as usize * pitch, ax as usize) };
    let y = (luma * T::SCALE - c.y_off) * c.y_mul;

    // The sample positions of the unrotated picture: `(a + 0.5) * 0.5 - 0.5` is `a / 2 - 0.25`, whose
    // floor is `(a - 1) >> 1` and whose fraction is 0.75 for an even `a` and 0.25 for an odd one,
    // exactly what the FP32 expression gives for every coordinate below 2^22.
    let (cw, ch) = ((c.coded_w + 1) / 2, (c.coded_h + 1) / 2);
    let (x0, y0) = ((ax - 1) >> 1, (ay - 1) >> 1);
    let wx = if ax & 1 == 0 { 0.75 } else { 0.25 };
    let wy = if ay & 1 == 0 { 0.75 } else { 0.25 };
    let (x1, y1) = (clamp_to(x0 + 1, cw - 1), clamp_to(y0 + 1, ch - 1));
    let (x0, y0) = (clamp_to(x0, cw - 1), clamp_to(y0, ch - 1));
    let base = c.chroma_offset as usize;
    let rows = (base + y0 as usize * pitch, base + y1 as usize * pitch);
    let cols = (2 * x0 as usize, 2 * x1 as usize);
    // SAFETY: as above.
    let (cb_raw, cr_raw) = unsafe {
        (
            blend::<T>(planes, rows, cols, (wx, wy), 0),
            blend::<T>(planes, rows, cols, (wx, wy), 1),
        )
    };
    let cb = (cb_raw * T::SCALE - 128.0) * c.c_mul;
    let cr = (cr_raw * T::SCALE - 128.0) * c.c_mul;

    let r = cr.mul_add(c.rv, y);
    let g = (-cr).mul_add(c.gv, (-cb).mul_add(c.gu, y));
    let b = cb.mul_add(c.bu, y);
    let at = (oy as usize * c.out_w as usize + ox as usize) * 3;
    // SAFETY: `(ox, oy)` is inside the `out_w x out_h` output, which the launcher sized for
    // three bytes a pixel, and this thread owns them.
    unsafe {
        *dst.add(at) = to_u8(r);
        *dst.add(at + 1) = to_u8(g);
        *dst.add(at + 2) = to_u8(b);
    }
}

macro_rules! convert_entry {
    ($name:ident, $sample:ty) => {
        /// A decoded frame to interleaved RGB. Launch: `ceil(n / BLOCK_THREADS)` by `m` blocks of
        /// `BLOCK_THREADS` threads with `n x m` the output's width by height (the output's height by
        /// width for a quarter or three quarters of a turn).
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            planes: *const u8,
            dst: *mut u8,
            pitch: i32,
            chroma_offset: i64,
            coded_w: i32,
            coded_h: i32,
            left: i32,
            top: i32,
            cut_w: i32,
            cut_h: i32,
            turns: i32,
            out_w: i32,
            out_h: i32,
            y_off: f32,
            y_mul: f32,
            c_mul: f32,
            rv: f32,
            gu: f32,
            gv: f32,
            bu: f32,
        ) {
            planes_to_rgb::<$sample>(
                planes,
                dst,
                Convert {
                    pitch,
                    chroma_offset,
                    coded_w,
                    coded_h,
                    left,
                    top,
                    cut_w,
                    cut_h,
                    turns,
                    out_w,
                    out_h,
                    y_off,
                    y_mul,
                    c_mul,
                    rv,
                    gu,
                    gv,
                    bu,
                },
            );
        }
    };
}

convert_entry!(vprep_nv12_rgb_u8, u8);
convert_entry!(vprep_p016_rgb_u8, u16);
