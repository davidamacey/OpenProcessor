// SPDX-License-Identifier: AGPL-3.0-or-later
//! The first layer from planar `uint8` pixels: the bodies of `conv_first_u8_f32` and
//! `convmma_first_u8_f16` (plan 06 K1). One signature serves both precisions; see
//! `common::first_u8_entry!`.
//!
//! The value of a pixel is its byte over 255 (with `centred`, `(2 b - 255) / 510`): one correctly
//! rounded FP32 division, done once per byte value into a 256-entry table in shared memory. The
//! sum at an output element adds the products of the taps in the order kernel row, kernel column,
//! channel, each with one fused multiply-add (`fma.rn.f32`, `f32::mul_add`) starting from `+0.0`,
//! and a tap outside the image adds nothing at all. That is exactly what the kernel did when every
//! thread divided its own bytes and let the compiler contract `acc += v * w`, so the output is
//! bit-identical; `gpu_nn::reference::conv::first_u8_fused` is its host form and
//! `tests/fixtures/first_u8` holds the golden bytes of the old kernel.
//!
//! Two paths, chosen by the kernel side `k`, never by data:
//!
//! - **3 x 3 (every network's stem but the patch embedding of a vision transformer):** a warp is 32
//!   output channels of one pixel at a time, a lane per channel. The 27 bytes of the pixel's window
//!   are loaded once by the warp (lane `j` takes tap `j / 3`, channel `j % 3`), turned into values
//!   through the table, and each lane takes the 27 values in turn with a shuffle. Weights sit in
//!   registers (loaded once per strip of [`STRIP`] pixels from a shared tile), and the lanes of a
//!   warp store 32 consecutive channels of a pixel, which is coalesced. Loads fall 32 times and
//!   there is no division.
//! - **Any other `k`:** one thread per output element as before, with the table and the explicit
//!   fused multiply-add (large `k` has too many taps for registers and the patch embedding has
//!   hundreds of channels, which a lane per channel would waste).

use cuda_device::{DisjointSlice, thread, warp};

use crate::common::{Act, activate, split};

/// Threads per block of the 3 x 3 path (four warps); the launcher mirrors this value
/// (`tests/kernel_abi.rs` keeps the two equal).
pub const STRIP_THREADS: usize = 128;
/// Pixels one warp takes in a row.
pub const STRIP: usize = 32;
/// Output channels one block covers: one per lane.
pub const CHANNELS: usize = 32;
/// Entries of the pixel table.
pub const TABLE: usize = 256;
/// Taps of a 3 x 3 kernel over 3 channels: the products one output adds.
pub const TAPS: usize = 27;
/// Floats of the weight tile of the 3 x 3 path: [`TAPS`] per channel of a block.
pub const TILE: usize = CHANNELS * TAPS;
/// Warps per block of the 3 x 3 path.
const WARPS: usize = STRIP_THREADS / 32;

/// The input coordinate of output coordinate `o` at kernel tap `t`, or `None` outside `0..size`.
///
/// 32-bit arithmetic on purpose: the 64-bit `a - b` of two widened `u32` came out of both ptxas
/// versions tried (the builder's 13.0.88 and the driver's JIT) with a high word of all ones when `b`
/// was zero, which made every tap of a layer without padding fall outside the image. The launcher
/// refuses shapes whose coordinates do not fit `i32`.
#[inline(always)]
fn coordinate(o: usize, t: u32, (stride, pad, size): (u32, u32, u32)) -> Option<usize> {
    let v = (o as u32 * stride + t) as i32 - pad as i32;
    if v >= 0 && (v as u32) < size {
        Some(v as usize)
    } else {
        None
    }
}

/// The scalars of a first-layer launch, in the kernel's parameter order.
#[derive(Clone, Copy)]
pub struct First {
    /// Images.
    pub batch: u32,
    /// Input height.
    pub h: u32,
    /// Input width.
    pub width: u32,
    /// The weights' channel stride.
    pub wc: u32,
    /// Output height.
    pub oh: u32,
    /// Output width.
    pub ow: u32,
    /// Output channels.
    pub oc: u32,
    /// Kernel side.
    pub k: u32,
    /// Stride.
    pub stride: u32,
    /// Padding.
    pub pad: u32,
    /// Elements between two output pixels.
    pub dst_pix: u32,
    /// Elements between two output images.
    pub dst_img: u32,
    /// The activation code.
    pub act: u32,
    /// Non-zero: pixels read as `(2 b - 255) / 510`.
    pub centred: u32,
}

/// Fills the 256-entry table of pixel values: the byte over 255, or centred.
#[inline(always)]
fn fill_table(table: *mut f32, centred: bool) {
    let (tid, threads) = (
        thread::threadIdx_x() as usize,
        thread::blockDim_x() as usize,
    );
    let mut b = tid;
    while b < TABLE {
        let byte = b as f32;
        let value = if centred {
            (byte * 2.0 - 255.0) / 510.0
        } else {
            byte / 255.0
        };
        // SAFETY: `b < TABLE`, the table's length, and each entry is written by one thread.
        unsafe { *table.add(b) = value };
        b += threads;
    }
}

/// The first layer, whichever path `g.k` takes. Every thread of the block calls it (it has
/// barriers).
///
/// `table` points at [`TABLE`] floats and `tile` at [`TILE`] floats of shared memory.
#[inline(always)]
pub fn run<W: Act, O: Act>(
    src: &[u8],
    weight: &[W],
    bias: &[f32],
    dst: &mut DisjointSlice<O>,
    g: First,
    (table, tile): (*mut f32, *mut f32),
) {
    fill_table(table, g.centred != 0);
    thread::sync_threads();
    if g.k == 3 {
        strips(src, weight, bias, dst, g, (table, tile));
    } else {
        elements(src, weight, bias, dst, g, table);
    }
}

/// One thread per output element: the sum of the present kernel with the table's values and
/// explicit fused multiply-adds.
#[inline(always)]
fn elements<W: Act, O: Act>(
    src: &[u8],
    weight: &[W],
    bias: &[f32],
    dst: &mut DisjointSlice<O>,
    g: First,
    table: *mut f32,
) {
    let i = thread::blockIdx_x() as usize * thread::blockDim_x() as usize
        + thread::threadIdx_x() as usize;
    let (oc, ow, oh) = (g.oc as usize, g.ow as usize, g.oh as usize);
    if i >= g.batch as usize * oh * ow * oc {
        return;
    }
    let (o, x, y, n) = split(i, oc, ow, oh);
    let k = g.k as usize;
    let (h, width, wc) = (g.h as usize, g.width as usize, g.wc as usize);
    let plane = h * width;
    let base = o * k * k * wc;
    let mut acc = 0.0f32;
    let mut ky = 0;
    while ky < k {
        let mut kx = 0;
        while kx < k {
            let at = (
                coordinate(y, ky as u32, (g.stride, g.pad, g.h)),
                coordinate(x, kx as u32, (g.stride, g.pad, g.width)),
            );
            if let (Some(iy), Some(ix)) = at {
                let s = n * 3 * plane + iy * width + ix;
                let wt = base + (ky * k + kx) * wc;
                let mut c = 0;
                while c < 3 {
                    let byte = src[s + c * plane] as usize;
                    // SAFETY: `byte` is at most 255, the table's last entry; the table was filled
                    // and a barrier passed before any thread got here.
                    let value = unsafe { *table.add(byte) };
                    acc = value.mul_add(weight[wt + c].load(), acc);
                    c += 1;
                }
            }
            kx += 1;
        }
        ky += 1;
    }
    let value = activate(acc + bias[o], g.act);
    // SAFETY: `i` is below the output count the launcher sized `dst` for; this thread owns the
    // element `(n, y, x, o)` of the view.
    unsafe {
        *dst.as_mut_ptr()
            .add(n * g.dst_img as usize + (y * ow + x) * g.dst_pix as usize + o) = O::store(value);
    }
}

/// The adds of one pixel for the lane's channel: the shuffle of tap value `T` and its fused
/// multiply-add, for every tap named, in the order given. With `$checked`, a tap outside the image
/// (a clear bit of `$mask`, one bit per tap value) is skipped.
macro_rules! add_taps {
    ($acc:ident, $val:ident, $w:ident, $mask:ident, checked; $($t:literal)*) => {
        $(
            if $mask & (1u32 << $t) != 0 {
                $acc = warp::shuffle_f32($val, $t).mul_add($w[$t], $acc);
            }
        )*
    };
    ($acc:ident, $val:ident, $w:ident; $($t:literal)*) => {
        $( $acc = warp::shuffle_f32($val, $t).mul_add($w[$t], $acc); )*
    };
}

/// The 27 weights of channel `lane` from the shared tile, in tap order.
macro_rules! lane_weights {
    ($tile:ident, $lane:ident; $($t:literal)*) => {
        // SAFETY: `$lane < count <= CHANNELS` and `t < TAPS`, so every read is inside the tile the
        // block filled before the barrier.
        unsafe { [ $( *$tile.add($lane * TAPS + $t) ),* ] }
    };
}

/// The 3 x 3 path: see the module comment.
#[inline(always)]
#[expect(
    clippy::too_many_lines,
    reason = "one function because shared-memory pointers do not cross a call"
)]
fn strips<W: Act, O: Act>(
    src: &[u8],
    weight: &[W],
    bias: &[f32],
    dst: &mut DisjointSlice<O>,
    g: First,
    (table, tile): (*mut f32, *mut f32),
) {
    let tid = thread::threadIdx_x() as usize;
    let (warp_index, lane) = (tid / 32, warp::lane_id() as usize);
    let (oc, ow, oh) = (g.oc as usize, g.ow as usize, g.oh as usize);
    let (width, wc) = (g.width as usize, g.wc as usize);
    let o0 = thread::blockIdx_y() as usize * CHANNELS;
    let count = if oc - o0 < CHANNELS { oc - o0 } else { CHANNELS };

    // The block's channels' weights, `[channel][ky * 9 + kx * 3 + c]`, coalesced from global memory.
    let mut i = tid;
    while i < count * TAPS {
        let (oo, t) = (i / TAPS, i % TAPS);
        let at = (o0 + oo) * 9 * wc + (t / 3) * wc + t % 3;
        // SAFETY: `i < count * TAPS <= TILE`, each slot written by one thread.
        unsafe { *tile.add(i) = weight[at].load() };
        i += STRIP_THREADS;
    }
    thread::sync_threads();

    let live = lane < count;
    let w: [f32; TAPS] = if live {
        lane_weights!(tile, lane; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26)
    } else {
        [0.0; TAPS]
    };
    let channel_bias = if live { bias[o0 + lane] } else { 0.0 };

    let pixels = oh * ow;
    let total = g.batch as usize * pixels;
    let first = (thread::blockIdx_x() as usize * WARPS + warp_index) * STRIP;
    if first >= total {
        return;
    }
    let last = if first + STRIP < total {
        first + STRIP
    } else {
        total
    };
    let plane = g.h as usize * width;
    // Lane `j < 27` loads channel `j % 3` of tap `j / 3`.
    let (tap_row, tap_col, channel) = ((lane / 9) as u32, ((lane / 3) % 3) as u32, lane % 3);
    let (mut n, rest) = (first / pixels, first % pixels);
    let (mut y, mut x) = (rest / ow, rest % ow);
    let mut p = first;
    while p < last {
        let at = (
            coordinate(y, tap_row, (g.stride, g.pad, g.h)),
            coordinate(x, tap_col, (g.stride, g.pad, g.width)),
        );
        let hit = lane < TAPS && at.0.is_some() && at.1.is_some();
        let mut value = 0.0f32;
        if let (true, (Some(iy), Some(ix))) = (hit, at) {
            let byte = src[n * 3 * plane + channel * plane + iy * width + ix];
            // SAFETY: `byte` is at most 255, the table's last entry, filled before the first barrier.
            value = unsafe { *table.add(byte as usize) };
        }
        let mask = warp::ballot(hit);
        let mut acc = 0.0f32;
        if mask == (1u32 << TAPS) - 1 {
            add_taps!(acc, value, w; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26);
        } else {
            add_taps!(acc, value, w, mask, checked; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26);
        }
        if live {
            let out = activate(acc + channel_bias, g.act);
            // SAFETY: `p < total`, so `(n, y, x)` is an output pixel the launcher sized `dst` for,
            // `o0 + lane < oc`, and this lane owns that element of the view.
            unsafe {
                *dst.as_mut_ptr().add(
                    n * g.dst_img as usize + (y * ow + x) * g.dst_pix as usize + o0 + lane,
                ) = O::store(out);
            }
        }
        x += 1;
        if x == ow {
            x = 0;
            y += 1;
            if y == oh {
                y = 0;
                n += 1;
            }
        }
        p += 1;
    }
}
