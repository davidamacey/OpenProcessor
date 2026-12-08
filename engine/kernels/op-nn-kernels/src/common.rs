// SPDX-License-Identifier: Apache-2.0
//! FP16 conversions, the two activation precisions and block reductions shared by the areas.
//!
//! Source: `engine/kernels/ot-nn-kernels/src/common.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`, Apache-2.0), without its libdevice reciprocal square
//! root and FP16 pair helpers. Repeated rather than shared because cudakit-build gives each kernel
//! crate its own workspace and allows no path dependency (each area's source hash covers its own
//! crate only). Storage is FP16 or FP32, arithmetic FP32, and every FP16 store rounds to nearest
//! even.

use cuda_device::{thread, warp};

/// Most warps a block may have (1024 threads); the size of a reduction's scratch.
pub const MAX_WARPS: usize = 32;

/// The FP32 value of FP16 bits (exact).
#[inline(always)]
pub fn f32_of(bits: u16) -> f32 {
    f16::from_bits(bits) as f32
}

/// `value` rounded to the nearest FP16, as bits; past 65504 it overflows to infinity.
#[inline(always)]
pub fn f16_of(value: f32) -> u16 {
    (value as f16).to_bits()
}

/// An activation element of a kernel that runs in either precision: FP16 bits (`u16`) or FP32.
/// Arithmetic is FP32 either way; [`Act::store`] rounds once to FP16 or keeps the value.
pub trait Act: Copy {
    /// The FP32 value.
    fn load(self) -> f32;
    /// `value` as stored: rounded to the nearest FP16, or kept.
    fn store(value: f32) -> Self;
}

impl Act for u16 {
    #[inline(always)]
    fn load(self) -> f32 {
        f32_of(self)
    }

    #[inline(always)]
    fn store(value: f32) -> Self {
        f16_of(value)
    }
}

impl Act for f32 {
    #[inline(always)]
    fn load(self) -> f32 {
        self
    }

    #[inline(always)]
    fn store(value: f32) -> Self {
        value
    }
}

/// Combines `value` over the whole block with `combine` and returns the result to every thread.
///
/// Each warp reduces with an xor butterfly, then every warp reduces the partials the same way, so
/// every thread gets the same bits (IEEE addition and `max` are commutative). Missing warps
/// contribute `identity`. The leading barrier lets one scratch serve consecutive reductions.
/// `gpu_nn::reference::emulate::block_sum` is the host's copy of this order.
///
/// # Safety
///
/// Every thread of the block must call it (it has barriers), the block must have a multiple of
/// 32 threads, and `scratch` must point at [`MAX_WARPS`] slots of shared memory that nothing else
/// uses meanwhile.
#[inline(always)]
pub unsafe fn block_reduce(
    value: f32,
    identity: f32,
    scratch: *mut f32,
    combine: impl Fn(f32, f32) -> f32,
) -> f32 {
    let mut v = value;
    let mut offset = 16u32;
    while offset > 0 {
        v = combine(v, warp::shuffle_xor_f32(v, offset));
        offset >>= 1;
    }
    let warp_index = thread::threadIdx_x() as usize / 32;
    let lane = warp::lane_id() as usize;
    let warps = thread::blockDim_x() as usize / 32;
    thread::sync_threads();
    if lane == 0 {
        // SAFETY: `warp_index < MAX_WARPS` because a block has at most 1024 threads.
        unsafe { *scratch.add(warp_index) = v };
    }
    thread::sync_threads();
    v = if lane < warps {
        // SAFETY: every warp wrote its slot before the barrier above; `lane < 32 = MAX_WARPS`.
        unsafe { *scratch.add(lane) }
    } else {
        identity
    };
    let mut offset = 16u32;
    while offset > 0 {
        v = combine(v, warp::shuffle_xor_f32(v, offset));
        offset >>= 1;
    }
    v
}

/// The sum of `value` over the block.
///
/// # Safety
///
/// As [`block_reduce`].
#[inline(always)]
pub unsafe fn block_sum(value: f32, scratch: *mut f32) -> f32 {
    // SAFETY: the caller upholds `block_reduce`'s contract.
    unsafe { block_reduce(value, 0.0, scratch, |a, b| a + b) }
}

/// The maximum of `value` over the block.
///
/// # Safety
///
/// As [`block_reduce`].
#[inline(always)]
pub unsafe fn block_max(value: f32, scratch: *mut f32) -> f32 {
    // SAFETY: the caller upholds `block_reduce`'s contract.
    unsafe { block_reduce(value, f32::NEG_INFINITY, scratch, f32::max) }
}

/// Feature levels of a detection head (P3, P4, P5).
pub const LEVELS: usize = 3;

/// The level of anchor `a` and its cell: `(stride, x, y)` from the three levels' widths and the
/// anchor offsets of levels 1 and 2. Shared by the `yolo` and `obb` areas' decodes.
#[inline(always)]
pub fn cell(
    a: usize,
    widths: [usize; LEVELS],
    offsets: [usize; LEVELS],
    strides: [f32; LEVELS],
) -> (f32, usize, usize) {
    let level = if a >= offsets[2] {
        2
    } else if a >= offsets[1] {
        1
    } else {
        0
    };
    let local = a - offsets[level];
    (strides[level], local % widths[level], local / widths[level])
}
