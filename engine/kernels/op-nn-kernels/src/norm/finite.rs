// SPDX-License-Identifier: AGPL-3.0-or-later
//! The non-finite guard of a trunk that runs in FP16 (plan 09 section 3.4): one flag per image,
//! set when any value of the image's span of a buffer is a NaN or an infinity.
//!
//! A value is non-finite exactly when its exponent field is all ones, a test on the bits with no
//! floating-point comparison, so the answer cannot depend on the compiler's treatment of NaN. The
//! flag is `0` or `1` and every writer stores the same `1`, so the result is the same whatever
//! order the warps reach it: bit-exact, tolerance class `exact`. Indexes are unsigned.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{kernel, thread, warp};

/// Threads per block; the launcher mirrors this value (`tests/kernel_abi.rs` keeps the two equal).
pub const THREADS: usize = super::ROW_THREADS;

/// The exponent field of an `f32`: all ones means infinity or NaN.
const EXPONENT: u32 = 0x7f80_0000;

/// Sets `flags[image]` to 1 for every image of `x` (`[batch][per_image]` floats, one image per
/// `blockIdx.y`) that holds a NaN or an infinity; leaves it alone otherwise.
///
/// Launch `(blocks, batch)` blocks of [`THREADS`] threads, `flags` (one `u32` per image) zeroed
/// first. A block's threads stride over the image by `gridDim.x * THREADS`; each warp votes and its
/// lowest lane stores once.
#[kernel]
pub fn norm_finite_flag_f32(x: &[f32], per_image: u32, flags: &[DeviceAtomicU32]) {
    let image = thread::blockIdx_y() as usize;
    let per_image = per_image as usize;
    let first = image * per_image;
    let stride = thread::gridDim_x() as usize * THREADS;
    let mut i = thread::blockIdx_x() as usize * THREADS + thread::threadIdx_x() as usize;
    let mut bad = false;
    while i < per_image {
        bad |= x[first + i].to_bits() & EXPONENT == EXPONENT;
        i += stride;
    }
    let votes = warp::ballot(bad);
    if warp::lane_id() == 0 && votes != 0 {
        flags[image].fetch_or(1, AtomicOrdering::Relaxed);
    }
}
