// SPDX-License-Identifier: AGPL-3.0-or-later
//! Row compaction: the rows of a `[batch, rows, width]` matrix whose key column is at or above a
//! floor, copied to a short list per image (plan 06 K3).
//!
//! The face detector's program returns every anchor of every image, 16,800 rows of 15 floats; a
//! caller that only decodes the anchors scoring at or above a threshold reads `cap` rows per image
//! instead of the whole matrix. A row whose key is NaN is never kept (a NaN is not at or above
//! anything).
//!
//! Rows are written in the order the warps reach the counter, so the list is a set: the host sorts
//! it by row index. An image with more kept rows than `cap` keeps counting (the count is the true
//! number of rows at or above the floor) but writes only `cap` of them; the caller then reads the
//! image whole, as it did before.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{DisjointSlice, kernel, thread, warp};

/// Threads per block; the launcher mirrors this value (`tests/kernel_abi.rs` keeps the two equal).
pub const THREADS: usize = super::ROW_THREADS;

/// For every image of `batch`, the rows of `src` (`[batch][rows][width]`) with
/// `src[row][key] >= floor`.
///
/// Launch `(ceil(rows / THREADS), batch)` blocks of [`THREADS`] threads, with `counts` (one `u32`
/// per image) zeroed first. Image `i`'s kept rows go to `out[(i * cap + slot) * (width + 1)..]`:
/// the row index as the bits of an `f32`, then the row's `width` values. `counts[i]` is the number
/// of rows at or above the floor, `cap` or not; slots at or past `cap` are not written. `out`
/// holds `batch * cap * (width + 1)` floats.
///
/// A warp reserves its slots with one atomic add: the lanes that keep a row vote, the lowest lane
/// adds the number of votes to the image's counter, and every kept lane takes the base plus the
/// number of kept lanes below it.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn norm_rows_above_f32(
    src: &[f32],
    rows: u32,
    width: u32,
    key: u32,
    floor: f32,
    cap: u32,
    mut out: DisjointSlice<f32>,
    counts: &[DeviceAtomicU32],
) {
    let image = thread::blockIdx_y() as usize;
    let row = thread::blockIdx_x() as usize * THREADS + thread::threadIdx_x() as usize;
    let (rows, width, key, cap) = (rows as usize, width as usize, key as usize, cap as usize);
    let at = (image * rows + row) * width;
    let keep = row < rows && src[at + key] >= floor;
    let votes = warp::ballot(keep);
    let mut base = 0u32;
    if warp::lane_id() == 0 && votes != 0 {
        base = counts[image].fetch_add(votes.count_ones(), AtomicOrdering::Relaxed);
    }
    let base = warp::shuffle(base, 0);
    if !keep {
        return;
    }
    let slot = (base + (votes & warp::lanemask_lt()).count_ones()) as usize;
    if slot >= cap {
        return;
    }
    let to = (image * cap + slot) * (width + 1);
    // SAFETY: `slot < cap` and `image < batch`, so the `width + 1` floats are inside the `out` the
    // launcher sized for `batch * cap * (width + 1)`; this thread owns the slot it was given.
    unsafe {
        let dst = out.as_mut_ptr().add(to);
        *dst = f32::from_bits(row as u32);
        let mut c = 0;
        while c < width {
            *dst.add(1 + c) = src[at + c];
            c += 1;
        }
    }
}
