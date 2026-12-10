// SPDX-License-Identifier: AGPL-3.0-or-later
//! The response maximum: sub-pixel position, and value.
//!
//! The response map of a target is `n x n` complex samples (the real part is the response); the
//! origin is the sample `(0, 0)` and a position above `n / 2` is a negative displacement (the
//! correlation is circular). The first maximum in row-major order wins a tie. The position is
//! refined on each axis by the parabola through the maximum and its two circular neighbours, limited
//! to half a pixel, and the value reported is the sample plus the parabola's rise to that position on
//! each axis (so a peak between two samples is not reported lower than one on a sample).

use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};

use crate::common::MAX_WARPS;

/// Threads per block of [`track_peak_f32`]: one block per target, each thread scanning the samples
/// `tid, tid + PEAK_THREADS, ...` (the launcher mirrors this value; `tests/kernel_abi.rs` keeps the
/// two equal).
pub const PEAK_THREADS: usize = 256;

/// The sample of the real part at row `y`, column `x`.
fn real_at(resp: &[f32], base: usize, n: usize, y: usize, x: usize) -> f32 {
    resp[(base + y * n + x) * 2]
}

/// The parabola's vertex offset from `centre` given its neighbours, limited to half a sample, and the
/// parabola's rise from `centre` to it; `(0, 0)` unless `centre` is a strict local maximum on this
/// axis.
fn vertex(before: f32, centre: f32, after: f32) -> (f32, f32) {
    let curvature = before - 2.0 * centre + after;
    if curvature < 0.0 {
        let offset = (0.5 * (before - after) / curvature).max(-0.5).min(0.5);
        (
            offset,
            0.5 * (after - before) * offset + 0.5 * curvature * offset * offset,
        )
    } else {
        (0.0, 0.0)
    }
}

/// A circular position as a displacement in `(-n / 2, n / 2]`.
fn wrapped(p: usize, n: usize) -> f32 {
    if p > n / 2 {
        p as f32 - n as f32
    } else {
        p as f32
    }
}

/// One block of [`PEAK_THREADS`] threads per target over a 1-D grid of `targets` blocks:
/// `out[stride * t..stride * t + 4] = [dx, dy, peak, 0]` with `dx`, `dy` the displacement in feature
/// pixels (columns, rows) in `(-n / 2, n / 2]` and `peak` the interpolated maximum.
///
/// `stride` is 4 (the peaks only) or `4 + n * n`: then the target's real half of the response map,
/// `n * n` floats in row-major order, follows its peak, so one read of `out` brings back everything
/// the tracker uses of a frame (plan 06 K5). Each thread stores the samples it scans, so the copy
/// costs no pass of its own, and the values are the response's own bits.
///
/// Every thread starts from the origin sample and takes the first strictly greater sample of its
/// own, in ascending order; the warps' xor butterflies and then the warps' partials keep the larger
/// value, the lower index on a tie, so the winner is the first maximum in row-major order, as a
/// sequential scan finds it (a NaN origin stays the winner, as there).
#[kernel]
pub fn track_peak_f32(
    resp: &[f32],
    mut out: DisjointSlice<f32>,
    targets: u32,
    n: u32,
    stride: u32,
) {
    static mut BEST: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
    static mut BEST_AT: SharedArray<u32, MAX_WARPS> = SharedArray::UNINIT;
    // SAFETY: raw pointers to the block's shared arrays, indexed below the block's warp count.
    let (shared_best, shared_at) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut BEST),
            SharedArray::as_raw_mut_ptr(&raw mut BEST_AT),
        )
    };
    let t = thread::blockIdx_x() as usize;
    // The same for the whole block, so a return never splits a barrier.
    if t >= targets as usize {
        return;
    }
    let (tid, threads) = (
        thread::threadIdx_x() as usize,
        thread::blockDim_x() as usize,
    );
    let (n, stride) = (n as usize, stride as usize);
    let (base, plane) = (t * n * n, n * n);
    let keep_map = stride > 4;
    let out_base = t * stride;
    let mut best = real_at(resp, base, n, 0, 0);
    let mut at = 0u32;
    let mut i = tid;
    while i < plane {
        let v = resp[(base + i) * 2];
        if keep_map {
            // SAFETY: the launcher sizes `out` for `stride = 4 + n * n` floats per target and
            // `i < n * n`; this thread owns the sample `i` of the target's map, no other thread
            // scans it, and thread 0 writes only the first four floats.
            unsafe { *out.as_mut_ptr().add(out_base + 4 + i) = v };
        }
        if v > best {
            best = v;
            at = i as u32;
        }
        i += threads;
    }
    let mut offset = 16u32;
    while offset > 0 {
        let (other, other_at) = (
            warp::shuffle_xor_f32(best, offset),
            warp::shuffle_xor(at, offset),
        );
        if other > best || (other == best && other_at < at) {
            best = other;
            at = other_at;
        }
        offset >>= 1;
    }
    if warp::lane_id() == 0 {
        // SAFETY: `tid / 32 < MAX_WARPS` because a block has at most 1024 threads.
        unsafe {
            *shared_best.add(tid / 32) = best;
            *shared_at.add(tid / 32) = at;
        }
    }
    thread::sync_threads();
    if tid != 0 {
        return;
    }
    let mut w = 1usize;
    while w < threads / 32 {
        // SAFETY: every warp wrote its slot before the barrier above; `w < MAX_WARPS`.
        let (other, other_at) = unsafe { (*shared_best.add(w), *shared_at.add(w)) };
        if other > best || (other == best && other_at < at) {
            best = other;
            at = other_at;
        }
        w += 1;
    }
    let (by, bx) = (at as usize / n, at as usize % n);
    let (left, right) = ((bx + n - 1) % n, (bx + 1) % n);
    let (up, down) = ((by + n - 1) % n, (by + 1) % n);
    let (fx, rise_x) = vertex(
        real_at(resp, base, n, by, left),
        best,
        real_at(resp, base, n, by, right),
    );
    let (fy, rise_y) = vertex(
        real_at(resp, base, n, up, bx),
        best,
        real_at(resp, base, n, down, bx),
    );
    // SAFETY: the launcher sizes `out` for `stride >= 4` floats per target; this thread owns the first four.
    unsafe {
        let p = out.as_mut_ptr().add(out_base);
        *p = wrapped(bx, n) + fx;
        *p.add(1) = wrapped(by, n) + fy;
        *p.add(2) = best + rise_x + rise_y;
        *p.add(3) = 0.0;
    }
}
