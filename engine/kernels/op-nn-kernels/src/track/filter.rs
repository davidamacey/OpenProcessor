// SPDX-License-Identifier: AGPL-3.0-or-later
//! The correlation filter: update, response and channel reliability.
//!
//! Per channel `c` of a target the filter is the regularised MOSSE one (Bolme et al., CVPR 2010),
//! learned on the windowed feature spectrum `X` against the desired response spectrum `Y`:
//! numerator `A = Y * conj(X)` and denominator `B = X * conj(X)`, each an exponential moving
//! average with the filter learning rate, and the response of a new patch `X'` is
//! `F^-1( sum_c w_c * X'_c * A_c / (B_c + lambda_c) )`, whose peak sits at the displacement of the
//! content since the filter was learned. `lambda_c` is `reg` times the channel's mean `B` plus a
//! tiny floor, so the regularisation follows the scale of the feature.
//!
//! The filter state lives in slots (`slots[t]` is the state slot of batch target `t`), because the
//! batch of a frame is a subset of the targets the tracker holds. `rates[2t]` is the target's filter
//! learning rate, `rates[2t + 1]` its channel-weights rate; a rate of 1 replaces the state, so a new
//! target needs no initialisation and a slot's old contents are never read. A slot outside the state
//! (the launcher cannot see the values of a device slot list) makes the kernels write nothing for
//! that target.

use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};

use crate::common::{MAX_WARPS, block_sum};

/// Threads per block of [`track_train_f32`]: one block per `(target, channel)`, each thread adding
/// the elements `tid, tid + THREADS, ...` of the channel's `n * n` plane (the host emulation reads
/// this value; `tests/kernel_abi.rs` keeps the two equal).
pub const TRAIN_THREADS: usize = 256;

/// Most channels [`track_weights_f32`] holds the reliabilities of in shared memory (the shipped
/// configuration has 10 to 28; the launcher refuses more).
pub const MAX_CHANNELS: usize = 32;

/// `1e-20`: keeps `B + lambda` positive for an all-zero channel, whose numerator is zero too.
const FLOOR: f32 = 1.0e-20;

/// One block of [`TRAIN_THREADS`] threads per `(target, channel)`, `targets * channels` blocks in
/// 1-D: updates the slot's `A` (`[slot][channel][n * n]` complex) and `B` (real) from `x`
/// (`[target][channel][n * n]` complex, the new spectrum) and `y` (`n * n` complex), then sets
/// `lambda[slot * channels + c]` from the mean of the new `B`. The mean is a block sum (per-thread
/// strided partial sums, then the warps' xor butterflies, `common::block_sum`).
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn track_train_f32(
    x: &[f32],
    y: &[f32],
    slots: &[u32],
    rates: &[f32],
    mut a: DisjointSlice<f32>,
    mut b: DisjointSlice<f32>,
    mut lambda: DisjointSlice<f32>,
    targets: u32,
    channels: u32,
    n: u32,
    reg: f32,
) {
    static mut SCRATCH: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to the block's shared array; only `block_sum` touches it.
    let scratch = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) };
    let block = thread::blockIdx_x() as usize;
    let (tid, threads) = (
        thread::threadIdx_x() as usize,
        thread::blockDim_x() as usize,
    );
    let (channels, plane) = (channels as usize, (n as usize) * (n as usize));
    // Every condition below is the same for the whole block, so a return never splits a barrier.
    if block >= targets as usize * channels {
        return;
    }
    let (t, c) = (block / channels, block % channels);
    let slot = slots[t] as usize;
    if slot >= b.len() / (channels * plane) {
        return;
    }
    let rate = rates[2 * t];
    let keep = 1.0 - rate;
    let xs = (t * channels + c) * plane;
    let state = (slot * channels + c) * plane;
    let mut sum = 0.0f32;
    let mut k = tid;
    while k < plane {
        let (xr, xi) = (x[(xs + k) * 2], x[(xs + k) * 2 + 1]);
        let (yr, yi) = (y[2 * k], y[2 * k + 1]);
        // Y * conj(X)
        let new_re = yr * xr + yi * xi;
        let new_im = yi * xr - yr * xi;
        let new_b = xr * xr + xi * xi;
        // SAFETY: the launcher sizes `a` and `b` for `slots * channels * n * n` entries (complex
        // for `a`) and checks every slot below the slot count; this block owns channel `c` of the
        // slot and this thread element `k` of it, and one slot appears at most once in a batch.
        unsafe {
            let pa = a.as_mut_ptr().add((state + k) * 2);
            let pb = b.as_mut_ptr().add(state + k);
            if rate >= 1.0 {
                *pa = new_re;
                *pa.add(1) = new_im;
                *pb = new_b;
            } else {
                *pa = keep * *pa + rate * new_re;
                *pa.add(1) = keep * *pa.add(1) + rate * new_im;
                *pb = keep * *pb + rate * new_b;
            }
            sum += *pb;
        }
        k += threads;
    }
    // SAFETY: every thread of the block reaches this call; `scratch` is the block's.
    let total = unsafe { block_sum(sum, scratch) };
    if tid == 0 {
        // SAFETY: as above; one entry per `(slot, channel)`, written by this block's thread 0.
        unsafe {
            *lambda.as_mut_ptr().add(slot * channels + c) = reg * (total / plane as f32) + FLOOR;
        }
    }
}

/// One thread per `(target, frequency)` over a 1-D grid of `targets * n * n` threads: the weighted
/// response spectrum `out[target][k]` (complex) of the new spectrum `x` against the slot's filter.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn track_respond_f32(
    x: &[f32],
    a: &[f32],
    b: &[f32],
    lambda: &[f32],
    weights: &[f32],
    slots: &[u32],
    mut out: DisjointSlice<f32>,
    targets: u32,
    channels: u32,
    n: u32,
) {
    let i = thread::index_1d().get();
    let (channels, plane) = (channels as usize, (n as usize) * (n as usize));
    if i >= targets as usize * plane {
        return;
    }
    let (t, k) = (i / plane, i % plane);
    let slot = slots[t] as usize;
    let mut re = 0.0f32;
    let mut im = 0.0f32;
    let mut c = 0usize;
    while c < channels {
        let xs = (t * channels + c) * plane + k;
        let state = (slot * channels + c) * plane + k;
        let (xr, xi) = (x[xs * 2], x[xs * 2 + 1]);
        let (ar, ai) = (a[state * 2], a[state * 2 + 1]);
        let scale = weights[slot * channels + c] / (b[state] + lambda[slot * channels + c]);
        re += (xr * ar - xi * ai) * scale;
        im += (xr * ai + xi * ar) * scale;
        c += 1;
    }
    // SAFETY: the launcher sizes `out` for `targets * n * n` complex samples; this thread owns
    // sample `i`.
    unsafe {
        *out.as_mut_ptr().add(i * 2) = re;
        *out.as_mut_ptr().add(i * 2 + 1) = im;
    }
}

/// One block per target (`targets` blocks in 1-D) of `32 * min(channels, 32)` threads, a warp per
/// channel (a warp takes every `warps`-th channel when there are fewer warps): each channel's
/// reliability is its own response at zero displacement on the patch just learned from,
/// `r_c = mean_k Re(X_c * A_c / (B_c + lambda_c))` (the value at the origin of the inverse
/// transform, by Parseval), floored at zero and normalised to sum 1; the slot's weights move toward
/// it at `rates[2t + 1]` (1 replaces them). A patch no channel responds to gives equal weights.
///
/// A lane adds the terms `lane, lane + 32, ...` of the channel's plane in that order, and the warp
/// sums the lanes with the xor butterfly of `common::block_reduce`; the reliabilities wait in
/// shared memory, and the total is added in channel order by every thread that updates a weight.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn track_weights_f32(
    x: &[f32],
    a: &[f32],
    b: &[f32],
    lambda: &[f32],
    slots: &[u32],
    rates: &[f32],
    mut weights: DisjointSlice<f32>,
    targets: u32,
    channels: u32,
    n: u32,
) {
    static mut RELIABILITY: SharedArray<f32, MAX_CHANNELS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to the block's shared array, indexed below `channels <= MAX_CHANNELS`.
    let reliability = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RELIABILITY) };
    let t = thread::blockIdx_x() as usize;
    let (channels, plane) = (channels as usize, (n as usize) * (n as usize));
    // Every condition below is the same for the whole block, so a return never splits a barrier.
    if t >= targets as usize || channels > MAX_CHANNELS {
        return;
    }
    let slot = slots[t] as usize;
    if slot >= weights.len() / channels {
        return;
    }
    let tid = thread::threadIdx_x() as usize;
    let (warp_index, lane) = (tid / 32, warp::lane_id() as usize);
    let warps = thread::blockDim_x() as usize / 32;
    let mut c = warp_index;
    while c < channels {
        let xs = (t * channels + c) * plane;
        let state = (slot * channels + c) * plane;
        let lam = lambda[slot * channels + c];
        let mut sum = 0.0f32;
        let mut k = lane;
        while k < plane {
            let (xr, xi) = (x[(xs + k) * 2], x[(xs + k) * 2 + 1]);
            let (ar, ai) = (a[(state + k) * 2], a[(state + k) * 2 + 1]);
            sum += (xr * ar - xi * ai) / (b[state + k] + lam);
            k += 32;
        }
        let mut offset = 16u32;
        while offset > 0 {
            sum += warp::shuffle_xor_f32(sum, offset);
            offset >>= 1;
        }
        if lane == 0 {
            // SAFETY: `c < channels <= MAX_CHANNELS`; one warp owns channel `c`.
            unsafe { *reliability.add(c) = (sum / plane as f32).max(0.0) };
        }
        c += warps;
    }
    thread::sync_threads();
    if tid >= channels {
        return;
    }
    let rate = rates[2 * t + 1];
    let mut total = 0.0f32;
    let mut i = 0usize;
    while i < channels {
        // SAFETY: `i < channels <= MAX_CHANNELS`, written before the barrier above.
        total += unsafe { *reliability.add(i) };
        i += 1;
    }
    // SAFETY: as above, `tid < channels`.
    let own = unsafe { *reliability.add(tid) };
    let fresh = if total > 0.0 {
        own / total
    } else {
        1.0 / channels as f32
    };
    // SAFETY: the launcher sizes `weights` for `slots * channels` entries and checks every slot;
    // this block owns the slot's row, thread `tid` its entry, and one slot appears at most once in a
    // batch.
    unsafe {
        let p = weights.as_mut_ptr().add(slot * channels + tid);
        *p = if rate >= 1.0 {
            fresh
        } else {
            (1.0 - rate) * *p + rate * fresh
        };
    }
}
