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

use cuda_device::{DisjointSlice, kernel, thread};

/// `1e-20`: keeps `B + lambda` positive for an all-zero channel, whose numerator is zero too.
const FLOOR: f32 = 1.0e-20;

/// One thread per `(target, channel)` over a 1-D grid of `targets * channels` threads: updates the
/// slot's `A` (`[slot][channel][n * n]` complex) and `B` (real) from `x` (`[target][channel][n * n]`
/// complex, the new spectrum) and `y` (`n * n` complex), then sets `lambda[slot * channels + c]`.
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
    let i = thread::index_1d().get();
    let (channels, plane) = (channels as usize, (n as usize) * (n as usize));
    if i >= targets as usize * channels {
        return;
    }
    let (t, c) = (i / channels, i % channels);
    let slot = slots[t] as usize;
    if slot >= b.len() / (channels * plane) {
        return;
    }
    let rate = rates[2 * t];
    let keep = 1.0 - rate;
    let xs = (t * channels + c) * plane;
    let state = (slot * channels + c) * plane;
    let mut sum = 0.0f32;
    let mut k = 0usize;
    while k < plane {
        let (xr, xi) = (x[(xs + k) * 2], x[(xs + k) * 2 + 1]);
        let (yr, yi) = (y[2 * k], y[2 * k + 1]);
        // Y * conj(X)
        let new_re = yr * xr + yi * xi;
        let new_im = yi * xr - yr * xi;
        let new_b = xr * xr + xi * xi;
        // SAFETY: the launcher sizes `a` and `b` for `slots * channels * n * n` entries (complex
        // for `a`) and checks every slot below the slot count; this thread owns channel `c` of the
        // slot, and one slot appears at most once in a batch.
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
        k += 1;
    }
    // SAFETY: as above; one entry per `(slot, channel)`.
    unsafe {
        *lambda.as_mut_ptr().add(slot * channels + c) = reg * (sum / plane as f32) + FLOOR;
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

/// Channel `c`'s reliability for batch target `t` in slot `slot`: its response at the origin,
/// floored at zero.
#[expect(
    clippy::too_many_arguments,
    reason = "the operands of one reduction, named at the call"
)]
fn reliability(
    (x, a, b, lambda): (&[f32], &[f32], &[f32], &[f32]),
    (t, slot, c): (usize, usize, usize),
    channels: usize,
    plane: usize,
) -> f32 {
    let xs = (t * channels + c) * plane;
    let state = (slot * channels + c) * plane;
    let mut sum = 0.0f32;
    let mut k = 0usize;
    while k < plane {
        let (xr, xi) = (x[(xs + k) * 2], x[(xs + k) * 2 + 1]);
        let (ar, ai) = (a[(state + k) * 2], a[(state + k) * 2 + 1]);
        sum += (xr * ar - xi * ai) / (b[state + k] + lambda[slot * channels + c]);
        k += 1;
    }
    (sum / plane as f32).max(0.0)
}

/// One thread per target over a 1-D grid of `targets` threads: each channel's reliability is its
/// own response at zero displacement on the patch just learned from,
/// `r_c = mean_k Re(X_c * A_c / (B_c + lambda_c))` (the value at the origin of the inverse
/// transform, by Parseval), floored at zero and normalised to sum 1; the slot's weights move toward
/// it at `rates[2t + 1]` (1 replaces them). A patch no channel responds to gives equal weights.
/// The reliabilities are computed twice (for the sum, then for the update) rather than kept.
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
    let t = thread::index_1d().get();
    if t >= targets as usize {
        return;
    }
    let (channels, plane) = (channels as usize, (n as usize) * (n as usize));
    let slot = slots[t] as usize;
    if slot >= weights.len() / channels {
        return;
    }
    let rate = rates[2 * t + 1];
    let tables = (x, a, b, lambda);
    let mut total = 0.0f32;
    let mut c = 0usize;
    while c < channels {
        total += reliability(tables, (t, slot, c), channels, plane);
        c += 1;
    }
    c = 0;
    while c < channels {
        let fresh = if total > 0.0 {
            reliability(tables, (t, slot, c), channels, plane) / total
        } else {
            1.0 / channels as f32
        };
        // SAFETY: the launcher sizes `weights` for `slots * channels` entries and checks every slot;
        // this thread owns the slot's row, and one slot appears at most once in a batch.
        unsafe {
            let p = weights.as_mut_ptr().add(slot * channels + c);
            *p = if rate >= 1.0 {
                fresh
            } else {
                (1.0 - rate) * *p + rate * fresh
            };
        }
        c += 1;
    }
}
