//! Host side of the `attn` area: the half-split rotary embedding, attention with an online
//! softmax, and the row tables (`engine/kernels/op-nn-kernels/src/attn/`).
//!
//! Rotary and the row tables are one arithmetic body generic over [`Real`]: `f64` is the oracle,
//! `f32` the kernel as written. Attention has two bodies, because the kernel is not the textbook
//! formula: `sdpa_oracle` is the two-pass softmax in f64, [`sdpa_emulate`] is the online
//! recurrence with the kernel's lane layout and butterfly order. Inputs are the device's views
//! (slices starting at the view's first channel and row, read through a [`Layout`]); outputs are
//! dense `[batch][tokens][channels]`.

use super::emulate::{WARP, butterfly};
use super::real::Real;
use super::storage::Storage;
use crate::kernels::attn::MAX_HEAD_DIM;
use crate::shape::{Layout, RopeShape, RowsShape, SdpaShape};

/// The half-split rotary embedding (`attn_rope_*`): per token and head, `out[j] = x[j] cos[j] -
/// x[j + half] sin[j]` and `out[j + half] = x[j + half] cos[j + half] + x[j] sin[j + half]`, with
/// `cos` and `sin` the `[token][head_dim]` tables. Dense output `[batch][tokens][heads * head_dim]`.
///
/// # Panics
///
/// When a table or the input is shorter than the shape reads.
pub fn rope<R: Real>(shape: &RopeShape, x: &[R], layout: Layout, cos: &[R], sin: &[R]) -> Vec<R> {
    let RopeShape {
        batch,
        tokens,
        heads,
        head_dim,
    } = *shape;
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(batch * tokens * heads * head_dim);
    for n in 0..batch {
        for t in 0..tokens {
            for h in 0..heads {
                let at = |c: usize| layout.at(n, t, h * head_dim + c);
                let (c, s) = (&cos[t * head_dim..], &sin[t * head_dim..]);
                out.extend((0..half).map(|j| x[at(j)] * c[j] - x[at(j + half)] * s[j]));
                out.extend(
                    (0..half).map(|j| x[at(j + half)] * c[j + half] + x[at(j)] * s[j + half]),
                );
            }
        }
    }
    out
}

/// Adds `table` (`[rows][c]`) to the first `rows` tokens (`attn_addrows_*`): one FP32 addition,
/// one rounding. Dense output `[batch][rows][c]`.
///
/// # Panics
///
/// When the input or the table is shorter than the shape reads.
pub fn add_rows<S: Storage>(shape: &RowsShape, x: &[S], layout: Layout, table: &[S]) -> Vec<S> {
    let RowsShape { batch, rows, c } = *shape;
    let mut out = Vec::with_capacity(batch * rows * c);
    for n in 0..batch {
        for t in 0..rows {
            out.extend(
                (0..c).map(|ch| S::store(x[layout.at(n, t, ch)].load() + table[t * c + ch].load())),
            );
        }
    }
    out
}

/// Writes `table` into the first `rows` tokens (`attn_setrows_*`): a copy. Dense output
/// `[batch][rows][c]`.
///
/// # Panics
///
/// When the table is shorter than the shape reads.
pub fn set_rows<S: Storage>(shape: &RowsShape, table: &[S]) -> Vec<S> {
    let RowsShape { batch, rows, c } = *shape;
    (0..batch)
        .flat_map(|_| table[..rows * c].iter().map(|v| S::store(v.load())))
        .collect()
}

/// The keys query `qi` sees: all `lk`, or `0..=qi` under a causal mask.
fn visible(causal: bool, qi: usize, lk: usize) -> usize {
    if causal { lk.min(qi + 1) } else { lk }
}

/// The views of an attention launch: each a slice from the view's first channel and row, with
/// its layout.
#[derive(Debug, Clone, Copy)]
pub struct SdpaViews<'a, T> {
    /// Queries.
    pub q: (&'a [T], Layout),
    /// Keys.
    pub k: (&'a [T], Layout),
    /// Values.
    pub v: (&'a [T], Layout),
}

/// Attention in f64 with the textbook two-pass softmax: `softmax(scale * q k^T) v` per head.
/// Dense output `[batch][lq][heads * head_dim]`.
///
/// # Panics
///
/// When a view is shorter than the shape reads.
#[cfg(any(test, feature = "test-support"))]
pub fn sdpa_oracle(shape: &SdpaShape, views: &SdpaViews<'_, f64>) -> Vec<f64> {
    let SdpaShape {
        batch,
        lq,
        lk,
        heads,
        head_dim,
        scale,
        causal,
    } = *shape;
    let scale = f64::from(scale);
    let mut out = Vec::with_capacity(batch * lq * heads * head_dim);
    for n in 0..batch {
        for qi in 0..lq {
            for h in 0..heads {
                let base = h * head_dim;
                let keys = visible(causal, qi, lk);
                let scores: Vec<f64> = (0..keys)
                    .map(|j| {
                        scale
                            * (0..head_dim)
                                .map(|d| {
                                    views.q.0[views.q.1.at(n, qi, base + d)]
                                        * views.k.0[views.k.1.at(n, j, base + d)]
                                })
                                .sum::<f64>()
                    })
                    .collect();
                let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
                let total: f64 = weights.iter().sum();
                out.extend((0..head_dim).map(|d| {
                    weights
                        .iter()
                        .enumerate()
                        .map(|(j, w)| w / total * views.v.0[views.v.1.at(n, j, base + d)])
                        .sum::<f64>()
                }));
            }
        }
    }
    out
}

/// Attention as `attn_sdpa_*` writes it: one warp per query row, lane `l` holding the channels
/// `l + 32 t` below `head_dim` (a lane past the end of the head holds none and adds 0); a score is
/// the lanes' partial dot products (`t` ascending) added by an xor butterfly, then the
/// online-softmax recurrence in FP32, the output divided by the running sum and rounded once.
/// Dense output `[batch][lq][heads * head_dim]`.
///
/// # Panics
///
/// When a view is shorter than the shape reads or `head_dim` is 0 or above 128.
pub fn sdpa_emulate<S: Storage>(shape: &SdpaShape, views: &SdpaViews<'_, S>) -> Vec<S> {
    let SdpaShape {
        batch,
        lq,
        lk,
        heads,
        head_dim,
        scale,
        causal,
    } = *shape;
    assert!(head_dim > 0 && head_dim <= MAX_HEAD_DIM, "sdpa head width");
    let per_lane = head_dim.div_ceil(WARP);
    let mut out = Vec::with_capacity(batch * lq * heads * head_dim);
    for n in 0..batch {
        for qi in 0..lq {
            for h in 0..heads {
                let base = h * head_dim;
                let q = |c: usize| views.q.0[views.q.1.at(n, qi, base + c)].load();
                let mut acc = vec![0.0f32; head_dim];
                let (mut running_max, mut running_sum) = (f32::NEG_INFINITY, 0.0f32);
                for j in 0..visible(causal, qi, lk) {
                    let k = |c: usize| views.k.0[views.k.1.at(n, j, base + c)].load();
                    let mut lanes = [0.0f32; WARP];
                    for (lane, slot) in lanes.iter_mut().enumerate() {
                        for t in (0..per_lane).filter(|t| lane + WARP * t < head_dim) {
                            *slot += q(lane + WARP * t) * k(lane + WARP * t);
                        }
                    }
                    let score = butterfly(lanes, |a, b| a + b) * scale;
                    let new_max = running_max.max(score);
                    let correction = (running_max - new_max).exp();
                    let weight = (score - new_max).exp();
                    running_sum = running_sum * correction + weight;
                    for (c, slot) in acc.iter_mut().enumerate() {
                        let value = views.v.0[views.v.1.at(n, j, base + c)].load();
                        *slot = *slot * correction + weight * value;
                    }
                    running_max = new_max;
                }
                out.extend(acc.iter().map(|a| S::store(a / running_sum)));
            }
        }
    }
    out
}
