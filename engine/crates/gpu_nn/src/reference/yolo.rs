//! Host side of the `yolo` area: pool, upsample, attention, DFL and the end-to-end head's gather
//! and box rows (`engine/kernels/op-nn-kernels/src/yolo/`).
//!
//! Like [`super::conv`], the bodies are generic over [`Real`]: `f64` is the oracle, `f32` the
//! kernel as written. Selection (the two top-ks and the per-anchor maximum) is the `norm` area's
//! and is judged against [`super::select`]; [`decode_rows`] and [`gather_scores`] are exact.

use super::conv::BlockedSum;
use super::emulate::{block_sum, strided_sums};
use super::real::Real;
use super::select::NONE;
use crate::shape::{AttnShape, Layout, Levels, MapShape};

/// A 5x5 max pool, stride 1, padding 2, `-inf` padding, a NaN kept (`yolo_maxpool5_f32`); dense
/// output the size of the input.
pub fn maxpool5<R: Real>(shape: &MapShape, src: &[R], layout: Layout) -> Vec<R> {
    let MapShape { batch, h, w, c } = *shape;
    let mut out = Vec::with_capacity(batch * h * w * c);
    for n in 0..batch {
        for y in 0..h {
            for x in 0..w {
                for ch in 0..c {
                    out.push(pool_window(src, layout, shape, (n, y, x, ch)));
                }
            }
        }
    }
    out
}

fn pool_window<R: Real>(
    src: &[R],
    layout: Layout,
    shape: &MapShape,
    (n, y, x, ch): (usize, usize, usize, usize),
) -> R {
    let mut best = R::NEG_INFINITY;
    for dy in 0..5 {
        for dx in 0..5 {
            let (iy, ix) = ((y + dy).checked_sub(2), (x + dx).checked_sub(2));
            if let (Some(iy), Some(ix)) = (iy, ix)
                && iy < shape.h
                && ix < shape.w
            {
                let v = src[layout.at(n, iy * shape.w + ix, ch)];
                if v > best || v.is_nan() {
                    best = v;
                }
            }
        }
    }
    best
}

/// Nearest upsample by 2 (`yolo_upsample2_f32`); dense output `[batch][2h][2w][c]`.
pub fn upsample2<R: Copy>(shape: &MapShape, src: &[R], layout: Layout) -> Vec<R> {
    let MapShape { batch, h, w, c } = *shape;
    let mut out = Vec::with_capacity(batch * 4 * h * w * c);
    for n in 0..batch {
        for y in 0..2 * h {
            for x in 0..2 * w {
                for ch in 0..c {
                    out.push(src[layout.at(n, (y / 2) * w + x / 2, ch)]);
                }
            }
        }
    }
    out
}

/// The softmax and expectation of the DFL, per pixel and side (`yolo_dfl_f32`); dense output
/// `[batch][pixels][4]`. `shape.h * shape.w` is the pixel count and `shape.c` the `4 * reg_max`
/// input channels.
pub fn dfl<R: Real>(shape: &MapShape, src: &[R], layout: Layout, reg_max: usize) -> Vec<R> {
    let pixels = shape.h * shape.w;
    let mut out = Vec::with_capacity(shape.batch * pixels * 4);
    for n in 0..shape.batch {
        for pixel in 0..pixels {
            for side in 0..4 {
                let bins: Vec<R> = (0..reg_max)
                    .map(|b| src[layout.at(n, pixel, side * reg_max + b)])
                    .collect();
                out.push(expectation(&bins));
            }
        }
    }
    out
}

fn expectation<R: Real>(bins: &[R]) -> R {
    let largest = bins
        .iter()
        .fold(R::NEG_INFINITY, |a, v| if *v > a { *v } else { a });
    let sum = bins.iter().fold(R::ZERO, |a, v| a + (*v - largest).exp());
    bins.iter().enumerate().fold(R::ZERO, |a, (b, v)| {
        a + ((*v - largest).exp() / sum) * R::from_f32(b as f32)
    })
}

/// The mean of each image's pixels per channel (`yolo_avgpool_f32`); dense output `[batch][c]`: the
/// pixels are summed in blocks (see [`BlockedSum`]) and divided once by their count.
pub fn avgpool<R: Real>(shape: &MapShape, src: &[R], layout: Layout) -> Vec<R> {
    let MapShape { batch, h, w, c } = *shape;
    let count = R::from_f32((h * w) as f32);
    let mut out = Vec::with_capacity(batch * c);
    for n in 0..batch {
        for ch in 0..c {
            let sum = BlockedSum::of((0..h * w).map(|p| src[layout.at(n, p, ch)]));
            out.push(sum / count);
        }
    }
    out
}

/// What attention produces: the context and the value channels copied to head-major order, both
/// dense `[batch][tokens][heads * head_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnOut<R> {
    /// `v @ softmax(q^T k)^T`, the attention-weighted values.
    pub ctx: Vec<R>,
    /// The value channels in head-major order, the input of the positional-encoding convolution.
    pub v: Vec<R>,
}

/// Attention with plain sequential sums: the oracle (use `f64`).
#[cfg(any(test, feature = "test-support"))]
pub fn attn_oracle<R: Real>(shape: &AttnShape, qkv: &[R], layout: Layout) -> AttnOut<R> {
    attention(shape, qkv, layout, |terms| {
        terms.iter().fold(R::ZERO, |a, t| a + *t)
    })
}

/// Attention with the kernel's reduction order: the softmax sum is each thread's strided partial
/// sums folded by the block's butterfly ([`block_sum`]); everything else is sequential.
pub fn attn_emulate(shape: &AttnShape, qkv: &[f32], layout: Layout) -> AttnOut<f32> {
    attention(shape, qkv, layout, |terms| {
        block_sum(&strided_sums(terms.len(), |i| terms[i]))
    })
}

fn attention<R: Real>(
    shape: &AttnShape,
    qkv: &[R],
    layout: Layout,
    sum: impl Fn(&[R]) -> R,
) -> AttnOut<R> {
    let AttnShape {
        batch,
        tokens,
        heads,
        key_dim: kd,
        head_dim: hd,
        scale,
    } = *shape;
    let span = 2 * kd + hd;
    let scale = R::from_f32(scale);
    let mut ctx = Vec::with_capacity(batch * tokens * heads * hd);
    let mut v = Vec::with_capacity(batch * tokens * heads * hd);
    for n in 0..batch {
        for query in 0..tokens {
            for head in 0..heads {
                let at = |t: usize, c: usize| qkv[layout.at(n, t, head * span + c)];
                let scores: Vec<R> = (0..tokens)
                    .map(|j| {
                        (0..kd).fold(R::ZERO, |a, d| a + (at(query, d) * scale) * at(j, kd + d))
                    })
                    .collect();
                let largest = scores
                    .iter()
                    .fold(R::NEG_INFINITY, |a, s| if *s > a { *s } else { a });
                let exps: Vec<R> = scores.iter().map(|s| (*s - largest).exp()).collect();
                let total = sum(&exps);
                for e in 0..hd {
                    ctx.push(
                        (0..tokens).fold(R::ZERO, |a, j| a + at(j, 2 * kd + e) * (exps[j] / total)),
                    );
                    v.push(at(query, 2 * kd + e));
                }
            }
        }
    }
    AttnOut { ctx, v }
}

/// The candidates of the second selection: `cand[i][r * nc + c] = cls[i][ids[i][r]][c]`
/// (`yolo_gather_scores_f32`). `ids` holds the first selection's anchor index per image and rank; a
/// rank with nothing selected ([`NONE`]) gathers NaN, which the second selection never picks.
pub fn gather_scores(cls: &[f32], anchors: usize, nc: usize, ids: &[Vec<u32>]) -> Vec<f32> {
    let mut out = Vec::new();
    for (image, rows) in ids.iter().enumerate() {
        for anchor in rows {
            if *anchor == NONE.0 {
                out.extend(std::iter::repeat_n(f32::NAN, nc));
                continue;
            }
            let base = (image * anchors + *anchor as usize) * nc;
            out.extend_from_slice(&cls[base..base + nc]);
        }
    }
    out
}

/// One selection's result for one image: the `(id, score)` of each rank, best first.
pub type Ranked = Vec<(u32, f32)>;

/// Output rows `[x1, y1, x2, y2, score, class]` per image and rank (`yolo_decode_rows_f32`):
/// `first` is the anchor selection, `second` the candidate selection, `boxes` the flat
/// `[image][anchor][4]` distances. A rank with no candidate ([`NONE`]) is a zero row.
pub fn decode_rows(
    boxes: &[f32],
    anchors: usize,
    nc: usize,
    levels: &Levels,
    (first, second): (&[Ranked], &[Ranked]),
) -> Vec<f32> {
    let mut out = Vec::new();
    for (image, (anchor_rank, picks)) in first.iter().zip(second).enumerate() {
        for (candidate, score) in picks {
            if *candidate == NONE.0 {
                out.extend([0.0; 6]);
                continue;
            }
            let anchor = anchor_rank[*candidate as usize / nc].0 as usize;
            let level = (0..3)
                .rev()
                .find(|l| anchor >= levels.offsets[*l])
                .unwrap_or(0);
            let local = anchor - levels.offsets[level];
            let (x, y) = (local % levels.widths[level], local / levels.widths[level]);
            let (ax, ay) = (x as f32 + 0.5, y as f32 + 0.5);
            let b = (image * anchors + anchor) * 4;
            let s = levels.strides[level];
            out.extend([
                (ax - boxes[b]) * s,
                (ay - boxes[b + 1]) * s,
                (ax + boxes[b + 2]) * s,
                (ay + boxes[b + 3]) * s,
                *score,
                (*candidate as usize % nc) as f32,
            ]);
        }
    }
    out
}
