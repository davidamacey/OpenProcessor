//! Host side of the `obb` area: the oriented-box decode, the rotated suppression and the two row
//! writers (`engine/kernels/op-nn-kernels/src/obb/`).
//!
//! Like [`super::yolo`], the bodies are generic over [`Real`]: `f64` is the oracle, `f32` the kernel
//! as written. Sources, Ultralytics 8.4.220: `utils/tal.py` `dist2rbox` (decode), `utils/metrics.py`
//! `batch_probiou` and `_get_covariance_matrix`, `utils/nms.py` `non_max_suppression(rotated=True)`
//! and `TorchNMS.fast_nms` (suppression), `nn/modules/head.py` `OBB.forward_head` and
//! `OBB26.forward_head` (the angle).
//!
//! Fast-NMS is not greedy NMS: a box is dropped when ANY box ranked before it overlaps it above the
//! threshold, whether or not that earlier box was dropped itself. "Ranked before" is a higher score,
//! and equal scores go to the lower index. `torch.argsort(descending=True)` is unspecified for ties
//! (measured: index order for a handful of boxes, another order for a few hundred), so the engine's
//! rule is the one of its own top-k, and exact ties are outside the equality tests.
//! `regularize_rboxes` (`utils/ops.py`) is defined in 8.4.220 and called nowhere, so no step applies it.

use super::real::Real;
use super::select::NONE;
use super::yolo::Ranked;
use crate::shape::{AngleForm, Levels, Suppress};

/// The `PyTorch` eps of `batch_probiou`.
const EPS: f32 = 1e-7;
/// Added to the centre of a class-aware box, per class index, in input pixels (`max_wh` of
/// `non_max_suppression`).
pub const CLASS_OFFSET: f32 = 7680.0;

/// Centre x, centre y, width, height and angle of one anchor from its four side distances and its
/// raw angle (`dist2rbox` times the stride; the angle is not scaled).
#[must_use]
pub fn rbox<R: Real>(
    d: [R; 4],
    raw_angle: R,
    anchor: (R, R),
    (stride, form): (R, AngleForm),
) -> [R; 5] {
    let two = R::from_f32(2.0);
    let theta = match form {
        AngleForm::SigmoidShifted => {
            (R::ONE / (R::ONE + (-raw_angle).exp()) - R::from_f32(0.25)) * R::PI
        }
        AngleForm::Raw => raw_angle,
    };
    let (cos, sin) = (theta.cos(), theta.sin());
    let (xf, yf) = ((d[2] - d[0]) / two, (d[3] - d[1]) / two);
    let (x, y) = (xf * cos - yf * sin, xf * sin + yf * cos);
    [
        (x + anchor.0) * stride,
        (y + anchor.1) * stride,
        (d[0] + d[2]) * stride,
        (d[1] + d[3]) * stride,
        theta,
    ]
}

/// The decoded boxes `[batch][anchors][5]` (`obb_decode_f32`): `dist` is `[batch][anchors][4]`
/// (left, top, right, bottom), `angle` `[batch][anchors]`, anchors level by level in
/// `y * width + x` order, anchor points at cell centres.
pub fn decode<R: Real>(
    (dist, angle): (&[R], &[R]),
    (batch, anchors): (usize, usize),
    levels: &Levels,
    form: AngleForm,
) -> Vec<R> {
    let mut out = Vec::with_capacity(batch * anchors * 5);
    for n in 0..batch {
        for a in 0..anchors {
            let level = (0..3).rev().find(|l| a >= levels.offsets[*l]).unwrap_or(0);
            let local = a - levels.offsets[level];
            let (x, y) = (local % levels.widths[level], local / levels.widths[level]);
            let at = n * anchors + a;
            let d = [
                dist[at * 4],
                dist[at * 4 + 1],
                dist[at * 4 + 2],
                dist[at * 4 + 3],
            ];
            let point = (R::from_f32(x as f32 + 0.5), R::from_f32(y as f32 + 0.5));
            out.extend(rbox(
                d,
                angle[at],
                point,
                (R::from_f32(levels.strides[level]), form),
            ));
        }
    }
    out
}

/// `[[a, c], [c, b]]` of the Gaussian of a box (`_get_covariance_matrix`).
fn covariance<R: Real>(b: &[R; 5]) -> (R, R, R) {
    let twelve = R::from_f32(12.0);
    let (a, bb) = (b[2] * b[2] / twelve, b[3] * b[3] / twelve);
    let (cos, sin) = (b[4].cos(), b[4].sin());
    let (cos2, sin2) = (cos * cos, sin * sin);
    (
        a * cos2 + bb * sin2,
        a * sin2 + bb * cos2,
        (a - bb) * cos * sin,
    )
}

fn clamp<R: Real>(v: R, low: R, high: R) -> R {
    if v < low {
        low
    } else if v > high {
        high
    } else {
        v
    }
}

/// The probabilistic `IoU` of box `o1` against `o2` (`batch_probiou`, one pair; `o1` is the earlier
/// box, as in the upper triangle `fast_nms` reads).
#[must_use]
pub fn probiou<R: Real>(o1: &[R; 5], o2: &[R; 5]) -> R {
    let eps = R::from_f32(EPS);
    let (a1, b1, c1) = covariance(o1);
    let (a2, b2, c2) = covariance(o2);
    let (dx, dy) = (o1[0] - o2[0], o1[1] - o2[1]);
    let (sa, sb, sc) = (a1 + a2, b1 + b2, c1 + c2);
    let det = determinant(sa, sb, sc);
    let t1 = ((sa * square(dy) + sb * square(dx)) / (det + eps)) * R::from_f32(0.25);
    let t2 = ((sc * (o2[0] - o1[0]) * dy) / (det + eps)) * R::from_f32(0.5);
    let own = clamp(determinant(a1, b1, c1), R::ZERO, R::from_f32(f32::MAX))
        * clamp(determinant(a2, b2, c2), R::ZERO, R::from_f32(f32::MAX));
    let t3 = (det / (R::from_f32(4.0) * own.sqrt() + eps) + eps).ln() * R::from_f32(0.5);
    let bd = clamp(t1 + t2 + t3, eps, R::from_f32(100.0));
    R::ONE - (R::ONE - (-bd).exp() + eps).sqrt()
}

fn square<R: Real>(x: R) -> R {
    x * x
}

/// `a * b - c * c`, the determinant of `[[a, c], [c, b]]`.
fn determinant<R: Real>(a: R, b: R, c: R) -> R {
    a * b - square(c)
}

/// Per anchor, its best score when it survives and `0.0` when it is below the floor or dropped
/// (`obb_suppress_f32`); `boxes` is `[batch][anchors][5]`, `best` and `class` `[batch][anchors]`.
///
/// # Panics
///
/// When the slices are not `batch * anchors` long.
pub fn suppress<R: Real>(
    (boxes, best, class): (&[R], &[R], &[u32]),
    (batch, anchors): (usize, usize),
    rule: &Suppress,
) -> Vec<R> {
    let conf = R::from_f32(rule.conf);
    let iou = R::from_f32(rule.iou);
    let offset = R::from_f32(if rule.agnostic { 0.0 } else { CLASS_OFFSET });
    let mut out = vec![R::ZERO; batch * anchors];
    for n in 0..batch {
        let base = n * anchors;
        let shifted = |i: usize| {
            let b = &boxes[(base + i) * 5..(base + i) * 5 + 5];
            let c = R::from_f32(class[base + i] as f32) * offset;
            [b[0] + c, b[1] + c, b[2], b[3], b[4]]
        };
        for j in 0..anchors {
            let s_j = best[base + j];
            if s_j.is_nan() || s_j <= conf {
                continue;
            }
            let later = shifted(j);
            let dropped = (0..anchors).any(|i| {
                let s_i = best[base + i];
                let before = s_i > s_j || (s_i == s_j && i < j);
                s_i > conf && before && probiou(&shifted(i), &later) > iou
            });
            if !dropped {
                out[base + j] = s_j;
            }
        }
    }
    out
}

/// Rows `[x, y, w, h, score, class, angle]` of the survivors, best first (`obb_rows_nms_f32`):
/// `sel` is the top-`k` of [`suppress`]'s output as `(anchor, score)` per rank, and a rank whose
/// score is not above zero is a zero row.
pub fn rows_nms((boxes, class): (&[f32], &[u32]), anchors: usize, sel: &[Ranked]) -> Vec<f32> {
    let mut out = Vec::new();
    for (n, ranks) in sel.iter().enumerate() {
        for (anchor, score) in ranks {
            if *score > 0.0 {
                let at = n * anchors + *anchor as usize;
                out.extend_from_slice(&boxes[at * 5..at * 5 + 4]);
                out.extend([*score, class[at] as f32, boxes[at * 5 + 4]]);
            } else {
                out.extend([0.0; 7]);
            }
        }
    }
    out
}

/// Rows `[x, y, w, h, score, class, angle]` of the one-to-one head (`obb_rows_topk_f32`): `first` is
/// the anchor selection, `second` the candidate selection over `first`'s anchors' class scores. A
/// rank with no candidate ([`NONE`]) is a zero row.
pub fn rows_topk(
    boxes: &[f32],
    (anchors, nc): (usize, usize),
    (first, second): (&[Ranked], &[Ranked]),
) -> Vec<f32> {
    let mut out = Vec::new();
    for (n, (anchor_rank, picks)) in first.iter().zip(second).enumerate() {
        for (candidate, score) in picks {
            if *candidate == NONE.0 {
                out.extend([0.0; 7]);
                continue;
            }
            let anchor = anchor_rank[*candidate as usize / nc].0 as usize;
            let at = n * anchors + anchor;
            out.extend_from_slice(&boxes[at * 5..at * 5 + 4]);
            out.extend([*score, (*candidate as usize % nc) as f32, boxes[at * 5 + 4]]);
        }
    }
    out
}
