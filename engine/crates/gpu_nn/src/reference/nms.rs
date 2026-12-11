//! Host side of the axis-aligned NMS kernels of the `yolo` area (K10, `engine/kernels/op-nn-kernels/src/yolo/nms.rs`).
//!
//! Like [`super::yolo`], the bodies are generic over [`Real`]: `f64` is the oracle, `f32` the kernel as
//! written. Sources, Ultralytics 8.4.220 `engine/exporter.py` `NMSModel.forward` (score filter `> conf`,
//! `multiplier * (box / size)` with `multiplier = 1 / max(classes, 1)`, class-wise shift by
//! `class * multiplier`, `[: max_det]`, zero padding) and `torchvision.ops.nms` (greedy suppression
//! when the overlap is above the threshold; the ONNX export is `NonMaxSuppression`, which keeps the
//! lower index among equal scores). The detect path has no `max_det * 5` top-k before the NMS: that
//! branch of `NMSModel` is TensorFlow and OBB-ONNX only (`tests/export/test_yolo_converter.py`
//! `test_nms_export_has_no_top_k_before_nms` pins it for the ONNX detect export).

use std::cmp::Ordering;

use super::real::Real;
use super::yolo::Ranked;
use crate::shape::{AnchorLevels, Scaling, SuppressParams};

/// `[x1, y1, x2, y2]` of every anchor from its four side distances (`yolo_boxes_f32`): `dist` is
/// `[batch][anchors][4]` (left, top, right, bottom), anchors level by level in `y * width + x` order,
/// anchor points at cell centres.
pub fn boxes<R: Real>(
    dist: &[R],
    (batch, anchors): (usize, usize),
    levels: &AnchorLevels,
) -> Vec<R> {
    let mut out = Vec::with_capacity(batch * anchors * 4);
    for n in 0..batch {
        for a in 0..anchors {
            let level = (1..levels.count)
                .rev()
                .find(|l| a >= levels.offsets[*l])
                .unwrap_or(0);
            let local = a - levels.offsets[level];
            let (x, y) = (local % levels.widths[level], local / levels.widths[level]);
            let (ax, ay) = (R::from_f32(x as f32 + 0.5), R::from_f32(y as f32 + 0.5));
            let s = R::from_f32(levels.strides[level]);
            let d = (n * anchors + a) * 4;
            out.extend([
                (ax - dist[d]) * s,
                (ay - dist[d + 1]) * s,
                (ax + dist[d + 2]) * s,
                (ay + dist[d + 3]) * s,
            ]);
        }
    }
    out
}

fn larger<R: Real>(a: R, b: R) -> R {
    if b > a { b } else { a }
}

fn smaller<R: Real>(a: R, b: R) -> R {
    if b < a { b } else { a }
}

/// `torchvision.ops.nms`'s overlap of two boxes; NaN (two boxes without area) suppresses nothing.
#[must_use]
pub fn overlap<R: Real>(a: &[R; 4], b: &[R; 4]) -> R {
    let w = larger(smaller(a[2], b[2]) - larger(a[0], b[0]), R::ZERO);
    let h = larger(smaller(a[3], b[3]) - larger(a[1], b[1]), R::ZERO);
    let inter = w * h;
    inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
}

/// The kept anchors of every image, best first, as `(anchor, score)` ranks padded with `(0, 0.0)` to `k`
/// (`yolo_nms_f32`): `boxes` is `[batch][anchors][4]`, `best` and `class` `[batch][anchors]`.
///
/// Image `n` is suppressed by `params[n]`: a candidate is an anchor whose best score is above
/// `rule.conf`; the best remaining candidate is kept and every other candidate overlapping it above
/// `rule.iou` is dropped, equal scores going to the lower anchor, until `min(max_det, k)` are kept;
/// the ranks past that are padding.
///
/// # Panics
///
/// When the slices are not `batch * anchors` long (`boxes` four times that) or `params` is not
/// `batch` long.
pub fn select<R: Real>(
    (boxes, best, class): (&[R], &[R], &[u32]),
    (batch, anchors, k): (usize, usize, usize),
    params: &[SuppressParams],
    scaling: Scaling,
) -> Vec<Ranked> {
    assert_eq!(params.len(), batch, "one suppression per image");
    let (multiplier, size) = (R::from_f32(scaling.multiplier), R::from_f32(scaling.size));
    (0..batch)
        .map(|n| {
            let SuppressParams { rule, max_det } = params[n];
            let (conf, iou) = (R::from_f32(rule.conf), R::from_f32(rule.iou));
            let limit = k.min(max_det as usize);
            let base = n * anchors;
            let scaled = |a: usize| -> [R; 4] {
                let shift = R::from_f32(class[base + a] as f32) * multiplier;
                let b = &boxes[(base + a) * 4..(base + a) * 4 + 4];
                [0, 1, 2, 3].map(|i| {
                    let v = multiplier * (b[i] / size);
                    if rule.agnostic { v } else { v + shift }
                })
            };
            let mut live: Vec<usize> = (0..anchors).filter(|a| best[base + a] > conf).collect();
            live.sort_by(|x, y| {
                best[base + y]
                    .partial_cmp(&best[base + x])
                    .unwrap_or(Ordering::Equal)
                    .then(x.cmp(y))
            });
            let mut kept: Ranked = Vec::new();
            while kept.len() < limit && !live.is_empty() {
                let chosen = live.remove(0);
                let reference = scaled(chosen);
                // `ovr > thresh` suppresses; NaN compares as neither side, so it keeps the box.
                live.retain(|a| {
                    overlap(&reference, &scaled(*a)).partial_cmp(&iou) != Some(Ordering::Greater)
                });
                kept.push((chosen as u32, best[base + chosen].to_f64() as f32));
            }
            kept.resize(k, (0, 0.0));
            kept
        })
        .collect()
}

/// Rows `[x1, y1, x2, y2, score, class, extras..]` of the kept anchors (`yolo_rows_nms_f32`): `extra` is
/// `[batch][anchors][e]`, `sel` the ranks [`select`] returned, a rank with a score of zero a zero row.
pub fn rows(
    (boxes, class, extra): (&[f32], &[u32], &[f32]),
    (anchors, e): (usize, usize),
    sel: &[Ranked],
) -> Vec<f32> {
    let mut out = Vec::new();
    for (n, ranks) in sel.iter().enumerate() {
        for (anchor, score) in ranks {
            if *score > 0.0 {
                let at = n * anchors + *anchor as usize;
                out.extend_from_slice(&boxes[at * 4..at * 4 + 4]);
                out.extend([*score, class[at] as f32]);
                out.extend_from_slice(&extra[at * e..(at + 1) * e]);
            } else {
                out.extend(std::iter::repeat_n(0.0, 6 + e));
            }
        }
    }
    out
}
