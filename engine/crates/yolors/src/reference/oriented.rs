//! The oriented-box head's post-processing written straight from Ultralytics 8.4.220, in `f64`:
//! the DFL expectation (`DFL.forward`), `dist2rbox` with the head's angle (`utils/tal.py`), the
//! best-300 selection of `Detect.postprocess` for the one-to-one head, and
//! `non_max_suppression(rotated=True)` for the one-to-many head: candidates above the score floor,
//! sorted best first (equal scores to the lower anchor), a candidate dropped when any EARLIER
//! candidate has a probabilistic `IoU` with it above the threshold (`TorchNMS.fast_nms`), the first
//! 300 kept. It is the oracle of the engine's no-sort formulation of the same rule.

use gpu_nn::reference::obb::{CLASS_OFFSET, probiou, rbox};
use gpu_nn::shape::{AngleForm, Suppress};

use super::decode::{Level, selection};
use super::tensor::Tensor;

/// The side distances `[n, 4, anchors]` of raw box channels `[n, 4 * reg_max, anchors]`: the
/// softmax expectation over the bins of each side, or the values themselves when `reg_max` is 1.
#[must_use]
pub fn distances(raw: &Tensor, reg_max: usize) -> Tensor {
    if reg_max == 1 {
        return raw.clone();
    }
    let (n, anchors) = (raw.shape[0], raw.shape[2]);
    let mut data = Vec::with_capacity(n * 4 * anchors);
    for image in 0..n {
        for side in 0..4 {
            for a in 0..anchors {
                let at = |b: usize| {
                    f64::from(raw.data[(image * 4 * reg_max + side * reg_max + b) * anchors + a])
                };
                let top = (0..reg_max).map(at).fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = (0..reg_max).map(|b| (at(b) - top).exp()).sum();
                let mean: f64 = (0..reg_max)
                    .map(|b| (at(b) - top).exp() / total * b as f64)
                    .sum();
                data.push(mean as f32);
            }
        }
    }
    Tensor::new(vec![n, 4, anchors], data)
}

/// The decoded boxes `[n][anchors][5]` (`x, y, w, h, angle`, input pixels) of distances
/// `[n, 4, anchors]` and raw angles `[n, 1, anchors]`.
#[must_use]
pub fn boxes(
    dist: &Tensor,
    angle: &Tensor,
    levels: &[Level],
    form: AngleForm,
) -> Vec<Vec<[f64; 5]>> {
    let (n, anchors) = (dist.shape[0], dist.shape[2]);
    (0..n)
        .map(|image| {
            let mut offset = 0;
            let mut out = Vec::with_capacity(anchors);
            for level in levels {
                for local in 0..level.h * level.w {
                    let a = offset + local;
                    let d = |side: usize| f64::from(dist.data[(image * 4 + side) * anchors + a]);
                    let point = (
                        (local % level.w) as f64 + 0.5,
                        (local / level.w) as f64 + 0.5,
                    );
                    out.push(rbox(
                        [d(0), d(1), d(2), d(3)],
                        f64::from(angle.data[image * anchors + a]),
                        point,
                        (f64::from(level.stride), form),
                    ));
                }
                offset += level.h * level.w;
            }
            out
        })
        .collect()
}

fn row(rbox: &[f64; 5], score: f32, class: usize) -> [f32; 7] {
    [
        rbox[0] as f32,
        rbox[1] as f32,
        rbox[2] as f32,
        rbox[3] as f32,
        score,
        class as f32,
        rbox[4] as f32,
    ]
}

/// The one-to-one head's rows `[n, k, 7]`: the best `k` anchors by their best class, then the best
/// `k` (anchor, class) pairs among them (`Detect.postprocess`, the angle gathered with the box).
#[must_use]
pub fn rows_topk(boxes: &[Vec<[f64; 5]>], probs: &Tensor) -> Tensor {
    let (n, anchors) = (probs.shape[0], probs.shape[2]);
    let k = 300.min(anchors);
    let mut rows = Vec::with_capacity(n * k * 7);
    for (image, image_boxes) in boxes.iter().enumerate() {
        for (anchor, class, score) in selection(probs, image, k) {
            rows.extend(row(&image_boxes[anchor], score, class));
        }
    }
    Tensor::new(vec![n, k, 7], rows)
}

/// The one-to-many head's rows `[n, k, 7]`, zero padded: `non_max_suppression(rotated=True)`.
#[must_use]
pub fn rows_nms(boxes: &[Vec<[f64; 5]>], probs: &Tensor, rule: &Suppress) -> Tensor {
    let (n, nc, anchors) = (probs.shape[0], probs.shape[1], probs.shape[2]);
    let k = 300.min(anchors);
    let offset = if rule.agnostic {
        0.0
    } else {
        f64::from(CLASS_OFFSET)
    };
    let mut rows = vec![0.0f32; n * k * 7];
    for (image, image_boxes) in boxes.iter().enumerate() {
        let class_of = |a: usize| {
            (0..nc).fold((0, f32::NEG_INFINITY), |acc, c| {
                let v = probs.data[(image * nc + c) * anchors + a];
                if v > acc.1 { (c, v) } else { acc }
            })
        };
        let mut candidates: Vec<(usize, usize, f32)> = (0..anchors)
            .map(|a| (a, class_of(a)))
            .filter(|(_, (_, score))| *score > rule.conf)
            .map(|(a, (c, score))| (a, c, score))
            .collect();
        candidates.sort_by(|x, y| {
            y.2.partial_cmp(&x.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.0.cmp(&y.0))
        });
        let shifted: Vec<[f64; 5]> = candidates
            .iter()
            .map(|(a, c, _)| {
                let b = image_boxes[*a];
                [
                    b[0] + *c as f64 * offset,
                    b[1] + *c as f64 * offset,
                    b[2],
                    b[3],
                    b[4],
                ]
            })
            .collect();
        let iou = f64::from(rule.iou);
        let kept = (0..candidates.len())
            .filter(|j| !(0..*j).any(|i| probiou(&shifted[i], &shifted[*j]) > iou))
            .take(k);
        for (slot, j) in kept.enumerate() {
            let (a, c, score) = candidates[j];
            let at = (image * k + slot) * 7;
            rows[at..at + 7].copy_from_slice(&row(&image_boxes[a], score, c));
        }
    }
    Tensor::new(vec![n, k, 7], rows)
}
