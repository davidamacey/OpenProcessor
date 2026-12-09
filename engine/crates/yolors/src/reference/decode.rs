//! `Detect.postprocess` of Ultralytics 8.4.220 (`nn/modules/head.py`) for the one-to-one head:
//! boxes from distances (`dist2bbox`, `xywh = False`) times the stride, then the best `k`
//! anchors by their best class and the best `k` (anchor, class) pairs among them, with ties to
//! the lower index (the ONNX `TopK` rule the exported graph has).

use super::tensor::Tensor;

/// One feature level of the head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    /// Height of the level's map.
    pub h: usize,
    /// Width.
    pub w: usize,
    /// Its stride in input pixels.
    pub stride: f32,
}

/// Indices of the `k` best of `values`, best first, a NaN last, ties to the lower index.
pub(super) fn best(values: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| match (values[*a].is_nan(), values[*b].is_nan()) {
        (true, true) => a.cmp(b),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => values[*b]
            .partial_cmp(&values[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b)),
    });
    order.truncate(k);
    order
}

/// The two selections of `Detect.postprocess` for one image: the best `k` anchors by their best class,
/// then the best `k` (anchor, class) pairs among those anchors, as `(anchor, class, score)` best first.
pub(super) fn selection(probs: &Tensor, image: usize, k: usize) -> Vec<(usize, usize, f32)> {
    let (nc, anchors) = (probs.shape[1], probs.shape[2]);
    let p = |c: usize, a: usize| probs.data[(image * nc + c) * anchors + a];
    let top: Vec<f32> = (0..anchors)
        .map(|a| (0..nc).map(|c| p(c, a)).fold(f32::NEG_INFINITY, f32::max))
        .collect();
    let first = best(&top, k);
    let cand: Vec<f32> = first
        .iter()
        .flat_map(|a| (0..nc).map(move |c| (c, *a)))
        .map(|(c, a)| p(c, a))
        .collect();
    best(&cand, k)
        .into_iter()
        .map(|f| (first[f / nc], f % nc, cand[f]))
        .collect()
}

/// The `[n, k, 6]` rows of `boxes` `[n, 4, anchors]` (distances) and `probs` `[n, nc, anchors]`
/// (class probabilities), `k = min(300, anchors)`.
///
/// # Panics
///
/// When the anchors do not add up to the levels' maps.
#[must_use]
pub fn postprocess(boxes: &Tensor, probs: &Tensor, levels: &[Level]) -> Tensor {
    let (n, anchors) = (probs.shape[0], probs.shape[2]);
    assert_eq!(
        anchors,
        levels.iter().map(|l| l.h * l.w).sum::<usize>(),
        "anchors of the levels"
    );
    let k = 300.min(anchors);
    let mut rows = Vec::with_capacity(n * k * 6);
    for image in 0..n {
        for (anchor, class, score) in selection(probs, image, k) {
            let (level, local) = locate(levels, anchor);
            let (ax, ay) = (
                (local % level.w) as f32 + 0.5,
                (local / level.w) as f32 + 0.5,
            );
            let d = |side: usize| boxes.data[(image * 4 + side) * anchors + anchor];
            rows.extend([
                (ax - d(0)) * level.stride,
                (ay - d(1)) * level.stride,
                (ax + d(2)) * level.stride,
                (ay + d(3)) * level.stride,
                score,
                class as f32,
            ]);
        }
    }
    Tensor::new(vec![n, k, 6], rows)
}

/// The level of `anchor` and its index inside that level.
fn locate(levels: &[Level], mut anchor: usize) -> (Level, usize) {
    for l in levels {
        if anchor < l.h * l.w {
            return (*l, anchor);
        }
        anchor -= l.h * l.w;
    }
    unreachable_anchor()
}

#[cold]
fn unreachable_anchor() -> (Level, usize) {
    panic!("anchor past the last level")
}
