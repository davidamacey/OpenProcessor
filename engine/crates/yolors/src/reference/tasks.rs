//! The segmentation and pose heads of the host reference, written from Ultralytics 8.4.220
//! (`nn/modules/head.py` `Segment`, `Segment26`, `Pose`, `Pose26`, `nn/modules/block.py` `Proto`, `Proto26`,
//! `utils/ops.py` `process_mask`): the same layers as the lowering, but NCHW, with no fused epilogue and no
//! re-laid weight, the keypoints decoded in `f64` and the masks assembled by the oracle of the mask kernels.

use gpu_nn::reference::segpose::{mask_logits, masks as assemble, unpack};
use gpu_nn::shape::{KeypointForm, Layout};

use super::decode::{Level, selection};
use super::model::{conv, join, plain};
use super::ops::{Act, add, conv_transpose2, conv2d, upsample2};
use super::tensor::{Tensor, Weights};

/// `[n, c, h, w]` to `[n, c, h * w]`.
fn flatten(x: &Tensor) -> Tensor {
    let (n, c, h, w) = x.dims();
    Tensor::new(vec![n, c, h * w], x.data.clone())
}

/// A three-layer branch `<name>.0`, `<name>.1`, `<name>.2` (`Conv`, `Conv`, plain 1x1) of one level, flat.
pub(super) fn branch(w: &Weights, name: &str, x: &Tensor) -> Tensor {
    let t = conv(
        w,
        &format!("{name}.1"),
        &conv(w, &format!("{name}.0"), x, (1, true)),
        (1, true),
    );
    flatten(&plain(w, &format!("{name}.2"), &t))
}

/// `Pose26`'s keypoint branch of one level: trunk `<trunk>` (two `Conv`) then the 1x1 `<tail>`, flat.
pub(super) fn trunk_and_tail(w: &Weights, (trunk, tail): (&str, &str), x: &Tensor) -> Tensor {
    let t = conv(
        w,
        &format!("{trunk}.1"),
        &conv(w, &format!("{trunk}.0"), x, (1, true)),
        (1, true),
    );
    flatten(&plain(w, tail, &t))
}

/// `Proto.forward` or `Proto26.forward`: `[n, nm, 2h, 2w]` over the head's input maps.
pub(super) fn protos(w: &Weights, name: &str, levels: &[&Tensor], proto26: bool) -> Tensor {
    let p = format!("{name}.proto");
    let mut x = levels[0].clone();
    if proto26 {
        for (i, level) in levels[1..].iter().enumerate() {
            let refined = conv(w, &format!("{p}.feat_refine.{i}"), level, (1, true));
            let mut up = refined;
            for _ in 0..=i {
                up = upsample2(&up);
            }
            x = add(&x, &up);
        }
        x = conv(w, &format!("{p}.feat_fuse"), &x, (1, true));
    }
    let x = conv(w, &format!("{p}.cv1"), &x, (1, true));
    let x = conv_transpose2(
        &x,
        w.get(&format!("{p}.upsample.weight")),
        w.get(&format!("{p}.upsample.bias")),
    );
    let x = conv(w, &format!("{p}.cv2"), &x, (1, true));
    conv2d(
        &x,
        w.get(&format!("{p}.cv3.conv.weight")),
        w.get(&format!("{p}.cv3.conv.bias")),
        (1, 1),
        Act::Silu,
    )
}

/// The one-to-one rows `[n, k, 6 + e]`: `Detect.postprocess` over `boxes` `[n, 4, anchors]` (distances),
/// `probs` `[n, nc, anchors]` and the extras `[n, e, anchors]` of the selected anchors.
pub(super) fn rows_with(
    (boxes, probs, extra): (&Tensor, &Tensor, &Tensor),
    levels: &[Level],
) -> Tensor {
    let rows = super::decode::postprocess(boxes, probs, levels);
    let (n, k) = (rows.shape[0], rows.shape[1]);
    let (e, anchors) = (extra.shape[1], extra.shape[2]);
    let mut out = Vec::with_capacity(n * k * (6 + e));
    for image in 0..n {
        let picked = selection(probs, image, k);
        for (rank, (anchor, _, _)) in picked.iter().enumerate() {
            out.extend_from_slice(&rows.data[(image * k + rank) * 6..(image * k + rank) * 6 + 6]);
            out.extend((0..e).map(|j| extra.data[(image * e + j) * anchors + anchor]));
        }
    }
    Tensor::new(vec![n, k, 6 + e], out)
}

/// `Pose.kpts_decode` / `Pose26.kpts_decode` (export branch) of raw keypoints `[n, nk, anchors]` into
/// `[n, nk, anchors]`, in `f64`.
pub(super) fn decode_keypoints(
    raw: &Tensor,
    levels: &[Level],
    (dims, form): (usize, KeypointForm),
) -> Tensor {
    let (n, nk, anchors) = (raw.shape[0], raw.shape[1], raw.shape[2]);
    let mut out = vec![0.0f32; raw.data.len()];
    for image in 0..n {
        let mut base = 0;
        for level in levels {
            for local in 0..level.h * level.w {
                let a = base + local;
                let (x, y) = (
                    (local % level.w) as f64 + 0.5,
                    (local / level.w) as f64 + 0.5,
                );
                let stride = f64::from(level.stride);
                for j in 0..nk {
                    let at = (image * nk + j) * anchors + a;
                    let v = f64::from(raw.data[at]);
                    out[at] = match j % dims {
                        2 => (1.0 / (1.0 + (-v).exp())) as f32,
                        axis => {
                            let centre = if axis == 0 { x } else { y };
                            match form {
                                KeypointForm::Plain => ((v + centre) * stride) as f32,
                                KeypointForm::Scaled => {
                                    ((v * 2.0 + (centre - 0.5)) * stride) as f32
                                }
                            }
                        }
                    };
                }
            }
            base += level.h * level.w;
        }
    }
    Tensor::new(raw.shape.clone(), out)
}

/// The masks of the leading `count` rows of every image of a segmentation answer: `rows` `[n, k, 6 + nm]`
/// and the prototypes `[n, nm, h, w]`, as `process_mask(upsample=True)` assembles them (`n * count` masks of
/// `input_hw` bytes of 0 or 1).
#[must_use]
pub fn masks_of(
    rows: &Tensor,
    protos: &Tensor,
    (input_hw, count): ((usize, usize), usize),
) -> Vec<Vec<u8>> {
    let (n, k, stride) = (rows.shape[0], rows.shape[1], rows.shape[2]);
    let (_, nm, mh, mw) = protos.dims();
    // `[n][texel][nm]` from the prototypes' channel-first layout.
    let mut dense = Vec::with_capacity(protos.data.len());
    for image in 0..n {
        for t in 0..mh * mw {
            dense.extend((0..nm).map(|m| f64::from(protos.data[(image * nm + m) * mh * mw + t])));
        }
    }
    let wide: Vec<f64> = rows.data.iter().map(|v| f64::from(*v)).collect();
    let logits = mask_logits(
        (&dense, Layout::dense(mh, mw, nm)),
        (&wide, stride),
        (n, k, mh * mw, nm),
    );
    let words = assemble(&logits, (&wide, stride), (n, k), ((mh, mw), input_hw));
    let per = (input_hw.0 * input_hw.1).div_ceil(4);
    let mut out = Vec::new();
    for image in 0..n {
        for rank in 0..count.min(k) {
            let at = (image * k + rank) * per;
            out.push(unpack(&words[at..at + per], input_hw.0 * input_hw.1));
        }
    }
    out
}

/// The serving recipe of the one-to-many heads: `non_max_suppression`'s defaults of the product
/// (`src/domain/model_families.py`: score above 0.25, `IoU` above 0.7, class-agnostic, 300 rows).
const NMS_CONF: f32 = 0.25;
const NMS_IOU: f32 = 0.7;

/// `[x1, y1, x2, y2]` of every anchor of every image (`dist2bbox` times the stride, anchors at cell centres).
fn xyxy(dist: &Tensor, levels: &[Level]) -> Vec<Vec<[f32; 4]>> {
    let (n, anchors) = (dist.shape[0], dist.shape[2]);
    (0..n)
        .map(|image| {
            let mut out = Vec::with_capacity(anchors);
            let mut base = 0;
            for level in levels {
                for local in 0..level.h * level.w {
                    let a = base + local;
                    let d = |side: usize| dist.data[(image * 4 + side) * anchors + a];
                    let (ax, ay) = (
                        (local % level.w) as f32 + 0.5,
                        (local / level.w) as f32 + 0.5,
                    );
                    out.push([
                        (ax - d(0)) * level.stride,
                        (ay - d(1)) * level.stride,
                        (ax + d(2)) * level.stride,
                        (ay + d(3)) * level.stride,
                    ]);
                }
                base += level.h * level.w;
            }
            out
        })
        .collect()
}

/// `NMSModel` of Ultralytics 8.4.220 `engine/exporter.py` as the export recipe sets it: candidates above the
/// floor, boxes scaled by `1 / (classes * size)`, greedy suppression above the `IoU` threshold in score order
/// (equal scores to the lower anchor), the first `k` rows kept with their extras, zero padded to
/// `k = min(300, anchors)`. This is the oracle of kernel K10.
fn rows_nms(
    (dist, probs, extra): (&Tensor, &Tensor, &Tensor),
    levels: &[Level],
    size: usize,
) -> Tensor {
    let (n, nc, anchors) = (probs.shape[0], probs.shape[1], probs.shape[2]);
    let (e, k) = (extra.shape[1], 300.min(anchors));
    let boxes = xyxy(dist, levels);
    let scale = 1.0 / nc.max(1) as f32 / size as f32;
    let mut out = vec![0.0f32; n * k * (6 + e)];
    for image in 0..n {
        let p = |c: usize, a: usize| probs.data[(image * nc + c) * anchors + a];
        let best = |a: usize| {
            (0..nc).fold((0usize, f32::NEG_INFINITY), |acc, c| {
                if p(c, a) > acc.1 { (c, p(c, a)) } else { acc }
            })
        };
        let mut candidates: Vec<(usize, usize, f32)> = (0..anchors)
            .map(|a| (a, best(a)))
            .filter(|(_, (_, s))| *s > NMS_CONF)
            .map(|(a, (c, s))| (a, c, s))
            .collect();
        candidates.sort_by(|x, y| y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)));
        let scaled = |a: usize| boxes[image][a].map(|v| v * scale);
        let iou = |a: [f32; 4], b: [f32; 4]| {
            let inter = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0)
                * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        };
        let mut kept: Vec<(usize, usize, f32)> = Vec::new();
        for c in &candidates {
            if kept
                .iter()
                .all(|q| iou(scaled(q.0), scaled(c.0)) <= NMS_IOU)
            {
                kept.push(*c);
            }
        }
        for (slot, (a, class, score)) in kept.into_iter().take(k).enumerate() {
            let at = (image * k + slot) * (6 + e);
            out[at..at + 4].copy_from_slice(&boxes[image][a]);
            out[at + 4] = score;
            out[at + 5] = class as f32;
            for j in 0..e {
                out[at + 6 + j] = extra.data[(image * e + j) * anchors + a];
            }
        }
    }
    Tensor::new(vec![n, k, 6 + e], out)
}

/// The rows of a head over `(distances, probabilities, extras)`: the one-to-one selection, or with `nms`
/// (the network input's side) the one-to-many head's suppression.
fn rows(inputs: (&Tensor, &Tensor, &Tensor), levels: &[Level], nms: Option<usize>) -> Tensor {
    match nms {
        None => rows_with(inputs, levels),
        Some(size) => rows_nms(inputs, levels, size),
    }
}

/// The segmentation head over the levels' maps: `(rows [n, k, 6 + nm], coefficients [n, nm, anchors],
/// prototypes [n, nm, 2h, 2w])`.
pub(super) fn segment(
    w: &Weights,
    (name, prefix): (&str, &str),
    levels: &[&Tensor],
    (boxes, probs, geometry): (&Tensor, &Tensor, &[Level]),
    (proto26, nms): (bool, Option<usize>),
) -> (Tensor, Tensor, Tensor) {
    let parts: Vec<Tensor> = levels
        .iter()
        .enumerate()
        .map(|(l, x)| branch(w, &format!("{name}.{prefix}cv4.{l}"), x))
        .collect();
    let coeffs = join(&parts);
    let rows = rows((boxes, probs, &coeffs), geometry, nms);
    (rows, coeffs, protos(w, name, levels, proto26))
}

/// The pose head over the levels' maps: `(rows [n, k, 6 + nk], raw keypoints [n, nk, anchors])`.
pub(super) fn pose(
    w: &Weights,
    (name, prefix): (&str, &str),
    levels: &[&Tensor],
    (boxes, probs, geometry): (&Tensor, &Tensor, &[Level]),
    (dims, form, nms): (usize, KeypointForm, Option<usize>),
) -> (Tensor, Tensor) {
    let parts: Vec<Tensor> = levels
        .iter()
        .enumerate()
        .map(|(l, x)| {
            let trunk = format!("{name}.{prefix}cv4.{l}");
            match form {
                KeypointForm::Scaled => branch(w, &trunk, x),
                KeypointForm::Plain => {
                    trunk_and_tail(w, (&trunk, &format!("{name}.{prefix}cv4_kpts.{l}")), x)
                }
            }
        })
        .collect();
    let raw = join(&parts);
    let decoded = decode_keypoints(&raw, geometry, (dims, form));
    (rows((boxes, probs, &decoded), geometry, nms), raw)
}
