//! The segmentation and pose heads of the host reference, written from Ultralytics 8.4.220
//! (`nn/modules/head.py` `Segment`, `Segment26`, `Pose`, `Pose26`, `nn/modules/block.py` `Proto`, `Proto26`,
//! `utils/ops.py` `process_mask`): the same layers as the lowering, but NCHW, with no fused epilogue and no
//! re-laid weight, the keypoints decoded in `f64` and the masks assembled by the oracle of the mask kernels.

use gpu_nn::reference::nms::{rows as nms_rows_of, select};
use gpu_nn::reference::segpose::{mask_logits, masks as assemble, unpack};
use gpu_nn::shape::{AnchorLevels, KeypointForm, Layout, Scaling, Suppress, SuppressParams};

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

/// `NMSModel` of Ultralytics 8.4.220 `engine/exporter.py` as the spec's recipe sets it: candidates above the
/// score floor, boxes scaled by `multiplier * (box / size)` (class-wise NMS shifts them by
/// `class * multiplier`), greedy suppression above the `IoU` threshold in score order (equal scores to the
/// lower anchor), the first `k` rows kept with their extras, zero padded to `k = min(300, anchors)`. The
/// selection is [`gpu_nn::reference::nms::select`] in `f64`, the oracle of kernel K10, which the
/// `PyTorch` goldens of the tiny YOLO11 models hold to Ultralytics' own output.
fn rows_nms(
    (dist, probs, extra): (&Tensor, &Tensor, &Tensor),
    levels: &[Level],
    (rule, size): (&Suppress, usize),
) -> Tensor {
    let (n, nc, anchors) = (probs.shape[0], probs.shape[1], probs.shape[2]);
    let e = extra.shape[1];
    let boxes: Vec<f32> = xyxy(dist, levels).into_iter().flatten().flatten().collect();
    let (mut best, mut class) = (
        Vec::with_capacity(n * anchors),
        Vec::with_capacity(n * anchors),
    );
    for image in 0..n {
        for a in 0..anchors {
            let (c, s) = (0..nc).fold((0usize, f32::NEG_INFINITY), |acc, c| {
                let p = probs.data[(image * nc + c) * anchors + a];
                if p > acc.1 { (c, p) } else { acc }
            });
            best.push(s);
            class.push(c as u32);
        }
    }
    // `[n][anchor][e]` from the extras' `[n][e][anchor]`.
    let extras: Vec<f32> = (0..n)
        .flat_map(|image| {
            (0..anchors).flat_map(move |a| (0..e).map(move |j| (image * e + j) * anchors + a))
        })
        .map(|at| extra.data[at])
        .collect();
    suppress(
        (&boxes, &best, &class),
        (n, anchors, nc, &extras, e),
        (rule, size),
    )
}

/// The greedy suppression of the one-to-many heads over `boxes` `[n][anchors][4]`, each anchor's best class
/// score and class, and the rows of the kept anchors with their `e` extras (`[n][anchors][e]`): `[n, k, 6 + e]`,
/// `k = min(300, anchors)`.
fn suppress(
    (boxes, best, class): (&[f32], &[f32], &[u32]),
    (n, anchors, nc, extras, e): (usize, usize, usize, &[f32], usize),
    (rule, size): (&Suppress, usize),
) -> Tensor {
    let k = 300.min(anchors);
    let wide = |v: &[f32]| v.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>();
    let params = vec![
        SuppressParams {
            rule: *rule,
            max_det: u32::try_from(k).unwrap_or(u32::MAX),
        };
        n
    ];
    let sel = select(
        (&wide(boxes), &wide(best), class),
        (n, anchors, k),
        &params,
        Scaling::of(nc, (size, size)),
    );
    Tensor::new(
        vec![n, k, 6 + e],
        nms_rows_of((boxes, class, extras), (anchors, e), &sel),
    )
}

/// The original `YOLOv5` head over the levels' maps (yolov5 v7.0 `Detect.forward`): `(boxes [n, A, 4], scores
/// [n, A, nc], rows [n, k, 6])`, `A = pixels * na` with the anchors of a pixel together, each level after the last.
pub(super) fn anchor_head(
    w: &Weights,
    (name, na): (&str, usize),
    levels: &[&Tensor],
    (rule, size): (&Suppress, usize),
) -> (Tensor, Tensor, Tensor) {
    let anchors = w.get(&format!("{name}.anchors"));
    let n = levels[0].dims().0;
    let mut raw: Vec<f64> = Vec::new();
    let mut geometry = AnchorLevels {
        count: levels.len(),
        widths: [0; 4],
        offsets: [0; 4],
        strides: [0.0; 4],
    };
    let (mut pixels, mut nc) = (0, 0);
    let mut per_level: Vec<Vec<f64>> = Vec::new();
    for (l, x) in levels.iter().enumerate() {
        let out = plain(w, &format!("{name}.m.{l}"), x);
        let (_, c, h, wd) = out.dims();
        nc = c / na - 5;
        geometry.widths[l] = wd;
        geometry.offsets[l] = pixels;
        geometry.strides[l] = (size / h) as f32;
        pixels += h * wd;
        // `[n][pixel][channel]` of the sigmoid, in f64.
        per_level.push(
            (0..n)
                .flat_map(|i| {
                    let out = &out;
                    (0..h * wd).flat_map(move |p| {
                        (0..c).map(move |ch| {
                            let v = f64::from(out.data[(i * c + ch) * h * wd + p]);
                            1.0 / (1.0 + (-v).exp())
                        })
                    })
                })
                .collect(),
        );
    }
    // Images outermost: the levels' rows of one image are together.
    let counts: Vec<usize> = levels.iter().map(|x| x.dims().2 * x.dims().3).collect();
    for i in 0..n {
        for (l, rows) in per_level.iter().enumerate() {
            let width = na * (nc + 5);
            let start = i * counts[l] * width;
            raw.extend_from_slice(&rows[start..start + counts[l] * width]);
        }
    }
    let table: Vec<f64> = anchors.data.iter().map(|v| f64::from(*v)).collect();
    let (boxes, scores) =
        gpu_nn::reference::anchor::decode(&raw, &table, (n, pixels, na, nc), &geometry);
    let a = pixels * na;
    let (boxes32, scores32): (Vec<f32>, Vec<f32>) = (
        boxes.iter().map(|v| *v as f32).collect(),
        scores.iter().map(|v| *v as f32).collect(),
    );
    let (mut best, mut class) = (Vec::with_capacity(n * a), Vec::with_capacity(n * a));
    for row in scores32.chunks(nc) {
        let (c, s) = row
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |acc, (c, p)| {
                if *p > acc.1 { (c, *p) } else { acc }
            });
        best.push(s);
        class.push(c as u32);
    }
    let rows = suppress((&boxes32, &best, &class), (n, a, nc, &[], 0), (rule, size));
    (
        Tensor::new(vec![n, a, 4], boxes32),
        Tensor::new(vec![n, a, nc], scores32),
        rows,
    )
}

/// The rows of a head over `(distances, probabilities, extras)`: the one-to-one selection, or with `nms`
/// (the network input's side) the one-to-many head's suppression.
fn rows(
    inputs: (&Tensor, &Tensor, &Tensor),
    levels: &[Level],
    nms: Option<(&Suppress, usize)>,
) -> Tensor {
    match nms {
        None => rows_with(inputs, levels),
        Some(recipe) => rows_nms(inputs, levels, recipe),
    }
}

/// The detection head's rows `[n, k, 6]`: the one-to-one selection (YOLO26), or with `nms` (the recipe and the
/// network input's side) YOLO11's one-to-many head with the export's NMS.
pub(super) fn detect(
    (dist, probs): (&Tensor, &Tensor),
    levels: &[Level],
    nms: Option<(&Suppress, usize)>,
) -> Tensor {
    match nms {
        None => super::decode::postprocess(dist, probs, levels),
        Some(recipe) => {
            let none = Tensor::new(vec![probs.shape[0], 0, probs.shape[2]], Vec::new());
            rows_nms((dist, probs, &none), levels, recipe)
        }
    }
}

/// The segmentation head over the levels' maps: `(rows [n, k, 6 + nm], coefficients [n, nm, anchors],
/// prototypes [n, nm, 2h, 2w])`.
pub(super) fn segment(
    w: &Weights,
    (name, prefix): (&str, &str),
    levels: &[&Tensor],
    (boxes, probs, geometry): (&Tensor, &Tensor, &[Level]),
    (proto26, nms): (bool, Option<(&Suppress, usize)>),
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
    (dims, form, nms): (usize, KeypointForm, Option<(&Suppress, usize)>),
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
