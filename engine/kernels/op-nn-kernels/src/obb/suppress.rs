// SPDX-License-Identifier: AGPL-3.0-or-later
//! Rotated Fast-NMS (K15), `non_max_suppression(rotated=True)` of Ultralytics 8.4.220 `utils/nms.py`.
//!
//! Every anchor whose best class score is above `conf` is a candidate. A candidate survives unless some
//! other candidate ranked before it has a probabilistic IoU (`batch_probiou`, `utils/metrics.py`)
//! with it above `iou`; the earlier box counts whether or not it survives itself (`TorchNMS.fast_nms`
//! keeps the columns of the upper-triangular IoU matrix with no entry above the threshold). A box ranks
//! before another when its score is higher, equal scores going to the lower anchor. Class-aware NMS
//! adds `class * offset` to the centre of both boxes first (`offset` is `max_wh`, 7680; 0 when
//! agnostic).
//!
//! The output is each anchor's best score when it survives and `0.0` otherwise, so the `norm` area's
//! top-k over it ranks the survivors and the rows kernel reads them. One thread per anchor scans the
//! others: no sort and no candidate cap, `anchors * anchors` comparisons at worst.

use cuda_device::{DisjointSlice, kernel, thread};

use super::{cos, ln, sin};

/// The PyTorch eps of `batch_probiou`.
const EPS: f32 = 1e-7;

/// `(a, b, c)` of the covariance `[[a, c], [c, b]]` of a box (`_get_covariance_matrix`).
#[inline(always)]
fn covariance(b: &[f32; 5]) -> (f32, f32, f32) {
    let (a, bb) = (b[2] * b[2] / 12.0, b[3] * b[3] / 12.0);
    let (c, s) = (cos(b[4]), sin(b[4]));
    let (c2, s2) = (c * c, s * s);
    (a * c2 + bb * s2, a * s2 + bb * c2, (a - bb) * c * s)
}

/// `batch_probiou` of one pair, `o1` the earlier box; the operations are those of the reference
/// `gpu_nn::reference::obb::probiou` in the same order.
#[inline(always)]
fn probiou(o1: &[f32; 5], o2: &[f32; 5]) -> f32 {
    let (a1, b1, c1) = covariance(o1);
    let (a2, b2, c2) = covariance(o2);
    let (dx, dy) = (o1[0] - o2[0], o1[1] - o2[1]);
    let det = (a1 + a2) * (b1 + b2) - (c1 + c2) * (c1 + c2);
    let t1 = (((a1 + a2) * (dy * dy) + (b1 + b2) * (dx * dx)) / (det + EPS)) * 0.25;
    let t2 = (((c1 + c2) * (o2[0] - o1[0]) * dy) / (det + EPS)) * 0.5;
    let own = (a1 * b1 - c1 * c1).max(0.0) * (a2 * b2 - c2 * c2).max(0.0);
    let t3 = ln(det / (4.0 * own.sqrt() + EPS) + EPS) * 0.5;
    let bd = (t1 + t2 + t3).max(EPS).min(100.0);
    1.0 - (1.0 - (-bd).exp() + EPS).sqrt()
}

/// The box of anchor `i` of image `n`, its centre shifted by the class offset.
#[inline(always)]
fn shifted(boxes: &[f32], class: &[u32], at: usize, offset: f32) -> [f32; 5] {
    let c = class[at] as f32 * offset;
    [
        boxes[at * 5] + c,
        boxes[at * 5 + 1] + c,
        boxes[at * 5 + 2],
        boxes[at * 5 + 3],
        boxes[at * 5 + 4],
    ]
}

/// One thread per `(image, anchor)`; `boxes` is `[image][anchor][5]`, `best` and `class` are
/// `[image][anchor]` (the `norm_argmax_f32` outputs), `out` `[image][anchor]`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn obb_suppress_f32(
    boxes: &[f32],
    best: &[f32],
    class: &[u32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    conf: f32,
    iou: f32,
    offset: f32,
) {
    let t = thread::index_1d().get();
    let anchors = anchors as usize;
    if t >= batch as usize * anchors {
        return;
    }
    let (image, j) = (t / anchors, t % anchors);
    let base = image * anchors;
    let s_j = best[t];
    let mut kept = s_j > conf;
    if kept {
        let later = shifted(boxes, class, t, offset);
        let mut i = 0;
        while i < anchors {
            let s_i = best[base + i];
            if s_i > conf && (s_i > s_j || (s_i == s_j && i < j)) {
                let earlier = shifted(boxes, class, base + i, offset);
                if probiou(&earlier, &later) > iou {
                    kept = false;
                    break;
                }
            }
            i += 1;
        }
    }
    // SAFETY: `t` is below the `batch * anchors` outputs the launcher sized `out` for; this thread
    // owns element `t`.
    unsafe { *out.as_mut_ptr().add(t) = if kept { s_j } else { 0.0 } };
}
