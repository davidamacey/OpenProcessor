// SPDX-License-Identifier: AGPL-3.0-or-later
//! The keypoint decode of the pose heads (card P4.1, K11), Ultralytics 8.4.220 `nn/modules/head.py`
//! `Pose.kpts_decode` and `Pose26.kpts_decode` (the export branch):
//!
//! - YOLO11 `Pose` ([`FORM_SCALED`]): `x = (raw * 2 + (anchor_x - 0.5)) * stride`, the same for `y`;
//! - YOLO26 `Pose26` ([`FORM_PLAIN`]): `x = (raw + anchor_x) * stride`;
//! - a third value per keypoint (visibility) goes through a sigmoid.
//!
//! The anchor is the cell centre `(x + 0.5, y + 0.5)` of the anchor's level. The raw values are
//! `[image][anchor][nk]` keypoint-major (`x, y[, v]` per keypoint), levels one after another in
//! `y * width + x` order, as `Pose.forward_head`'s `view` and `cat` lay them out.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::cell;

/// `(raw * 2 + (anchor - 0.5)) * stride`.
pub const FORM_SCALED: u32 = 0;
/// `(raw + anchor) * stride`.
pub const FORM_PLAIN: u32 = 1;

/// One thread per `(image, anchor, value)`; `raw` and `out` are `[image][anchor][nk]`, `dims` the values
/// per keypoint (2 or 3).
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_kpts_f32(
    raw: &[f32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    nk: u32,
    dims: u32,
    form: u32,
    width0: u32,
    width1: u32,
    width2: u32,
    offset1: u32,
    offset2: u32,
    stride0: f32,
    stride1: f32,
    stride2: f32,
) {
    let i = thread::index_1d().get();
    let (anchors, nk, dims) = (anchors as usize, nk as usize, dims as usize);
    if i >= batch as usize * anchors * nk {
        return;
    }
    let (j, rest) = (i % nk, i / nk);
    let a = rest % anchors;
    let widths = [width0 as usize, width1 as usize, width2 as usize];
    let offsets = [0, offset1 as usize, offset2 as usize];
    let (stride, x, y) = cell(a, widths, offsets, [stride0, stride1, stride2]);
    let v = raw[i];
    let value = if j % dims == 2 {
        1.0 / (1.0 + (-v).exp())
    } else {
        let anchor = if j % dims == 0 {
            x as f32 + 0.5
        } else {
            y as f32 + 0.5
        };
        if form == FORM_PLAIN {
            (v + anchor) * stride
        } else {
            (v * 2.0 + (anchor - 0.5)) * stride
        }
    };
    // SAFETY: `i` is below the `batch * anchors * nk` outputs the launcher sized `out` for; this thread
    // owns element `i`.
    unsafe { *out.as_mut_ptr().add(i) = value };
}
