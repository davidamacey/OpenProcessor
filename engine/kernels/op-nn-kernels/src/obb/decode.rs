// SPDX-License-Identifier: AGPL-3.0-or-later
//! The oriented-box decode (K14): `dist2rbox` of `utils/tal.py`, then the stride.
//!
//! Per anchor, the four side distances `(left, top, right, bottom)` are rotated by the angle into a
//! centre offset, added to the anchor point at the cell centre, and the sides give the width and
//! height; all four are scaled by the level's stride, the angle is not. The angle is
//! `(sigmoid(a) - 0.25) * pi` for YOLO11's `OBB` head ([`FORM_SIGMOID_SHIFTED`]) and the raw `a` for
//! YOLO26's `OBB26` head ([`FORM_RAW`]).

use cuda_device::{DisjointSlice, kernel, thread};

use super::{cos, sin};
use crate::common::cell;

/// `(sigmoid(a) - 0.25) * pi`.
pub const FORM_SIGMOID_SHIFTED: u32 = 0;
/// The raw value.
pub const FORM_RAW: u32 = 1;

/// One thread per `(image, anchor)`; `dist` is `[image][anchor][4]`, `angle` `[image][anchor]`,
/// `out` `[image][anchor][5]`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn obb_decode_f32(
    dist: &[f32],
    angle: &[f32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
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
    let anchors = anchors as usize;
    if i >= batch as usize * anchors {
        return;
    }
    let a = i % anchors;
    let widths = [width0 as usize, width1 as usize, width2 as usize];
    let offsets = [0, offset1 as usize, offset2 as usize];
    let (stride, x, y) = cell(a, widths, offsets, [stride0, stride1, stride2]);
    let raw = angle[i];
    let theta = if form == FORM_RAW {
        raw
    } else {
        (1.0 / (1.0 + (-raw).exp()) - 0.25) * core::f32::consts::PI
    };
    let (c, s) = (cos(theta), sin(theta));
    let d = [
        dist[i * 4],
        dist[i * 4 + 1],
        dist[i * 4 + 2],
        dist[i * 4 + 3],
    ];
    let (xf, yf) = ((d[2] - d[0]) / 2.0, (d[3] - d[1]) / 2.0);
    let (rx, ry) = (xf * c - yf * s, xf * s + yf * c);
    let row = [
        (rx + (x as f32 + 0.5)) * stride,
        (ry + (y as f32 + 0.5)) * stride,
        (d[0] + d[2]) * stride,
        (d[1] + d[3]) * stride,
        theta,
    ];
    let mut e = 0;
    while e < 5 {
        // SAFETY: `i` is below the `batch * anchors` rows the launcher sized `out` for; this thread
        // owns its five elements.
        unsafe { *out.as_mut_ptr().add(i * 5 + e) = row[e] };
        e += 1;
    }
}
