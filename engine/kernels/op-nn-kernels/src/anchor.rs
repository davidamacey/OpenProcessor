// SPDX-License-Identifier: AGPL-3.0-or-later
//! The anchor-based head of the original YOLOv5 (`Detect.forward` in inference mode, yolov5 v7.0
//! `models/yolo.py`, and `non_max_suppression` of `utils/general.py` for the scores):
//!
//! - [`anchor_decode_f32`]: for every (pixel, anchor) of every level, `raw` holds the sigmoid of the head's
//!   1x1 convolution (`na * (5 + nc)` channels per pixel, anchor-major: `x, y, w, h, objectness, classes`),
//!   the box is `xy = (2 s + (cell - 0.5)) * stride` and `wh = (2 s)^2 * anchor`, written as
//!   `[x1, y1, x2, y2]` (`xywh2xyxy`: centre minus and plus half the size), and the class scores are the
//!   objectness times each class probability.
//!
//! One thread per output anchor, anchors ordered pixel by pixel (level after level, row by row) and, within
//! a pixel, anchor by anchor. The conv epilogue already applied the sigmoid to all `5 + nc` channels, as the
//! repository does.

use cuda_device::{DisjointSlice, kernel, thread};

/// The most levels one launch reads (P3 to P6).
pub const MAX_LEVELS: usize = 4;

/// One thread per anchor: its box and its class scores. `anchors` is `[levels][na][2]` in input pixels
/// (`anchors * stride` of the repository's buffer); `widths`, `offsets` (the first pixel of each level; level
/// 0 starts at 0) and `strides` describe the levels, `levels` is how many of them are live.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn anchor_decode_f32(
    raw: &[f32],
    anchors: &[f32],
    mut boxes: DisjointSlice<f32>,
    mut scores: DisjointSlice<f32>,
    batch: u32,
    pixels: u32,
    na: u32,
    nc: u32,
    levels: u32,
    width0: u32,
    width1: u32,
    width2: u32,
    width3: u32,
    offset1: u32,
    offset2: u32,
    offset3: u32,
    stride0: f32,
    stride1: f32,
    stride2: f32,
    stride3: f32,
) {
    let t = thread::index_1d().get();
    let (pixels, na, nc) = (pixels as usize, na as usize, nc as usize);
    if t >= batch as usize * pixels * na {
        return;
    }
    let a = t % na;
    let row = t / na; // image * pixels + pixel
    let p = row % pixels;
    let widths = [width0 as usize, width1 as usize, width2 as usize, width3 as usize];
    let offsets = [0, offset1 as usize, offset2 as usize, offset3 as usize];
    let strides = [stride0, stride1, stride2, stride3];
    let mut level = 0;
    let mut l = 1;
    while l < levels as usize && l < MAX_LEVELS {
        if p >= offsets[l] {
            level = l;
        }
        l += 1;
    }
    let local = p - offsets[level];
    let (cx, cy) = (local % widths[level], local / widths[level]);
    let stride = strides[level];
    let no = nc + 5;
    let base = row * na * no + a * no;
    let (gx, gy) = (cx as f32 - 0.5, cy as f32 - 0.5);
    let x = (raw[base] * 2.0 + gx) * stride;
    let y = (raw[base + 1] * 2.0 + gy) * stride;
    let tw = raw[base + 2] * 2.0;
    let th = raw[base + 3] * 2.0;
    let at = (level * na + a) * 2;
    let w = tw * tw * anchors[at];
    let h = th * th * anchors[at + 1];
    let b = [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0];
    let mut e = 0;
    while e < 4 {
        // SAFETY: `t` is below the `batch * pixels * na` anchors the launcher sized `boxes` for; this
        // thread owns its four elements.
        unsafe { *boxes.as_mut_ptr().add(t * 4 + e) = b[e] };
        e += 1;
    }
    let obj = raw[base + 4];
    let mut k = 0;
    while k < nc {
        // SAFETY: as above for the `nc` elements of this anchor's row of `scores`.
        unsafe { *scores.as_mut_ptr().add(t * nc + k) = obj * raw[base + 5 + k] };
        k += 1;
    }
}
