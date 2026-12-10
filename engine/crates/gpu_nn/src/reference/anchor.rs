//! The anchor decode of the original `YOLOv5` head: the f64 oracle and the emulation of `anchor_decode_f32`
//! (yolov5 v7.0 `models/yolo.py` `Detect.forward` in inference mode).
//!
//! `raw` is `[batch][pixels][na * (5 + nc)]`, the sigmoid of the convolution, anchor-major inside a pixel;
//! `anchors` is `[levels][na][2]` in input pixels. The boxes are `[batch][pixels * na][4]` (`xywh2xyxy` of
//! `xy = (2 s + cell - 0.5) * stride`, `wh = (2 s)^2 * anchor`) and the scores
//! `[batch][pixels * na][nc]`, objectness times class probability.

use super::real::Real;
use crate::shape::AnchorLevels;

/// The boxes and the scores of every anchor.
#[must_use]
pub fn decode<R: Real>(
    raw: &[R],
    anchors: &[R],
    (batch, pixels, na, nc): (usize, usize, usize, usize),
    levels: &AnchorLevels,
) -> (Vec<R>, Vec<R>) {
    let no = nc + 5;
    let (two, half) = (R::from_f32(2.0), R::from_f32(0.5));
    let mut boxes = Vec::with_capacity(batch * pixels * na * 4);
    let mut scores = Vec::with_capacity(batch * pixels * na * nc);
    for row in 0..batch * pixels {
        let p = row % pixels;
        let level = (0..levels.count)
            .rev()
            .find(|l| p >= levels.offsets[*l])
            .unwrap_or(0);
        let local = p - levels.offsets[level];
        let (cx, cy) = (local % levels.widths[level], local / levels.widths[level]);
        let stride = R::from_f32(levels.strides[level]);
        let (gx, gy) = (R::from_f32(cx as f32) - half, R::from_f32(cy as f32) - half);
        for a in 0..na {
            let base = (row * na + a) * no;
            let x = (raw[base] * two + gx) * stride;
            let y = (raw[base + 1] * two + gy) * stride;
            let (tw, th) = (raw[base + 2] * two, raw[base + 3] * two);
            let at = (level * na + a) * 2;
            let (w, h) = (tw * tw * anchors[at], th * th * anchors[at + 1]);
            boxes.extend([x - w / two, y - h / two, x + w / two, y + h / two]);
            scores.extend((0..nc).map(|k| raw[base + 4] * raw[base + 5 + k]));
        }
    }
    (boxes, scores)
}
