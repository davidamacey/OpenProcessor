//! The pure box helpers of the analyser's track side: a detector box as a tracker detection, a
//! tracker box cut to the frame, and a reported object.

use gpu_track::BBox;
use gpu_track::sort::Detection;

use crate::video::sampling::{FrameSize, ObjectObs, Source};

/// A reported object of the frame.
pub(super) fn obs(
    target_id: Option<u64>,
    class_id: i32,
    b: BBox,
    confidence: f32,
    source: Source,
) -> ObjectObs {
    ObjectObs {
        target_id,
        parent_target_id: None,
        source,
        class_id,
        left: b.left,
        top: b.top,
        width: b.width,
        height: b.height,
        confidence,
    }
}

/// A detector box (`x1, y1, x2, y2`, frame pixels) as a tracker detection clamped to the frame;
/// `None` when nothing of it is inside.
pub(super) fn detection(
    b: [f64; 4],
    class_id: i32,
    confidence: f32,
    shown: FrameSize,
) -> Option<Detection> {
    let (w, h) = (f64::from(shown.width), f64::from(shown.height));
    let (x1, y1) = (b[0].clamp(0.0, w), b[1].clamp(0.0, h));
    let (x2, y2) = (b[2].clamp(0.0, w), b[3].clamp(0.0, h));
    (x2 > x1 && y2 > y1).then(|| Detection {
        bbox: BBox::new(x1 as f32, y1 as f32, (x2 - x1) as f32, (y2 - y1) as f32),
        class_id,
        confidence,
    })
}

/// A tracker box cut to the frame: a target near an edge keeps predicting past it.
pub(super) fn clamp_box(b: BBox, shown: FrameSize) -> BBox {
    let (w, h) = (shown.width as f32, shown.height as f32);
    let left = b.left.clamp(0.0, w);
    let top = b.top.clamp(0.0, h);
    let right = (b.left + b.width).clamp(0.0, w);
    let bottom = (b.top + b.height).clamp(0.0, h);
    BBox::new(left, top, right - left, bottom - top)
}

/// A face box (`x1, y1, x2, y2`, frame pixels) as the rectangle of whole pixels that holds it,
/// cut to the frame and at least one pixel on a side.
pub(super) fn face_rect(b: &[f32; 4], shown: FrameSize) -> [i64; 4] {
    let (w, h) = (i64::from(shown.width), i64::from(shown.height));
    let x1 = (b[0].floor() as i64).clamp(0, (w - 1).max(0));
    let y1 = (b[1].floor() as i64).clamp(0, (h - 1).max(0));
    let x2 = (b[2].ceil() as i64).clamp(x1 + 1, w.max(x1 + 1));
    let y2 = (b[3].ceil() as i64).clamp(y1 + 1, h.max(y1 + 1));
    [x1, y1, x2, y2]
}
