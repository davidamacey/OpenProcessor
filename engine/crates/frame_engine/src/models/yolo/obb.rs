//! The answer of an oriented-box model: its rows of seven values, and what of a call's ask applies
//! to them.
//!
//! The rows hold the head's own values. A box and its half turn are one box, and a prediction is
//! not put into the long-edge form of the labels (`w >= h`, angle in `[-pi/4, 3pi/4)`): `w` may be
//! the shorter side, and the angle is what the head made (Ultralytics, "Oriented Bounding Boxes
//! Object Detection", <https://docs.ultralytics.com/tasks/obb/>). No letterbox is undone either.

use gpu_frame::CallSuppression;
use gpu_runtime::Fault;
use yolors::{Answer, OrientedDetection};

use super::OUTPUT_ROWS;

/// Values in one row of an oriented answer: `cx, cy, w, h, score, class, angle`.
pub(super) const ROW_VALUES: usize = 7;

/// The rows of an oriented-box model's `answers` as the server's `output0`: per box
/// `[cx, cy, w, h, score, class, angle]`, the centre and sides in input pixels and the angle in
/// radians, best first, then zeros up to [`OUTPUT_ROWS`] per image. A caller names a class from
/// this model's own `class_names`; the class number means nothing for another model.
///
/// # Errors
///
/// [`Fault::Failed`] for an answer that is not an oriented-box model's, or that has more rows than
/// the output holds.
pub(super) fn pack_oriented(answers: &[Answer]) -> Result<Vec<f32>, Fault> {
    let mut out = vec![0.0; answers.len() * OUTPUT_ROWS * ROW_VALUES];
    for (answer, image) in answers.iter().zip(out.chunks_mut(OUTPUT_ROWS * ROW_VALUES)) {
        let found = answer.oriented().ok_or_else(|| {
            Fault::Failed("an oriented-box model gave another task's answer".into())
        })?;
        if found.rows.len() > OUTPUT_ROWS {
            return Err(Fault::Failed(format!(
                "{} detections for an output of {OUTPUT_ROWS} rows",
                found.rows.len()
            )));
        }
        for (row, d) in image
            .as_chunks_mut::<ROW_VALUES>()
            .0
            .iter_mut()
            .zip(&found.rows)
        {
            let [cx, cy, w, h] = d.rbox;
            *row = [cx, cy, w, h, d.score, d.class as f32, d.angle];
        }
    }
    Ok(out)
}

/// A call's floor and row limit applied to oriented `rows` (best first): the rows at or below
/// `conf` are dropped, then at most `max_det` are kept. The repeat pass of the box detectors is not
/// run: it measures the overlap of upright `x1, y1, x2, y2` boxes, which these rows are not. A head
/// with a suppression of its own (YOLO11) has already dropped what is at or below its recipe's
/// floor, so a lower `conf` adds no row.
pub(super) fn keep_asked_oriented(rows: &mut Vec<OrientedDetection>, ask: &CallSuppression) {
    if let Some(conf) = ask.conf {
        rows.retain(|r| r.score > conf);
    }
    if let Some(max) = ask.max_det {
        rows.truncate(max as usize);
    }
}
