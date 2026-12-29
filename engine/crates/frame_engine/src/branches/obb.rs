//! `obb`: an oriented-box model run on the whole photo (plan 34, card J7): its own letterbox
//! (round 1, like `detect`), its rows (settle) put into one canonical form, and the answer's four
//! tensors.
//!
//! The model's `output0` is `[batch, rows, 7]`, `cx, cy, w, h, score, class, angle`, best first and
//! zero-padded past the last, the centre and sides in letterboxed input pixels and the angle in
//! radians (`models/yolo/obb.rs`). The head's `w` may be the shorter side and its angle is what the
//! head made: the canonical form is applied here, once (`canonical`).
//!
//! A row counts when its score is above 0, as a detector's does, every value of it is finite, both
//! sides are above 0 and neither clamped side of its upright bounds is under 2e-6 of the displayed
//! photo's (`SMALLEST_SIDE`): such a box has no area, or would have none once the API rounds it to
//! six decimals, and is in none of the four outputs. The four outputs' rows are aligned and come
//! best score first, at most the plan's `max_det` of them, 300 (the model's rows) when it gives
//! none. No row is merged with another, so two rows can hold one box (one object scored as two
//! classes).
//! For each row it holds the box's four corners, normalised to the oriented photo and **not**
//! clamped (a box across the edge keeps corners outside 0 to 1), and its upright bounds, clamped,
//! as a detector's box is. The rectangles of the bounds join the crop list after the pose model's
//! (`photo/cut.rs`), so an oriented box has a crop, a crop vector and a class of its own.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use gpu_frame::OutputTensor;

use super::detect::{self, Canvas, Detections, OUTPUT, unit};
use super::fp32_output;
use crate::geometry::{GeometryError, Letterbox, undo_letterbox};
use crate::pipeline::Tensor;

/// Values of one row of the model's answer: `cx, cy, w, h, score, class, angle`.
const ROW_VALUES: usize = 7;
/// A box with a clamped side under this share of the displayed photo's is in none of the four
/// outputs: it has no area, or would have none once the API rounds it to six decimals.
const SMALLEST_SIDE: f32 = 2e-6;

/// The oriented-box model's input for a frame of `w x h`: its own letterbox, as the detector's.
///
/// # Errors
///
/// The frame has a degenerate size or the letterbox window is empty.
pub fn canvas(
    input_size: u32,
    letterbox_fill: u32,
    w: u32,
    h: u32,
) -> Result<Canvas, GeometryError> {
    detect::canvas(input_size, letterbox_fill, w, h)
}

/// A rotated box in the pixels of one image: its centre, the side `w` along `angle` (radians), the
/// side `h` across it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Rotated {
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    angle: f64,
}

/// The one canonical form of a rotated box: `w` the longer side and the angle in `[-pi/4, 3pi/4)`,
/// a square's in `[-pi/4, pi/4)` (Ultralytics' label form,
/// <https://docs.ultralytics.com/tasks/obb/>). The box itself, its four corner points, is unchanged.
///
/// The arithmetic is `f64`. A box with `w < h` swaps its sides and turns a quarter. The angle is
/// then brought into an interval of one period that starts at `-pi/4` (`pi`, or `pi/2` for a
/// square) by `rem_euclid`. The upper end belongs to the lower one: `rem_euclid` may return the
/// period itself by rounding, so a result at or above the period is the lower end. Within a
/// rounding of `-pi/4`, a box and its half turn can land at opposite ends of the interval: the same
/// four corners, starting two apart. A NaN or infinite angle comes out NaN; `counted` drops such a
/// row before it gets here.
fn canonical(b: Rotated) -> Rotated {
    let Rotated {
        cx,
        cy,
        mut w,
        mut h,
        mut angle,
    } = b;
    if w < h {
        std::mem::swap(&mut w, &mut h);
        angle += FRAC_PI_2;
    }
    let period = if w > h { PI } else { FRAC_PI_2 };
    let mut turned = (angle + FRAC_PI_4).rem_euclid(period);
    if turned >= period {
        turned = 0.0;
    }
    Rotated {
        cx,
        cy,
        w,
        h,
        angle: turned - FRAC_PI_4,
    }
}

/// The four corners `x, y` of a box, in the order of Ultralytics' `xywhr2xyxyxyxy`
/// (`ultralytics/utils/ops.py`, 8.4.220): with `u` half of `w` along the angle and `v` half of `h`
/// across it, `c+u+v, c+u-v, c-u-v, c-u+v`. At angle 0: bottom right, top right, top left, bottom
/// left.
fn corners(b: &Rotated) -> [[f64; 2]; 4] {
    let (sin, cos) = b.angle.sin_cos();
    let (ux, uy) = (b.w / 2.0 * cos, b.w / 2.0 * sin);
    let (vx, vy) = (-b.h / 2.0 * sin, b.h / 2.0 * cos);
    [
        [b.cx + ux + vx, b.cy + uy + vy],
        [b.cx + ux - vx, b.cy + uy - vy],
        [b.cx - ux - vx, b.cy - uy - vy],
        [b.cx - ux + vx, b.cy - uy + vy],
    ]
}

/// The upright box `x1, y1, x2, y2` around four corners.
fn upright(points: &[[f64; 2]; 4]) -> [f64; 4] {
    points.iter().fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |[x1, y1, x2, y2], &[x, y]| [x1.min(x), y1.min(y), x2.max(x), y2.max(y)],
    )
}

/// The box in the frame's pixels: the centre moved back through the letterbox, both sides divided
/// by its scale, the angle unchanged, nothing clamped.
fn in_frame(b: Rotated, lb: &Letterbox) -> Rotated {
    let [cx, cy, _, _] = undo_letterbox([b.cx, b.cy, 0.0, 0.0], lb.scale, (lb.pad_w, lb.pad_h));
    let [w, h, _, _] = undo_letterbox([b.w, b.h, 0.0, 0.0], lb.scale, (0.0, 0.0));
    Rotated {
        cx,
        cy,
        w,
        h,
        angle: b.angle,
    }
}

/// One row that counts.
struct Row {
    /// Its upright bounds in letterboxed input pixels, not clamped.
    bounds: [f32; 4],
    score: f32,
    class: i32,
    /// Its corners `x, y` normalised to the frame, not clamped.
    corners: [[f32; 2]; 4],
}

/// The row as the photo keeps it, or `None` when it does not count (the module's rule).
fn counted(row: &[f32; ROW_VALUES], lb: &Letterbox, w: u32, h: u32) -> Option<Row> {
    let &[cx, cy, bw, bh, score, class, angle] = row;
    if !(row.iter().all(|v| v.is_finite()) && score > 0.0 && bw > 0.0 && bh > 0.0) {
        return None;
    }
    let seen = Rotated {
        cx: f64::from(cx),
        cy: f64::from(cy),
        w: f64::from(bw),
        h: f64::from(bh),
        angle: f64::from(angle),
    };
    let bounds = upright(&corners(&seen)).map(|v| v as f32);
    // The arithmetic of `Detections::frame_boxes` and of `outputs`, so a kept box has an area in
    // `obb_boxes`.
    let [x1, y1, x2, y2] = undo_letterbox(bounds.map(f64::from), lb.scale, (lb.pad_w, lb.pad_h));
    let sides = [unit(x2, w) - unit(x1, w), unit(y2, h) - unit(y1, h)];
    if sides.iter().any(|side| *side < SMALLEST_SIDE) {
        return None;
    }
    let (fw, fh) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let corners =
        corners(&canonical(in_frame(seen, lb))).map(|[x, y]| [(x / fw) as f32, (y / fh) as f32]);
    Some(Row {
        bounds,
        score,
        // numpy's astype(np.int32) truncates toward zero
        class: class as i32,
        corners,
    })
}

/// The model's answer as the photo keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct Oriented {
    /// The upright bounds, scores, classes and frame rectangles, as a detector's detections are.
    pub detections: Detections,
    /// For each detection, its four corners `x, y` normalised to the frame, not clamped.
    pub corners: Vec<[[f32; 2]; 4]>,
}

/// The rows of the first batch of the answer that count: at most the answer's own row count.
///
/// # Errors
///
/// The output tensor is missing, is not FP32, is not `[batch, rows, 7]` (a detector's or a pose
/// model's answer has another width) or its bytes do not fill its shape.
pub fn settle(
    outputs: &[OutputTensor],
    lb: &Letterbox,
    w: u32,
    h: u32,
) -> Result<Oriented, String> {
    let (shape, values) = fp32_output(outputs, OUTPUT)?;
    let (Some(&cols), true) = (shape.last(), shape.len() == 3) else {
        return Err(format!(
            "{OUTPUT} has shape {shape:?}, not [batch, rows, {ROW_VALUES}]"
        ));
    };
    if usize::try_from(cols) != Ok(ROW_VALUES) {
        return Err(format!(
            "{OUTPUT} rows have {cols} values, not {ROW_VALUES}: not an oriented-box model's answer"
        ));
    }
    let per_batch = usize::try_from(shape[1]).unwrap_or(0) * ROW_VALUES;
    let (rows, _) = values[..per_batch.min(values.len())].as_chunks::<ROW_VALUES>();
    let kept: Vec<Row> = rows.iter().filter_map(|r| counted(r, lb, w, h)).collect();
    let detections =
        detect::detections_of(lb, w, h, kept.iter().map(|r| (r.bounds, r.score, r.class)));
    Ok(Oriented {
        detections,
        corners: kept.iter().map(|r| r.corners).collect(),
    })
}

/// The tensors of the settle for a frame of `w x h`: `obb_corners` `[n, 8]`, `obb_boxes` `[n, 4]`,
/// `obb_scores` `[n]` and `obb_classes` `[n]`.
pub fn outputs(o: &Oriented, w: u32, h: u32) -> Vec<(&'static str, Tensor)> {
    let d = &o.detections;
    let n = d.boxes.len() as i64;
    let mut boxes = Vec::with_capacity(d.boxes.len() * 4);
    for [x1, y1, x2, y2] in d.frame_boxes() {
        boxes.extend([unit(x1, w), unit(y1, h), unit(x2, w), unit(y2, h)]);
    }
    vec![
        (
            "obb_corners",
            Tensor::Fp32 {
                shape: vec![n, 8],
                data: o.corners.as_flattened().as_flattened().to_vec(),
            },
        ),
        (
            "obb_boxes",
            Tensor::Fp32 {
                shape: vec![n, 4],
                data: boxes,
            },
        ),
        (
            "obb_scores",
            Tensor::Fp32 {
                shape: vec![n],
                data: d.scores.clone(),
            },
        ),
        (
            "obb_classes",
            Tensor::Int32 {
                shape: vec![n],
                data: d.classes.clone(),
            },
        ),
    ]
}

#[cfg(test)]
#[path = "obb_tests.rs"]
mod tests;
