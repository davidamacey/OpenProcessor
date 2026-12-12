//! `pose`: a key-point model run on the whole photo (plan 13 section 4.6): its own letterbox (round
//! 1, like `detect`), its rows (settle), and the answer's four tensors.
//!
//! The model is a pose network of the YOLO family. Its `output0` is `[batch, rows, 6 + 3 * K]`, one
//! row per person, zero-padded past the last, `x1, y1, x2, y2, score, class` and then `x, y,
//! visibility` of each of the `K` key points, in letterboxed input pixels; a row counts when its
//! score is above 0. `K` is read from the width of the rows (the model's `kpt_shape[0]`).
//!
//! The answer is normalised to the oriented photo: each box and key point goes back through the
//! letterbox to the frame's pixels, is divided by the frame's width or height and is clamped to 0
//! to 1 (the stored box's range; a key point the model places outside the frame is on its edge).
//! Visibility is the model's own, 0 to 1. The boxes' rectangles in the frame join the crop list
//! after the detector's (`photo/cut.rs`), so a pose item has a crop and a crop vector of its own.

use gpu_frame::OutputTensor;

pub use super::detect::OUTPUT;
use super::detect::{self, Canvas, Detections};
use super::fp32_output;
use crate::geometry::{GeometryError, Letterbox, undo_letterbox};
use crate::pipeline::Tensor;

/// Values of one key point in the model's rows: `x, y, visibility`.
const KEYPOINT_VALUES: usize = 3;
/// Values of a box in the model's rows: `x1, y1, x2, y2, score, class`.
const BOX_VALUES: usize = 6;

/// The pose model's input for a frame of `w x h`: its own letterbox, as the detector's.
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

/// The model's answer as the photo keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct Posed {
    /// The boxes, scores, classes and frame rectangles, as a detector's detections are.
    pub detections: Detections,
    /// For each detection, its key points `[x, y, visibility]` in letterboxed input pixels.
    pub keypoints: Vec<Vec<[f32; KEYPOINT_VALUES]>>,
    /// Key points per detection, the model's `kpt_shape[0]`.
    pub per_box: usize,
}

/// The rows of the first batch of the answer whose score is above 0.
///
/// # Errors
///
/// The output tensor is missing, is not FP32, is not `[batch, rows, 6 + 3 * K]` with `K` at least
/// one (a detector's answer, 6 wide, is refused), or its rows are cut short.
pub fn settle(outputs: &[OutputTensor], lb: &Letterbox, w: u32, h: u32) -> Result<Posed, String> {
    let (shape, values) = fp32_output(outputs, OUTPUT)?;
    let (Some(&cols), true) = (shape.last(), shape.len() == 3) else {
        return Err(format!(
            "{OUTPUT} has shape {shape:?}, not [batch, rows, 6 + 3 * keypoints]"
        ));
    };
    let width = usize::try_from(cols).unwrap_or(0);
    if width == BOX_VALUES {
        return Err(format!(
            "{OUTPUT} rows have {BOX_VALUES} values: a detector's answer, not a pose model's"
        ));
    }
    let extra = width.saturating_sub(BOX_VALUES);
    if extra == 0 || !extra.is_multiple_of(KEYPOINT_VALUES) {
        return Err(format!(
            "{OUTPUT} rows have {width} values, not 6 plus three per key point"
        ));
    }
    let per_box = extra / KEYPOINT_VALUES;
    let per_batch = usize::try_from(shape[1]).unwrap_or(0) * width;
    let rows: Vec<&[f32]> = values[..per_batch.min(values.len())]
        .chunks_exact(width)
        .filter(|r| r[4] > 0.0)
        .collect();
    let detections = detect::detections_of(
        lb,
        w,
        h,
        rows.iter()
            // numpy's astype(np.int32) truncates toward zero
            .map(|r| ([r[0], r[1], r[2], r[3]], r[4], r[5] as i32)),
    );
    let keypoints = rows
        .iter()
        .map(|r| r[BOX_VALUES..].as_chunks::<KEYPOINT_VALUES>().0.to_vec())
        .collect();
    Ok(Posed {
        detections,
        keypoints,
        per_box,
    })
}

/// `v` over `size`, clamped to 0 to 1.
fn unit(v: f64, size: u32) -> f32 {
    (v / f64::from(size.max(1))).clamp(0.0, 1.0) as f32
}

/// The tensors of the settle for a frame of `w x h`: `pose_boxes` `[n, 4]`, `pose_keypoints`
/// `[n, K * 3]`, `pose_scores` `[n]` and `pose_classes` `[n]`.
pub fn outputs(p: &Posed, w: u32, h: u32) -> Vec<(&'static str, Tensor)> {
    let d = &p.detections;
    let lb = &d.letterbox;
    let n = d.boxes.len() as i64;
    let mut boxes = Vec::with_capacity(d.boxes.len() * 4);
    for [x1, y1, x2, y2] in d.frame_boxes() {
        boxes.extend([unit(x1, w), unit(y1, h), unit(x2, w), unit(y2, h)]);
    }
    let mut points = Vec::with_capacity(p.keypoints.len() * p.per_box * KEYPOINT_VALUES);
    for person in &p.keypoints {
        for &[x, y, visible] in person {
            let [fx, fy, _, _] = undo_letterbox(
                [f64::from(x), f64::from(y), 0.0, 0.0],
                lb.scale,
                (lb.pad_w, lb.pad_h),
            );
            points.extend([unit(fx, w), unit(fy, h), visible]);
        }
    }
    vec![
        (
            "pose_boxes",
            Tensor::Fp32 {
                shape: vec![n, 4],
                data: boxes,
            },
        ),
        (
            "pose_keypoints",
            Tensor::Fp32 {
                shape: vec![n, (p.per_box * KEYPOINT_VALUES) as i64],
                data: points,
            },
        ),
        (
            "pose_scores",
            Tensor::Fp32 {
                shape: vec![n],
                data: d.scores.clone(),
            },
        ),
        (
            "pose_classes",
            Tensor::Int32 {
                shape: vec![n],
                data: d.classes.clone(),
            },
        ),
    ]
}

#[cfg(test)]
#[path = "pose_tests.rs"]
mod tests;
