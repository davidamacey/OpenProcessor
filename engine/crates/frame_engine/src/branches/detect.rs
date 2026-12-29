//! `detect` (`frame_engine/branches/detect.py`): the detector letterbox (round 1), its boxes
//! (settle), the blur sums (finish).
//!
//! The letterbox is the frame resampled (antialiased) into the canvas at the letterbox geometry,
//! on the model's fill. The detector is a fused end-to-end model: one tensor `[batch, 300, 6]`,
//! rows `x1, y1, x2, y2, score, class` in letterboxed input pixels, zero-padded past the last
//! detection; a row counts when its score is above 0. Each detection's rectangle
//! (`crop_rect(undo_letterbox(box))`) is what the crop branches cut. The blur sums are the
//! frame's and every detection's clamped rectangle (`blur_rect`): pixels, sum and sum of squares
//! of OpenCV's Laplacian on the grey plane.

use bytes::Bytes;
use gpu_frame::OutputTensor;

use super::{InputSpec, fp32_output};
use crate::geometry::{
    GeometryError, Letterbox, blur_rect, crop_rect, letterbox_rect, undo_letterbox,
};
use crate::kernels::{Filter, Resample};
use crate::pipeline::Tensor;

/// Name of the detector's input tensor.
pub const INPUT: &str = "images";
/// Name of the detector's output tensor, `[batch, rows, 6]` of `x1, y1, x2, y2, score, class`.
pub const OUTPUT: &str = "output0";

/// The detector's input for a frame of `w x h`: the canvas, its fill and the one resample.
#[derive(Debug, Clone, PartialEq)]
pub struct Canvas {
    /// The detector input tensor: name and `[1, 3, net_h, net_w]` shape.
    pub input: InputSpec,
    /// Letterbox padding value, 0 to 255.
    pub fill: u8,
    /// The single resample that writes the scaled frame into the canvas.
    pub resample: Resample,
    /// Where the frame sits on the canvas and the scale to undo it.
    pub letterbox: Letterbox,
}

/// The input of a detector with the square side `input_size` and padding value `letterbox_fill`
/// (the plan's `detector` or a `more_detectors` entry).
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
    canvas_rect(input_size, input_size, letterbox_fill, w, h)
}

/// [`canvas`] for a detector input of `net_w` x `net_h` pixels (a rectangle of the model's shape
/// set): the frame keeps its aspect, one scale for both axes, and the margin of each axis is
/// split on that axis.
///
/// # Errors
///
/// As [`canvas`].
pub fn canvas_rect(
    net_w: u32,
    net_h: u32,
    letterbox_fill: u32,
    w: u32,
    h: u32,
) -> Result<Canvas, GeometryError> {
    let (nw, nh) = (i64::from(net_w), i64::from(net_h));
    let lb = letterbox_rect(i64::from(w), i64::from(h), nw, nh)?;
    let offset = usize::try_from(lb.top * nw + lb.left).map_err(|_| GeometryError::EmptyWindow)?;
    Ok(Canvas {
        input: InputSpec {
            name: INPUT,
            shape: [1, 3, nh, nw],
        },
        fill: u8::try_from(letterbox_fill).unwrap_or(u8::MAX),
        resample: Resample {
            roi: [0, 0, i64::from(w), i64::from(h)],
            size: [lb.new_w, lb.new_h],
            window: [0, 0, lb.new_w, lb.new_h],
            dst_offset: offset,
            plane: nw * nh,
            row_stride: nw,
            filter: Filter::Antialias,
        },
        letterbox: lb,
    })
}

/// The detector's answer as the photo keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct Detections {
    /// Letterboxed input pixels, one row per detection.
    pub boxes: Vec<[f32; 4]>,
    /// Score of each detection, parallel to `boxes`.
    pub scores: Vec<f32>,
    /// Class index of each detection, parallel to `boxes`.
    pub classes: Vec<i32>,
    /// Each detection's rectangle in frame pixels (`x1, y1, x2, y2`, exclusive ends).
    pub rects: Vec<[i64; 4]>,
    /// The letterbox the boxes were produced under, kept to map them back to the frame.
    pub letterbox: Letterbox,
}

fn frame_box(b: &[f32; 4], lb: &Letterbox) -> [f64; 4] {
    undo_letterbox(b.map(f64::from), lb.scale, (lb.pad_w, lb.pad_h))
}

impl Detections {
    /// Each detection's box in frame pixels as a float, before it is rounded to a rectangle: what
    /// the product stores as `bbox_norm` once divided by the frame size.
    pub fn frame_boxes(&self) -> Vec<[f64; 4]> {
        self.boxes
            .iter()
            .map(|b| frame_box(b, &self.letterbox))
            .collect()
    }
}

/// `Detect.settle`: the rows of the first batch whose score is above 0.
///
/// # Errors
///
/// The output tensor is missing, is not FP32, or is not `[batch, rows, 6]`.
pub fn settle(
    outputs: &[OutputTensor],
    lb: &Letterbox,
    w: u32,
    h: u32,
) -> Result<Detections, String> {
    let (shape, values) = fp32_output(outputs, OUTPUT)?;
    let (Some(&cols), true) = (shape.last(), shape.len() == 3) else {
        return Err(format!(
            "{OUTPUT} has shape {shape:?}, not [batch, rows, 6]"
        ));
    };
    if cols != 6 {
        return Err(format!("{OUTPUT} rows have {cols} values, not 6"));
    }
    let per_batch = usize::try_from(shape[1]).unwrap_or(0) * 6;
    let (rows, _) = values[..per_batch.min(values.len())].as_chunks::<6>();
    Ok(detections_of(
        lb,
        w,
        h,
        rows.iter()
            .filter(|r| r[4] > 0.0)
            // numpy's astype(np.int32) truncates toward zero
            .map(|r| ([r[0], r[1], r[2], r[3]], r[4], r[5] as i32)),
    ))
}

/// `v` over `size`, clamped to 0 to 1: a coordinate of a normalised box in the answer.
pub(super) fn unit(v: f64, size: u32) -> f32 {
    (v / f64::from(size.max(1))).clamp(0.0, 1.0) as f32
}

/// The detections of `rows` (`box`, score, class), each box mapped to a frame rectangle.
pub(super) fn detections_of(
    lb: &Letterbox,
    w: u32,
    h: u32,
    rows: impl Iterator<Item = ([f32; 4], f32, i32)>,
) -> Detections {
    let mut d = Detections {
        boxes: Vec::new(),
        scores: Vec::new(),
        classes: Vec::new(),
        rects: Vec::new(),
        letterbox: *lb,
    };
    for (b, score, class) in rows {
        d.rects
            .push(crop_rect(frame_box(&b, lb), i64::from(w), i64::from(h)));
        d.boxes.push(b);
        d.scores.push(score);
        d.classes.push(class);
    }
    d
}

/// The rectangles the blur kernel sums: the frame, then each detection's clamped rectangle that
/// is not empty; and per detection, its clamped rectangle or `None`.
pub fn blur_rects(d: &Detections, w: u32, h: u32) -> (Vec<[i64; 4]>, Vec<Option<[i64; 4]>>) {
    blur_rects_of(&[d], w, h)
}

/// [`blur_rects`] over the detections of several detectors, each box under the letterbox of its
/// own detector, the main detector's first: the order `det_boxes` has.
pub fn blur_rects_of(
    parts: &[&Detections],
    w: u32,
    h: u32,
) -> (Vec<[i64; 4]>, Vec<Option<[i64; 4]>>) {
    let (w, h) = (i64::from(w), i64::from(h));
    let clamped: Vec<Option<[i64; 4]>> = parts
        .iter()
        .flat_map(|d| {
            d.boxes
                .iter()
                .map(|b| blur_rect(frame_box(b, &d.letterbox), w, h))
        })
        .collect();
    let mut summed = vec![[0, 0, w, h]];
    summed.extend(clamped.iter().flatten());
    (summed, clamped)
}

/// [`blur_rects`] for the rectangles of the request's given boxes, which `stored_box_rects` made
/// at least one pixel wide and high inside the frame: none is empty.
pub fn blur_rects_given(
    rects: &[[i64; 4]],
    w: u32,
    h: u32,
) -> (Vec<[i64; 4]>, Vec<Option<[i64; 4]>>) {
    let mut summed = vec![[0, 0, i64::from(w), i64::from(h)]];
    summed.extend(rects);
    (summed, rects.iter().copied().map(Some).collect())
}

/// `blur_sums`, `int64 [1 + detections, 3]` (`[1 + n, 3]` for the `n` given boxes of a plan that cuts crops
/// from them): (pixels, sum, sum of squares) of the frame, then
/// of each detection, `(0, 0, 0)` for one whose rectangle is empty. `sums` holds one pair per
/// summed rectangle, in [`blur_rects`] order.
///
/// # Errors
///
/// The number of sums is not one per rectangle that `blur_rects` returned.
pub fn blur_sums(
    w: u32,
    h: u32,
    clamped: &[Option<[i64; 4]>],
    sums: &[[i64; 2]],
) -> Result<Tensor, String> {
    pixel_rows(w, h, clamped, sums, "blur sums")
}

/// `box_exposure`, `int64 [1 + detections, 3]` in the rows of [`blur_sums`]: (pixels, dark, bright)
/// of the frame, then of each detection, `(0, 0, 0)` for one whose rectangle is empty. `counts`
/// holds the dark and bright counts of each summed rectangle, in [`blur_rects`] order.
///
/// # Errors
///
/// The number of counts is not one pair per rectangle that `blur_rects` returned.
pub fn box_exposure(
    w: u32,
    h: u32,
    clamped: &[Option<[i64; 4]>],
    counts: &[[i64; 2]],
) -> Result<Tensor, String> {
    pixel_rows(w, h, clamped, counts, "exposure counts")
}

/// The rows of [`blur_sums`] and [`box_exposure`]: the pixel count of the frame and of each
/// clamped rectangle, then the pair the device summed for it.
fn pixel_rows(
    w: u32,
    h: u32,
    clamped: &[Option<[i64; 4]>],
    pairs: &[[i64; 2]],
    what: &str,
) -> Result<Tensor, String> {
    let expected = 1 + clamped.iter().flatten().count();
    if pairs.len() != expected {
        return Err(format!("{} {what} for {expected} rectangles", pairs.len()));
    }
    let mut next = pairs.iter();
    let mut data = Vec::with_capacity(3 * (1 + clamped.len()));
    let mut row = |pixels: i64, pair: Option<&[i64; 2]>| {
        let [a, b] = pair.copied().unwrap_or([0, 0]);
        data.extend([pixels, a, b]);
    };
    row(i64::from(w) * i64::from(h), next.next());
    for r in clamped {
        match r {
            Some([x1, y1, x2, y2]) => row((x2 - x1) * (y2 - y1), next.next()),
            None => row(0, None),
        }
    }
    Ok(Tensor::Int64 {
        shape: vec![1 + clamped.len() as i64, 3],
        data,
    })
}

/// What a later detector gave: its detections, or the text of the failure `detector_errors` names.
pub type LaterResult = Result<Detections, String>;

/// The call owners of the later detectors, in plan order (the main detector's is `"detect"`): one
/// per entry the plan may hold after the main one (the engine's cap is 8 detectors in all).
const LATER_OWNERS: [&str; 7] = [
    "detect_1", "detect_2", "detect_3", "detect_4", "detect_5", "detect_6", "detect_7",
];

/// The owner of the call of the later detector at `index` (0 is the first after the main one).
pub fn later_owner(index: usize) -> Option<&'static str> {
    LATER_OWNERS.get(index).copied()
}

/// What the detectors of one photo found: the main detector's detections and each later
/// detector's result in plan order.
#[derive(Debug, Clone, PartialEq)]
pub struct Detected {
    /// The main detector's detections.
    pub main: Detections,
    /// The later detectors' results, one per `more_detectors` entry.
    pub later: Vec<LaterResult>,
}

impl Detected {
    /// The detections of the detectors that answered, each with its index in the plan (0 is the
    /// main detector), in the order `det_boxes` holds them.
    pub fn parts(&self) -> Vec<(usize, &Detections)> {
        std::iter::once((0, &self.main))
            .chain(
                self.later
                    .iter()
                    .enumerate()
                    .filter_map(|(i, r)| r.as_ref().ok().map(|d| (i + 1, d))),
            )
            .collect()
    }
}

/// The tensors of the settle: `letterbox`, `det_boxes`, `det_scores`, `det_classes`, then
/// `det_source`, `det_letterbox` and `detector_errors`.
///
/// `main` is the main detector's detections and `later` the later detectors' results in plan
/// order. The boxes are concatenated main first, each still in the letterboxed input pixels of
/// the detector that gave it; a failed later detector adds no box, a zero row to `det_letterbox`
/// and an entry to `detector_errors`. A plan with only the main detector passes no `later`.
pub fn outputs(main: &Detections, later: &[LaterResult]) -> Vec<(&'static str, Tensor)> {
    let lb = &main.letterbox;
    let all: Vec<Option<&Detections>> = std::iter::once(Some(main))
        .chain(later.iter().map(|r| r.as_ref().ok()))
        .collect();
    let kept: Vec<(usize, &Detections)> = all
        .iter()
        .enumerate()
        .filter_map(|(i, d)| d.map(|d| (i, d)))
        .collect();
    let n = kept.iter().map(|(_, d)| d.boxes.len()).sum::<usize>() as i64;
    let rows: Vec<f64> = all
        .iter()
        .flat_map(|d| {
            d.map_or([0.0; 3], |d| {
                [d.letterbox.scale, d.letterbox.pad_w, d.letterbox.pad_h]
            })
        })
        .collect();
    vec![
        (
            "letterbox",
            Tensor::Fp64 {
                shape: vec![3],
                data: vec![lb.scale, lb.pad_w, lb.pad_h],
            },
        ),
        (
            "det_boxes",
            Tensor::Fp32 {
                shape: vec![n, 4],
                data: kept
                    .iter()
                    .flat_map(|(_, d)| d.boxes.iter().flatten().copied())
                    .collect(),
            },
        ),
        (
            "det_scores",
            Tensor::Fp32 {
                shape: vec![n],
                data: kept
                    .iter()
                    .flat_map(|(_, d)| d.scores.iter().copied())
                    .collect(),
            },
        ),
        (
            "det_classes",
            Tensor::Int32 {
                shape: vec![n],
                data: kept
                    .iter()
                    .flat_map(|(_, d)| d.classes.iter().copied())
                    .collect(),
            },
        ),
        (
            "det_source",
            Tensor::Int32 {
                shape: vec![n],
                data: kept
                    .iter()
                    .flat_map(|(i, d)| std::iter::repeat_n(*i as i32, d.boxes.len()))
                    .collect(),
            },
        ),
        (
            "det_letterbox",
            Tensor::Fp64 {
                shape: vec![all.len() as i64, 3],
                data: rows,
            },
        ),
        ("detector_errors", detector_errors(later)),
    ]
}

/// `detector_errors`: the JSON list `[{"detector": 2, "error": "<text>"}]` of the later detectors
/// that failed, `[]` when none did.
fn detector_errors(later: &[LaterResult]) -> Tensor {
    let failed: Vec<serde_json::Value> = later
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            r.as_ref()
                .err()
                .map(|why| serde_json::json!({"detector": i + 1, "error": why}))
        })
        .collect();
    Tensor::Bytes(vec![Bytes::from(
        serde_json::Value::Array(failed).to_string(),
    )])
}

#[cfg(test)]
#[path = "detect_tests.rs"]
mod tests;
