//! `region`: a detector run inside each box the request gives (`src/services/detection/
//! cascade_detect/region_detector.py` and `preprocess.py` of the Python region stage).
//!
//! Each given box is cut from the decoded frame, letterboxed to the detector's input size on the
//! plan's fill, and sent as a call of its own. What the detector finds comes back relative to that
//! box: `x1, y1, x2, y2` in 0 to 1 of the box. The decode equals `_fused_xyxy_score` and
//! `_decode_yolo_output_multi`: rows with a score above 0 and a box wider than zero, boxes in
//! 0 to 1 scaled up to network pixels when no value passes 1.5, the confidence floor kept with
//! `>=`, the letterbox undone, divided by the box's size, clamped to 0 to 1, and a collapsed box
//! dropped. A `raw` output (`[batch, N, 5 + classes]`) goes through the engine's one suppression
//! (`raw_suppress`) and the same mapping.

use gpu_frame::OutputTensor;

use super::detect::{INPUT, OUTPUT};
use super::{InputSpec, fp32_output, raw_suppress};
use crate::geometry::{GeometryError, Letterbox, letterbox_geometry, undo_letterbox};
use crate::kernels::{Filter, Resample};
use crate::pipeline::Tensor;
use crate::wire::plan::RegionDetectorSpec;

/// Columns of a fused row: `x1, y1, x2, y2, score, class`.
const FUSED_COLS: usize = 6;
/// The largest absolute value of a tensor of boxes that are already 0 to 1.
const NORMALISED_LIMIT: f64 = 1.5;

/// One given box as the detector's input: the canvas, its fill and the one resample.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxCanvas {
    /// The detector input tensor: name and `[1, 3, net, net]` shape.
    pub input: InputSpec,
    /// Letterbox padding value, 0 to 255.
    pub fill: u8,
    /// The single resample that writes the box's pixels into the canvas.
    pub resample: Resample,
    /// Where the box sits on the canvas and the scale to undo it.
    pub letterbox: Letterbox,
    /// Width and height of the box in frame pixels.
    pub size: (i64, i64),
}

/// The input of the detector for the frame rectangle `rect` (`x1, y1, x2, y2`, the last two
/// exclusive; [`crate::geometry::stored_box_rects`] gives it).
///
/// # Errors
///
/// The rectangle has no area.
pub fn canvas(spec: &RegionDetectorSpec, rect: [i64; 4]) -> Result<BoxCanvas, GeometryError> {
    let [x1, y1, x2, y2] = rect;
    let (w, h) = (x2 - x1, y2 - y1);
    let net = i64::from(spec.input_size);
    let lb = letterbox_geometry(w, h, net)?;
    let offset = usize::try_from(lb.top * net + lb.left).map_err(|_| GeometryError::EmptyWindow)?;
    Ok(BoxCanvas {
        input: InputSpec {
            name: INPUT,
            shape: [1, 3, net, net],
        },
        fill: u8::try_from(spec.letterbox_fill).unwrap_or(u8::MAX),
        resample: Resample {
            roi: [x1, y1, w, h],
            size: [lb.new_w, lb.new_h],
            window: [0, 0, lb.new_w, lb.new_h],
            dst_offset: offset,
            plane: net * net,
            row_stride: net,
            filter: Filter::Antialias,
        },
        letterbox: lb,
        size: (w, h),
    })
}

/// What the detector found inside one given box, in 0 to 1 of that box.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Found {
    /// `x1, y1, x2, y2` of each hit.
    pub boxes: Vec<[f64; 4]>,
    /// Score of each hit, parallel to `boxes`.
    pub scores: Vec<f64>,
    /// Class index of each hit, parallel to `boxes`.
    pub classes: Vec<i32>,
}

/// The first batch's rows of the answer: the width of a row and the values, row after row.
fn first_batch(outputs: &[OutputTensor], expected: &str) -> Result<(usize, Vec<f32>), String> {
    let (shape, mut values) = fp32_output(outputs, OUTPUT)?;
    let (rows, cols) = match shape {
        [_, rows, cols] | [rows, cols] => (
            usize::try_from(*rows).unwrap_or(0),
            usize::try_from(*cols).unwrap_or(0),
        ),
        other => return Err(format!("{OUTPUT} has shape {other:?}, not {expected}")),
    };
    values.truncate(rows * cols);
    Ok((cols, values))
}

/// The rows of a fused answer's first batch, as `[x1, y1, x2, y2, score, class]`.
fn fused_rows(outputs: &[OutputTensor]) -> Result<Vec<[f32; FUSED_COLS]>, String> {
    let (cols, values) = first_batch(outputs, "[batch, rows, 6]")?;
    if cols != FUSED_COLS {
        return Err(format!(
            "{OUTPUT} rows have {cols} values, not {FUSED_COLS}"
        ));
    }
    let (all, _) = values.as_chunks::<FUSED_COLS>();
    Ok(all.to_vec())
}

/// One hit as the answer carries it: relative to the box. `network` is the rectangle in the
/// detector's input pixels; the letterbox is undone, the rectangle divided by the box's size and
/// clamped to 0 to 1, and a collapsed one is dropped.
fn push_relative(
    found: &mut Found,
    canvas: &BoxCanvas,
    network: [f64; 4],
    (score, class): (f64, i32),
) {
    let lb = &canvas.letterbox;
    let (w, h) = (canvas.size.0.max(1) as f64, canvas.size.1.max(1) as f64);
    let [x1, y1, x2, y2] = undo_letterbox(network, lb.scale, (lb.pad_w, lb.pad_h));
    let unit = |v: f64, side: f64| (v / side).clamp(0.0, 1.0);
    let b = [unit(x1, w), unit(y1, h), unit(x2, w), unit(y2, h)];
    if b[2] <= b[0] || b[3] <= b[1] {
        return;
    }
    found.boxes.push(b);
    found.scores.push(score);
    found.classes.push(class);
}

/// Decode one fused answer: the hits at or above the plan's confidence floor, relative to the box.
///
/// # Errors
///
/// The answer has no `output0` or it is not `[batch, rows, 6]` float32.
pub fn settle_fused(
    outputs: &[OutputTensor],
    spec: &RegionDetectorSpec,
    canvas: &BoxCanvas,
) -> Result<Found, String> {
    let rows: Vec<[f32; FUSED_COLS]> = fused_rows(outputs)?
        .into_iter()
        .filter(|r| r[4] > 0.0 && r[2] > r[0])
        .collect();
    let boxes_normalised = rows
        .iter()
        .flat_map(|r| &r[..4])
        .map(|v| f64::from(*v).abs())
        .reduce(f64::max)
        .is_some_and(|widest| widest <= NORMALISED_LIMIT);
    let to_network = if boxes_normalised {
        f64::from(spec.input_size)
    } else {
        1.0
    };
    let mut found = Found::default();
    for row in rows
        .iter()
        .filter(|r| f64::from(r[4]) >= spec.confidence_floor)
    {
        let network = [row[0], row[1], row[2], row[3]].map(|v| f64::from(v) * to_network);
        // numpy's astype(np.int32) truncates toward zero
        push_relative(
            &mut found,
            canvas,
            network,
            (f64::from(row[4]), row[5] as i32),
        );
    }
    Ok(found)
}

/// Decode one raw answer: `[batch, N, 5 + classes]` rows suppressed by
/// [`raw_suppress::suppress`] (the one suppression every raw detector of the engine uses) with
/// the plan's confidence floor, the kept boxes in input pixels mapped as the fused ones are.
///
/// # Errors
///
/// The answer has no `output0`, it is not float32 `[batch, N, 5 + classes]`, or the floor is not
/// within 0 to 1.
pub fn settle_raw(
    outputs: &[OutputTensor],
    spec: &RegionDetectorSpec,
    canvas: &BoxCanvas,
) -> Result<Found, String> {
    let (cols, values) = first_batch(outputs, "[batch, rows, 5 + classes]")?;
    let mut found = Found::default();
    for kept in raw_suppress::suppress(&values, cols, spec.confidence_floor)? {
        let network = kept.rect.map(f64::from);
        push_relative(
            &mut found,
            canvas,
            network,
            (f64::from(kept.score), kept.class),
        );
    }
    Ok(found)
}

/// Decode one answer by the plan's `output`.
///
/// # Errors
///
/// The answer is not what `output` says, or `output` is neither `fused` nor `raw`.
pub fn settle(
    outputs: &[OutputTensor],
    spec: &RegionDetectorSpec,
    canvas: &BoxCanvas,
) -> Result<Found, String> {
    match spec.output.as_str() {
        "fused" => settle_fused(outputs, spec, canvas),
        "raw" => settle_raw(outputs, spec, canvas),
        other => Err(format!(
            "region_detector output {other:?} is neither fused nor raw"
        )),
    }
}

/// `region_boxes`, `region_scores`, `region_classes`, `region_counts`: every given box's hits
/// concatenated in the order of the given boxes, and one count per given box.
pub fn outputs(per_box: &[Found]) -> Vec<(&'static str, Tensor)> {
    let total = per_box.iter().map(|f| f.scores.len()).sum::<usize>() as i64;
    vec![
        (
            "region_boxes",
            Tensor::Fp64 {
                shape: vec![total, 4],
                data: per_box
                    .iter()
                    .flat_map(|f| f.boxes.iter().flatten().copied())
                    .collect(),
            },
        ),
        (
            "region_scores",
            Tensor::Fp64 {
                shape: vec![total],
                data: per_box
                    .iter()
                    .flat_map(|f| f.scores.iter().copied())
                    .collect(),
            },
        ),
        (
            "region_classes",
            Tensor::Int32 {
                shape: vec![total],
                data: per_box
                    .iter()
                    .flat_map(|f| f.classes.iter().copied())
                    .collect(),
            },
        ),
        (
            "region_counts",
            Tensor::Int32 {
                shape: vec![per_box.len() as i64],
                data: per_box
                    .iter()
                    .map(|f| i32::try_from(f.scores.len()).unwrap_or(i32::MAX))
                    .collect(),
            },
        ),
    ]
}

#[cfg(test)]
#[path = "region_tests.rs"]
mod tests;
