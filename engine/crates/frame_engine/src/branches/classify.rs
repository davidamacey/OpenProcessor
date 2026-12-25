//! `classify_crops` (round 2): a classification model over the boxes of the crop list. Each box is
//! cut as the crop encoder's boxes are (`embed.rs`, the recipe the plan names;
//! `center_crop_antialias` is the model family's own input), sent in calls of the plan's batch, and
//! answered with its `top_k` most probable classes.
//!
//! A class is answered as its column in **this** model's answer, the number its manifest names; the
//! caller turns it into the name, which is the class's identity, with that model's list only. A box
//! that holds no pixel is not sent: its rows are zero and its `crop_classified` is false.

use gpu_frame::OutputTensor;

use super::embed::{CropPlan, Squares, square_chunks};
use super::fp32_output;
use crate::geometry::GeometryError;
use crate::pipeline::Tensor;
use crate::wire::contract::contract;
use crate::wire::plan::CropClassifySpec;

/// The branch's name in the plan and in `branch_status`, and the owner of its calls.
pub const BRANCH: &str = "classify_crops";
/// Name of the classification model's input tensor.
pub const INPUT: &str = "images";
/// Name of the classification model's output tensor, `[rows, classes]` float32 probabilities.
pub const OUTPUT: &str = "output0";

/// The calls of the boxes' squares; `picked` says which boxes are sent.
///
/// # Errors
///
/// The square size does not fit the address range, or the recipe is not one of the contract's.
pub fn crop_plan(spec: &CropClassifySpec, rects: &[[i64; 4]]) -> Result<CropPlan, GeometryError> {
    let picked = rects
        .iter()
        .map(|[x1, y1, x2, y2]| x2 > x1 && y2 > y1)
        .collect();
    let squares = Squares {
        input: INPUT,
        size: spec.size,
        batch: spec.batch,
        recipe: &spec.crop_recipe,
        // only `letterbox` leaves bytes unwritten: the protocol's crop fill
        fill: u8::try_from(contract().plan.crop_fill_default).unwrap_or(u8::MAX),
    };
    square_chunks(squares, rects, picked)
}

/// The `top_k` most probable columns of one row, best first, ties to the lower column.
fn best_columns(row: &[f32], top_k: usize) -> Vec<(i32, f32)> {
    let mut best: Vec<(i32, f32)> = Vec::with_capacity(top_k + 1);
    for (column, p) in row.iter().enumerate() {
        let at = best.partition_point(|&(_, q)| q >= *p);
        if at < top_k {
            best.insert(at, (i32::try_from(column).unwrap_or(i32::MAX), *p));
            best.truncate(top_k);
        }
    }
    best
}

/// `crop_class_ids` and `crop_class_scores` (`[boxes, top_k]`, a row per box of the crop list, zero
/// for a box that was not sent) and `crop_classified`. `answers` are the calls' answers in order,
/// each with the number of crops it was sent.
///
/// # Errors
///
/// An answer is not a classifier's: `output0` missing or not float32, not `[crops, classes]`, fewer
/// classes than `top_k`, or a probability that is not finite.
pub fn outputs(
    classified: &[bool],
    top_k: usize,
    answers: &[(usize, Vec<OutputTensor>)],
) -> Result<[(&'static str, Tensor); 3], String> {
    let top_k = top_k.max(1);
    let mut best: Vec<(i32, f32)> = Vec::new();
    for (sent, answer) in answers {
        let (shape, values) = fp32_output(answer, OUTPUT)?;
        let &[rows, classes] = shape else {
            return Err(format!(
                "{OUTPUT} has shape {shape:?}, not [crops, classes]"
            ));
        };
        if usize::try_from(rows) != Ok(*sent) {
            return Err(format!("{OUTPUT} has {rows} rows for {sent} crops"));
        }
        let classes = usize::try_from(classes).unwrap_or(0);
        if classes < top_k {
            return Err(format!("{OUTPUT} has {classes} classes, top_k is {top_k}"));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("{OUTPUT} holds a value that is not finite"));
        }
        for row in values.chunks_exact(classes) {
            best.extend(best_columns(row, top_k));
        }
    }
    let mut ids = Vec::with_capacity(classified.len() * top_k);
    let mut scores = Vec::with_capacity(classified.len() * top_k);
    let mut rows = best.chunks_exact(top_k);
    for sent in classified {
        if *sent {
            let row = rows.next().ok_or("fewer answered rows than crops")?;
            ids.extend(row.iter().map(|(column, _)| *column));
            scores.extend(row.iter().map(|(_, p)| *p));
        } else {
            ids.resize(ids.len() + top_k, 0);
            scores.resize(scores.len() + top_k, 0.0);
        }
    }
    let shape = vec![classified.len() as i64, top_k as i64];
    Ok([
        (
            "crop_class_ids",
            Tensor::Int32 {
                shape: shape.clone(),
                data: ids,
            },
        ),
        (
            "crop_class_scores",
            Tensor::Fp32 {
                shape,
                data: scores,
            },
        ),
        (
            "crop_classified",
            Tensor::Bool {
                shape: vec![classified.len() as i64],
                data: classified.to_vec(),
            },
        ),
    ])
}

#[cfg(test)]
#[path = "classify_tests.rs"]
mod tests;
