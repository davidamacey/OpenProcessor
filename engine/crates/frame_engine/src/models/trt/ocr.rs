//! PP-OCR on the TensorRT executor (plan 09 sections 3.2 and 5): one profile per shape bucket of
//! the `rust` executor's warm set (`ppocr_rs::buckets`), and the readers of the engine's rows.
//!
//! The detector's engine writes the probability map pixel after pixel; the `rust` kernel writes
//! sixteen phases per cell that the forward pass puts in place, so the TensorRT run's forward pass
//! skips that step ([`OcrDetForward::unshuffled`]). The recogniser's engine writes `classes`
//! probabilities per time step with no padding to a tile, so its reader's row stride is the class
//! count. A shape outside the buckets has no profile: the call is refused naming the shapes built,
//! never resized (the `rust` executor lowers any valid shape on its first call; an engine cannot).
//! That is why `auto` serves the family on the `rust` executor ([`crate::models::executor::VERDICTS`]):
//! these sessions run only under an explicit `tensorrt` for `ocr`.

use ppocr_rs::buckets::Shape;
use ppocr_rs::spec::REC_HEIGHT;

use crate::models::rows::{OcrDetForward, OcrRecForward, RowsRun};

/// The input shapes `(height, width)` of the detector (`det`) or the recogniser of `buckets`.
#[must_use]
pub fn shapes(detector: bool, buckets: &[Shape]) -> Vec<(usize, usize)> {
    buckets
        .iter()
        .filter_map(|s| match *s {
            Shape::Det { h, w } if detector => Some((h, w)),
            Shape::Rec { w } if !detector => Some((REC_HEIGHT, w)),
            _ => None,
        })
        .collect()
}

/// The detector's forward pass over an engine's rows.
#[must_use]
pub fn det_forward<R: RowsRun>(run: R) -> OcrDetForward<R> {
    OcrDetForward::new(run).unshuffled()
}

/// The recogniser's forward pass over an engine's rows of `classes` probabilities per step.
#[must_use]
pub fn rec_forward<R: RowsRun>(run: R, classes: usize) -> OcrRecForward<R> {
    OcrRecForward::new(run, classes)
}

#[cfg(test)]
mod tests;
