//! PP-OCR on the TensorRT executor (plan 09 sections 3.2 and 5, plan 29): one engine per network
//! whose one optimisation profile is a range ([`range`]: every shape the `rust` executor accepts),
//! the warm shapes of [`shapes`] made at load, and the readers of the engine's rows.
//!
//! The detector's engine writes the probability map pixel after pixel; the `rust` kernel writes
//! sixteen phases per cell that the forward pass puts in place, so the TensorRT run's forward pass
//! skips that step ([`OcrDetForward::unshuffled`]). The recogniser's engine writes `classes`
//! probabilities per time step with no padding to a tile, so its reader's row stride is the class
//! count. A shape is never resized or padded onto another: the shape asked is the one run, made
//! on its first call ([`super::range::RangeRows`]), and a shape outside the range is refused naming
//! both.

use ppocr_rs::buckets::Shape;
use ppocr_rs::graph::{MAX_SIDE, MAX_WIDTH, MIN_SIDE, MIN_WIDTH};
use ppocr_rs::spec::REC_HEIGHT;

use super::engine_json::ShapeRange;

use crate::models::rows::{OcrDetForward, OcrRecForward, RowsRun};

/// The input shapes `(height, width)` of the detector (`detector`) or the recogniser of `buckets`:
/// the shapes whose sessions are made at load.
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

/// The shape `(height, width)` the detector's kernels are tuned for (plan 29 section 3.2). It is
/// not the shape of a camera photo: `det_size` makes 1440 x 1920 of one of 4032 x 3024.
const DET_OPT: (usize, usize) = (736, 992);
/// The width the recogniser's kernels are tuned for: the narrowest batch of the text path.
const REC_OPT_WIDTH: usize = 320;

/// The one range profile of the detector (`detector`) or the recogniser: every shape the `rust`
/// executor accepts (the bounds of [`ppocr_rs::graph`]). The detector's sides must also be
/// multiples of 32, which a profile cannot say: that is the session's check.
#[must_use]
pub fn range(detector: bool) -> ShapeRange {
    if detector {
        ShapeRange {
            min: (MIN_SIDE, MIN_SIDE),
            opt: DET_OPT,
            max: (MAX_SIDE, MAX_SIDE),
        }
    } else {
        ShapeRange {
            min: (REC_HEIGHT, MIN_WIDTH),
            opt: (REC_HEIGHT, REC_OPT_WIDTH),
            max: (REC_HEIGHT, MAX_WIDTH),
        }
    }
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
