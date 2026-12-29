//! The two wire forms of a mask (plan 39 section D6):
//!
//! * [`polygon`]: the outline of a byte mask, its largest outer contour simplified;
//! * [`runs`]: COCO run lengths at a display size, written straight from the model's coarse grid.
#![forbid(unsafe_code)]

pub mod polygon;
pub mod runs;

pub use polygon::{MAX_POINTS, mask_polygon};
pub use runs::{Grid, MAX_SIDE, Runs, RunsError, from_grid};
