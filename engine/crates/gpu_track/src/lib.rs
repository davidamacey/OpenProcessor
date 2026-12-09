//! Multi-object tracking for the video path: the NvSORT-equivalent tracker of plan section 6.7.
//!
//! Written from NVIDIA's published Gst-nvtracker documentation and the papers it builds on (SORT,
//! `DeepSORT`), with black-box output comparison; no `DeepStream` binary is read.
//!
//! - [`kalman`]: the constant-velocity bbox filter of the documentation's "simple bbox" estimator.

#![forbid(unsafe_code)]

mod bbox;
pub mod kalman;

pub use bbox::BBox;
