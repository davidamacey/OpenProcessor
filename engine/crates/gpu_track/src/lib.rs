//! Multi-object tracking for the video path: the NvSORT-equivalent tracker of plan section 6.7.
//!
//! Written from NVIDIA's published Gst-nvtracker documentation and the papers it builds on (SORT,
//! `DeepSORT`), with black-box output comparison; no `DeepStream` binary is read.
//!
//! - [`kalman`]: the constant-velocity bbox filter of the documentation's "simple bbox" estimator;
//! - [`assoc`]: `IoU`, size similarity, the weighted pair score and the greedy matcher.

#![forbid(unsafe_code)]

pub mod assoc;
mod bbox;
pub mod kalman;

pub use bbox::BBox;
