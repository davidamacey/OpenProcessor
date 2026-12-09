//! SAM 3 candidates and the model thread of the segmenter service (v0.8.0 card S2).
//!
//! * [`candidate`]: pixel boxes, scores and masks to the wire's candidates (normalized boxes,
//!   rectangularity, polygons); the polygon method is [`polygon`].
//! * [`decode`]: the submitted base64 image to RGB.
//! * [`segmenter`]: the [`Segmenter`] trait the service holds, and the job types.
//! * [`model`]: [`SegmentModel`], `sam3rs::Sam3` on one thread behind a bounded queue.
//!
//! sam3rs 0.4.0 is used with its default features off (no Hugging Face client); the CUDA driver and
//! cuBLAS load at run time, so this crate builds and its tests run without a GPU.
#![forbid(unsafe_code)]

pub mod candidate;
pub mod decode;
pub mod error;
pub mod model;
pub mod polygon;
pub mod segmenter;

pub use candidate::{
    Candidate, DEFAULT_MAX_CANDIDATES, DEFAULT_MIN_SCORE, Detected, MAX_CANDIDATES, Rules,
    bbox_norm, build_candidates, rectangularity,
};
pub use decode::{DecodedImage, MAX_SIDE, decode_image};
pub use error::SegmentError;
pub use model::{Engine, Sam3Config, SegmentModel};
pub use polygon::{MAX_POINTS, mask_polygon};
pub use sam3rs::Precision;
pub use segmenter::{
    Job, JobResult, MAX_PROMPT_BYTES, PromptOutcome, PromptSpec, Reply, Segmenter, Status,
};
