//! SAM 3 candidates and the model thread of the segmenter service (v0.8.0 card S2).
//!
//! * [`candidate`]: pixel boxes, scores and masks to the wire's candidates (normalized boxes,
//!   rectangularity, polygons); the polygon method is [`mask_outline::polygon`].
//! * [`decode`]: the submitted base64 image to RGB.
//! * [`segmenter`]: the [`Segmenter`] trait the service holds, and the job types.
//! * [`queue`]: the two queues in front of the model thread, and which job is next.
//! * [`model`]: [`SegmentModel`], `sam3rs::Sam3` on one thread behind them.
//! * [`residency`]: when a model loaded on demand is loaded and given back.
//! * [`shapes`]: one object's clicks, and the model over a 1008x1008 picture (plan 39).
//! * [`masks`]: words and clicks on such a picture to masks at its display size, and the embedding kept.
//!
//! sam3rs 0.4.0 is used with its default features off (no Hugging Face client); the CUDA driver and
//! cuBLAS load at run time, so this crate builds and its tests run without a GPU.
#![forbid(unsafe_code)]

pub mod candidate;
pub mod decode;
pub mod error;
pub mod masks;
pub mod model;
pub mod queue;
pub mod residency;
pub mod segmenter;
pub mod shapes;

pub use candidate::{
    Candidate, DEFAULT_MAX_CANDIDATES, DEFAULT_MIN_SCORE, Detected, MAX_CANDIDATES, Rules,
    bbox_norm, build_candidates, rectangularity,
};
pub use decode::{DecodedImage, MAX_SIDE, decode_image};
pub use error::SegmentError;
pub use mask_outline::{MAX_POINTS, mask_polygon};
pub use masks::{
    FoundMask, Kept, MAX_JOB_PROMPTS, MAX_RUNS_PER_JOB, MAX_RUNS_PER_MASK, MaskJob, MaskOutcome,
    MaskPrompt, run_masks,
};
pub use model::{Engine, Sam3Config, SegmentModel};
pub use queue::Priority;
pub use residency::{Card, CardFacts, Clock, KEEP_FREE_BYTES, LEASE_SILENCE, LoadError, OnDemand};
pub use sam3rs::{Detection, PointPrompt, Precision, RgbImage};
pub use segmenter::{
    Job, JobResult, MAX_PROMPT_BYTES, MasksReply, MasksResult, PromptOutcome, PromptSpec, Reply,
    Segmenter, Status,
};
pub use shapes::{
    LOW_RES_SIDE, MAX_SHAPE_POINTS, SHAPES_PER_CALL, SQUARE_SIDE, Shape, SquareModel, TrackedMask,
};
