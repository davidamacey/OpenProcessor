//! The segmenter service: `GET /health`, `POST /segment` and `POST /segment/prompts` over the
//! [`op_segment::Segmenter`] (v0.8.0 card S2).
//!
//! * [`settings`]: `SEGMENTER_LISTEN_PORT`, `SEGMENTER_LOG_LEVEL`, `SEGMENTER_MODEL_DIR` and
//!   `SEGMENTER_PRECISION`, and the refusal to start with a retired setting.
//! * [`wire`]: the request and response bodies.
//! * [`routes`]: the router, its bounds and its error answers.
//! * [`serve`]: serving with graceful shutdown.
//! * [`probe`]: `op-segmenter health`.
#![forbid(unsafe_code)]

pub mod probe;
pub mod routes;
pub mod serve;
pub mod settings;
pub mod wire;

/// How many jobs wait for the model thread.
pub const QUEUE_CAPACITY: usize = 16;
