//! The segmenter service over the [`op_segment::Segmenter`]: `GET /health`, `POST /segment` and
//! `POST /segment/prompts` for the curation workers (v0.8.0 card S2), and masks from words and clicks
//! for the engine over gRPC on a port of its own (plan 39).
//!
//! * [`settings`]: `SEGMENTER_LISTEN_PORT`, `SEGMENTER_GRPC_PORT`, `SEGMENTER_LOG_LEVEL`,
//!   `SEGMENTER_MODEL_DIR` and `SEGMENTER_PRECISION`, and the refusal to start with a retired setting.
//! * [`wire`]: the request and response bodies.
//! * [`routes`]: the router, its bounds and its error answers.
//! * [`grpc`]: the gRPC service.
//! * [`serve`]: serving both ports with graceful shutdown, and the end of the service after a panic.
//! * [`probe`]: `op-segmenter health`.
#![forbid(unsafe_code)]

pub mod grpc;
pub mod probe;
pub mod routes;
pub mod serve;
pub mod settings;
pub mod wire;

/// How many jobs wait for the model thread, in each of its two queues.
pub const QUEUE_CAPACITY: usize = 16;
