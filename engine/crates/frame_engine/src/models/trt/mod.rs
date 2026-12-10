//! The TensorRT executor of the networks (plan 09 sections 3 and 4): the engines a model's
//! repository folder holds, which of them may run, and the sessions that run them inside the frame
//! engine's process on its own streams and device memory.
//!
//! - [`engine_dir`]: finding a model's engines and refusing a stale one, naming the cause (section
//!   4.4), over [`engine_json`] (the strict reader of `engine.json`).

pub mod engine_dir;
pub mod engine_json;
pub(crate) mod strict_json;
