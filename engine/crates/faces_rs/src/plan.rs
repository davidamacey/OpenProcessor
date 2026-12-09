//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch size
//! (plan section 6.3). FP32 is the only precision built so far; the planner is `gpu_nn`'s, shared by
//! every family.

pub use gpu_nn::net::session::arena;
