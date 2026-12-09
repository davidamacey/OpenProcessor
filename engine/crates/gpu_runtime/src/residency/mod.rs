//! What a repository reports of a model: its state, why it is in it, and how many calls hold it
//! (plan 6.3, 6.4).
//!
//! The state machine itself is [`gpu_sched::Residency`]; the registry runs it, the governor holds
//! the byte ledger and the weight store the shared tensors. This module is the read side the
//! repository index and the statistics call are answered from, so the front never reaches into
//! the registry's entries.

mod status;

pub use status::ModelStatus;
