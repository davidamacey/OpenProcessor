//! Scheduling for GPU model runners, with no CUDA, tonic or axum type in its tree: the class
//! queue and the Triton-style dynamic batcher ([`batcher`]), admission with a retry hint
//! ([`admission`]) and the model residency state machine ([`residency`]).
//!
//! The crate knows nothing of the product: the unit of work, the compatibility key of a batch
//! and the meaning of a class are the caller's. Its design is Triton's dynamic batcher
//! (<https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md>) and the
//! scheduling crates of the sibling transcription engine; the plan is `docs/design/v080_rust/00_plan.md`,
//! sections 4.1 and 6.2 to 6.3.
#![forbid(unsafe_code)]

pub mod admission;
pub mod batcher;
pub mod class;
pub mod clock;
pub mod queue;
pub mod residency;
mod sync;

pub use admission::{
    Admission, AdmissionLimits, AdmissionSnapshot, DeviceCapacity, NoDeviceArena, Permit,
    PermitHold, RejectReason, Rejection,
};
pub use batcher::{
    Batch, BatchItem, BatcherConfig, BatcherConfigError, BatcherCore, Busy, Poll, Polled, Refused,
    Submission, TooManyRows,
};
pub use class::{Class, FairnessKey, WorkUnits};
pub use clock::{Clock, ManualClock, SystemClock};
pub use queue::{ClassQueue, DEFAULT_TURN_AFTER, QueueFull, Queued};
pub use residency::{DrainStatus, Lease, Residency, ResidencyError, ResidencyState};
