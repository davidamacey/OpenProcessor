//! The in-process models of the frame engine (v0.8.0 plan sections 6.1, 6.3 and 6.5): the
//! `InProcess` filling of [`gpu_frame::ModelCalls`] over the GPU runtime, the `Routed` filling
//! that lets gated families run beside the model server, a stub family that needs no card, and
//! the settings and series they bring.
//!
//! The branches call [`gpu_frame::ModelCalls`] and know none of this: a family joins by
//! implementing [`gpu_runtime::ModelBuilder`] for [`InferJob`]s and being loaded into the registry.

pub mod clip;
pub mod config;
pub mod device;
pub mod faces;
pub mod families;
pub mod identity_text;
pub mod in_process;
pub mod job;
pub mod ledger;
pub mod metrics;
pub mod ocr;
pub mod pe;
pub mod routed;
pub mod rows;
pub mod stub;
pub mod wired;
pub mod yolo;

pub use config::NativeSettings;
pub use in_process::{DRAIN_BOUND, InProcess, Queueing, Residents};
pub use job::{EventHandle, Handoff, InferJob, InputSpan, ShapeKey};
pub use metrics::{Metered, ModelEvents, ModelMetrics};
pub use routed::{Held, Holds, Routed};

#[cfg(test)]
pub(crate) mod tests;
