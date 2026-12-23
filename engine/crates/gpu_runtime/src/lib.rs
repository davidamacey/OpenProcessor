//! The GPU runtime of the native engine (plan 4.1, 6.3): everything a model family needs from
//! the card, and nothing of the product.
//!
//! - **The card.** [`DeviceSelection`] proves which physical card an ordinal is by PCI bus id and
//!   UUID, never by index; [`CudaDevice`] opens it on the primary context; [`NvmlLib`] and
//!   [`NvmlSampler`] watch it.
//! - **The ledger.** [`EvictingGovernor`] leases every byte the engine holds against the card's
//!   budget, shrinks it when NVML sees another process, and refuses a lease beyond it with the
//!   arithmetic. It never frees anything: unloading is the registry's.
//! - **Memory.** [`PinnedPool`] stages every host-device copy; [`WeightStore`] keeps each tensor
//!   (safetensors, mapped, verified by SHA-256) resident once however many models carry it;
//!   [`plan`](planner::plan) packs a forward pass's activations by liveness. A model's activations
//!   are its own: a family's session leases its arena from the governor, because captured graphs
//!   bake the addresses of their buffers.
//! - **Models.** A family implements [`Model`] and [`ModelBuilder`]; [`ModelRegistry`] loads it
//!   (hash-verified, budget-checked, warmed), runs it on its own thread behind a [`gpu_sched`]
//!   batcher, applies the out-of-memory rule, and unloads it by draining.
//! - **Kernels' host side.** [`PlanStore`] keeps one cuBLASLt algorithm per product, persisted per
//!   card and library version; [`GraphCache`] and [`CapturedGraph`] replay a captured pass per
//!   shape.
//!
//! Every call into NVML or the CUDA driver sits behind a trait ([`VramProbe`], [`NvmlSource`],
//! [`DeviceBackend`]), so the logic is tested on the fakes of the `fake` module
//! and no test touches a card.

#![deny(unsafe_code)]

pub mod caps;
pub mod card;
pub mod checkpoint;
#[expect(
    unsafe_code,
    reason = "pinned allocation and asynchronous copies are driver FFI"
)]
mod cuda;
pub mod device;
mod error;
pub mod gated;
pub mod governor;
pub mod graphs;
pub mod manifest;
pub mod model;
pub mod nvml;
pub mod parallel;
pub mod planner;
pub mod plans;
pub mod registry;
pub mod residency;
pub mod runner;
pub mod select;
pub mod staging;
pub mod tune;
mod unit;
pub mod weights;

pub mod fake;

pub use caps::ClassCap;
pub use card::{CardRef, CudaCard, CudaIdentity, NvmlCard, PciAddress, VerifiedCard};
pub use cuda::{CudaDevice, CudaPinned, DriverIdentity};
pub use device::{CopySpan, CopyToken, DeviceBackend, Direction};
pub use error::GpuError;
pub use governor::{
    EvictingGovernor, ExternalLease, Lease, LeaseInfo, LeaseKind, MemoryProbe, ModelId, NoEvents,
    Overrun, RuntimeEvents, VramBudget, VramError, VramProbe, VramSnapshot,
};
pub use graphs::{CapturedGraph, GraphCache, GraphError};
pub use model::{
    Fault, Finish, Job, JobError, Launched, LoadContext, LoadError, Model, ModelBuilder,
};
pub use nvml::{
    GpuIdentity, GpuMetricsSink, GpuSample, NvmlLib, NvmlSampler, NvmlSource, SamplerHandle,
};
pub use planner::{ALIGNMENT, CONTEXT_MEMORY_ALIGNMENT, MemoryPlan, PlanError, TensorLife};
pub use plans::{PlanStore, PlanStoreError};
pub use registry::{ModelHandle, ModelRegistry, RegistryError, RuntimeSettings, Unload};
pub use residency::ModelStatus;
pub use runner::{Executor, MAX_IN_FLIGHT, ModelRunner, RunnerError, RunnerHandle, SubmitError};
pub use select::{DeviceSelection, SelectedDevice, VisibleDevices};
pub use staging::{Download, Mode, NoSink, PinnedBlock, PinnedPool, TransferSink, Upload};
pub use tune::{TuneEntry, TuneError, TuneKey, TuneLoad};
pub use weights::{Dtype, ResidentTensor, Sha256Digest, WeightError, WeightFile, WeightStore};
