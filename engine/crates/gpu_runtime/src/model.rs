//! The contract between the runtime and a model family: what a model is, how it is built, and how
//! a job is answered.
//!
//! A family crate (`yolors`, `faces_rs`, `vit_rs`, `ppocr_rs`) implements [`ModelBuilder`] and
//! [`Model`]. The runtime owns everything else: the thread, the batcher, the scratch slot, the
//! out-of-memory rule and the lifecycle. A family never touches the governor, the arena or the
//! registry directly.

use std::hash::Hash;
use std::sync::Arc;

use gpu_sched::Batch;

use crate::arena::{ArenaError, ScratchSlot};
use crate::device::DeviceBackend;
use crate::governor::{ModelId, VramError};
use crate::planner::PlanError;
use crate::weights::{WeightError, WeightStore};

/// Why a job got no answer from its model.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum JobError {
    /// The unit ran out of device memory twice (once at full size, once after the shrink).
    #[error("the unit ran out of device memory")]
    OutOfMemory,
    /// Every scratch slot stayed busy for the whole wait; retry later.
    #[error("no scratch slot came free in time")]
    ScratchBusy,
    /// The caller's deadline passed while the job was queued.
    #[error("the job's deadline passed before it ran")]
    Expired,
    /// The model failed the unit.
    #[error("{0}")]
    Failed(String),
    /// The model panicked on the unit.
    #[error("the model panicked")]
    Panicked,
}

/// One unit of work, and how it is answered. The item owns its reply channel; the runtime calls
/// [`Job::finish`] exactly once per job it dequeued.
pub trait Job: Send + 'static {
    /// What the model produces for one job.
    type Output: Send + 'static;

    /// Deliver the answer to whoever is waiting.
    fn finish(self, result: Result<Self::Output, JobError>);
}

/// How a model's run failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Fault {
    /// An allocation or launch ran out of device memory: the runtime shrinks the unit size and
    /// retries once.
    #[error("out of device memory")]
    OutOfMemory,
    /// Anything else; the unit's jobs fail with this message.
    #[error("{0}")]
    Failed(String),
}

/// A model on the card, run by its runner thread.
pub trait Model<D: DeviceBackend>: Send + 'static {
    /// The job type.
    type Job: Job;
    /// The compatibility key of a batch: the input shape. Jobs with different keys never share a
    /// batch.
    type Key: Clone + Eq + Hash + Send + 'static;

    /// Run one batch inside `scratch` and return one output per job, in order.
    ///
    /// # Errors
    ///
    /// [`Fault::OutOfMemory`] to ask for the shrink-and-retry rule; [`Fault::Failed`] otherwise.
    fn run(
        &mut self,
        scratch: &mut ScratchSlot<D>,
        batch: &Batch<Self::Job, Self::Key>,
    ) -> Result<Vec<<Self::Job as Job>::Output>, Fault>;

    /// Run one throw-away batch of `batch_size` jobs, so kernels, cuBLASLt plans and graphs for
    /// that size exist before the model is ready. Triton's `model_warmup`.
    ///
    /// # Errors
    ///
    /// The same as [`Self::run`]; a failure refuses the load.
    fn warm_up(&mut self, scratch: &mut ScratchSlot<D>, batch_size: u32) -> Result<(), Fault> {
        let _ = (scratch, batch_size);
        Ok(())
    }
}

/// What a builder may use while it builds a model.
pub struct LoadContext<'a, D: DeviceBackend> {
    /// The model being loaded.
    pub id: &'a ModelId,
    /// The card's weight store: load tensors through it so shared ones are resident once.
    pub weights: &'a WeightStore<D>,
    /// The card.
    pub device: &'a Arc<D>,
}

/// Why a model did not load.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// A tensor was refused: hash, budget or card.
    #[error(transparent)]
    Weights(#[from] WeightError),
    /// The scratch arena could not take the planned size.
    #[error(transparent)]
    Arena(#[from] ArenaError),
    /// The governor refused a lease.
    #[error(transparent)]
    Vram(#[from] VramError),
    /// The memory plan is invalid.
    #[error(transparent)]
    Plan(#[from] PlanError),
    /// The warm-up batch failed.
    #[error("warm-up of a {batch_size}-job batch failed: {fault}")]
    WarmUp {
        /// The batch size.
        batch_size: u32,
        /// What failed.
        fault: Fault,
    },
    /// The model's own loading failed.
    #[error("{0}")]
    Failed(String),
}

/// Builds a model on a card: the family's part of a load.
pub trait ModelBuilder<D: DeviceBackend>: Send + Sync + 'static {
    /// The model built.
    type Model: Model<D>;

    /// Bytes of scratch a forward pass of `batch_size` jobs needs, from the family's
    /// [`crate::planner::plan`] of its activations. Called for every preferred size and the maximum, so the
    /// arena is sized exactly before any weight is read.
    ///
    /// # Errors
    ///
    /// The plan cannot be made.
    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError>;

    /// Read the weights through `ctx.weights` and build the model.
    ///
    /// # Errors
    ///
    /// Any [`LoadError`]; nothing stays allocated.
    fn build(&self, ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError>;
}
