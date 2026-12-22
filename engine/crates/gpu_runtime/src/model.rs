//! The contract between the runtime and a model family: what a model is, how it is built, and how
//! a job is answered.
//!
//! A family crate (`yolors`, `faces_rs`, `vit_rs`, `ppocr_rs`) implements [`ModelBuilder`] and
//! [`Model`]. The runtime owns everything else: the thread, the batcher, the out-of-memory rule
//! and the lifecycle. A family's session owns its activations (captured graphs bake the addresses
//! of their buffers), so it leases their bytes from the governor when it is built; it never
//! touches the registry directly.

use std::hash::Hash;
use std::sync::Arc;

use gpu_sched::Batch;

use crate::device::DeviceBackend;
use crate::governor::{ModelId, VramError};
use crate::weights::{WeightError, WeightStore};

/// Why a job got no answer from its model.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum JobError {
    /// The unit ran out of device memory twice (once at full size, once after the shrink).
    #[error("the unit ran out of device memory")]
    OutOfMemory,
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
    /// The model refuses one job of the unit (`job` is its position in the unit) and can run the
    /// others: the runtime fails that job alone with `message` and runs the unit again without it,
    /// so one caller's bad request never fails the calls batched beside it.
    #[error("{message}")]
    Refused {
        /// The refused job's position in the batch the model was given.
        job: usize,
        /// The refusal, as the caller reads it.
        message: String,
    },
}

/// What waits for a launched batch: called once, with the model and the batch it launched, it
/// waits for the card and returns one output per job, like [`Model::run`].
pub type Finish<M, J, K> = Box<
    dyn FnOnce(&mut M, &Batch<J, K>) -> Result<Vec<<J as Job>::Output>, Fault> + Send + 'static,
>;

/// What [`Model::launch`] came to.
pub enum Launched<M, J: Job, K> {
    /// The batch is already finished: one output per job.
    Done(Vec<J::Output>),
    /// The batch is queued on the card and has not been waited for.
    Queued(Finish<M, J, K>),
}

/// A model on the card, run by its runner thread.
pub trait Model<D: DeviceBackend>: Send + 'static {
    /// The job type.
    type Job: Job;
    /// The compatibility key of a batch: the input shape. Jobs with different keys never share a
    /// batch.
    type Key: Clone + Eq + Hash + Send + 'static;

    /// Run one batch and return one output per job, in order.
    ///
    /// # Errors
    ///
    /// [`Fault::OutOfMemory`] to ask for the shrink-and-retry rule; [`Fault::Refused`] to fail one
    /// job and run the rest; [`Fault::Failed`] otherwise.
    fn run(
        &mut self,
        batch: &Batch<Self::Job, Self::Key>,
    ) -> Result<Vec<<Self::Job as Job>::Output>, Fault>;

    /// Queue one batch on the card and return before its outputs are read, so the runner can
    /// queue the next batch behind it ([`Launched::Queued`]); the closure it returns waits and
    /// answers. A model whose passes are not split in two keeps this default, which runs the batch
    /// to the end ([`Launched::Done`]).
    ///
    /// A model that queues work holds, until its [`Finish`] ran, everything that work uses (its
    /// readback block above all), and lets the card's stream order keep its fixed buffers safe: at
    /// most [`crate::runner::MAX_IN_FLIGHT`] launched batches wait at once.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; [`Fault::Refused`] names a job by its place in `batch`.
    fn launch(
        &mut self,
        batch: &Batch<Self::Job, Self::Key>,
    ) -> Result<Launched<Self, Self::Job, Self::Key>, Fault>
    where
        Self: Sized,
    {
        self.run(batch).map(Launched::Done)
    }

    /// Run one throw-away batch of `batch_size` jobs, so kernels, cuBLASLt plans and graphs for
    /// that size exist before the model is ready (the `model_warmup` of `model_config.proto`).
    ///
    /// # Errors
    ///
    /// The same as [`Self::run`]; a failure refuses the load.
    fn warm_up(&mut self, batch_size: u32) -> Result<(), Fault> {
        let _ = batch_size;
        Ok(())
    }
}

/// What a builder may use while it builds a model.
pub struct LoadContext<'a, D: DeviceBackend> {
    /// The model being loaded.
    pub id: &'a ModelId,
    /// The card's weight store: load tensors through it so shared ones are resident once. The
    /// handle is shared, for a session that keeps the store to load a weight after the load (the
    /// OCR networks lower a shape when its first image arrives).
    pub weights: &'a Arc<WeightStore<D>>,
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
    /// The governor refused a lease.
    #[error(transparent)]
    Vram(#[from] VramError),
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

    /// Read the weights through `ctx.weights` and build the model.
    ///
    /// # Errors
    ///
    /// Any [`LoadError`]; nothing stays allocated.
    fn build(&self, ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError>;
}
