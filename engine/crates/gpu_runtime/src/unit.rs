//! Running one batch on a model: the scratch slot, the panic fence and the out-of-memory rule.
//!
//! The rule (plan 6.3, owner-approved): a unit that runs out of device memory **shrinks the
//! model's batch-class cap once** (to half the unit, at least one job) and is **retried once** in
//! pieces no larger than the new cap. A piece that runs out of memory again fails only its own
//! jobs, with [`JobError::OutOfMemory`]; the other pieces, the runner and the model carry on. Later
//! batches larger than the cap are cut to it before they run, so the shrink holds for the life of
//! the process, as a size that did not fit once is not retried on a guess.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

use gpu_sched::{Batch, BatchItem};

use crate::arena::{ArenaError, ScratchArena};
use crate::caps::ClassCap;
use crate::device::DeviceBackend;
use crate::governor::ModelId;
use crate::model::{Fault, Job, JobError, Model};

/// What one attempt at a unit came to.
enum Attempt<O> {
    Done(Vec<O>),
    Fault(Fault),
    ScratchBusy,
    Panicked,
}

/// A model with the arena and cap it runs against: the executor of its runner thread.
pub(crate) struct UnitRunner<D: DeviceBackend, M: Model<D>> {
    pub(crate) model: M,
    pub(crate) arena: ScratchArena<D>,
    pub(crate) cap: ClassCap,
    pub(crate) slot_wait: Duration,
    pub(crate) id: ModelId,
}

impl<D: DeviceBackend, M: Model<D>> UnitRunner<D, M> {
    /// Run `batch`, cut to the cap, and answer every job.
    pub(crate) fn run_batch(&mut self, batch: Batch<M::Job, M::Key>) {
        let cap = self.cap.get();
        for unit in split(batch, cap) {
            self.run_unit(unit);
        }
    }

    fn run_unit(&mut self, unit: Batch<M::Job, M::Key>) {
        let size = u32::try_from(unit.items.len()).unwrap_or(u32::MAX);
        match self.attempt(&unit) {
            Attempt::Fault(Fault::OutOfMemory) => {
                let cap = self.cap.shrink_below(size);
                tracing::warn!(model = %self.id, size, cap, "a unit ran out of device memory; retrying once in smaller pieces");
                for piece in split(unit, cap) {
                    let result = match self.attempt(&piece) {
                        Attempt::Fault(Fault::OutOfMemory) => Err(JobError::OutOfMemory),
                        other => other.into_result(),
                    };
                    answer(piece, result);
                }
            }
            other => answer(unit, other.into_result()),
        }
    }

    fn attempt(&mut self, unit: &Batch<M::Job, M::Key>) -> Attempt<<M::Job as Job>::Output> {
        let mut slot = match self.arena.acquire(self.slot_wait) {
            Ok(slot) => slot,
            Err(ArenaError::Busy { .. }) => return Attempt::ScratchBusy,
            Err(e) => return Attempt::Fault(Fault::Failed(e.to_string())),
        };
        let ran = catch_unwind(AssertUnwindSafe(|| self.model.run(&mut slot, unit)));
        match ran {
            Ok(Ok(outputs)) => Attempt::Done(outputs),
            Ok(Err(fault)) => Attempt::Fault(fault),
            Err(_) => {
                tracing::error!(model = %self.id, "a model panicked on a unit; its jobs fail");
                Attempt::Panicked
            }
        }
    }

    /// Run one warm-up batch of `batch_size` jobs.
    pub(crate) fn warm_up(&mut self, batch_size: u32) -> Result<(), Fault> {
        let mut slot = self
            .arena
            .acquire(self.slot_wait)
            .map_err(|e| Fault::Failed(e.to_string()))?;
        self.model.warm_up(&mut slot, batch_size)
    }
}

impl<O> Attempt<O> {
    fn into_result(self) -> Result<Vec<O>, JobError> {
        match self {
            Self::Done(outputs) => Ok(outputs),
            Self::Fault(Fault::OutOfMemory) => Err(JobError::OutOfMemory),
            Self::Fault(Fault::Failed(message)) => Err(JobError::Failed(message)),
            Self::ScratchBusy => Err(JobError::ScratchBusy),
            Self::Panicked => Err(JobError::Panicked),
        }
    }
}

/// Cut `batch` into units of at most `cap` jobs, keeping the order.
fn split<J, K: Clone>(batch: Batch<J, K>, cap: u32) -> Vec<Batch<J, K>> {
    let cap = usize::try_from(cap).unwrap_or(usize::MAX).max(1);
    if batch.items.len() <= cap {
        return vec![batch];
    }
    let Batch { key, mut items } = batch;
    let mut units = Vec::with_capacity(items.len().div_ceil(cap));
    while items.len() > cap {
        let rest = items.split_off(cap);
        units.push(Batch {
            key: key.clone(),
            items: std::mem::replace(&mut items, rest),
        });
    }
    units.push(Batch { key, items });
    units
}

/// Deliver a unit's result: one output per job, or the same error to each.
fn answer<J: Job, K>(unit: Batch<J, K>, result: Result<Vec<J::Output>, JobError>) {
    let jobs = unit.items;
    match result {
        Ok(outputs) if outputs.len() == jobs.len() => {
            for (BatchItem { item, .. }, output) in jobs.into_iter().zip(outputs) {
                item.finish(Ok(output));
            }
        }
        Ok(outputs) => {
            let error = JobError::Failed(format!(
                "the model returned {} outputs for {} jobs",
                outputs.len(),
                jobs.len()
            ));
            for BatchItem { item, .. } in jobs {
                item.finish(Err(error.clone()));
            }
        }
        Err(error) => {
            for BatchItem { item, .. } in jobs {
                item.finish(Err(error.clone()));
            }
        }
    }
}
