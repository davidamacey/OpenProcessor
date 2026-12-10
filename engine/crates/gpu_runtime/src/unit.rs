//! Running one batch on a model: the panic fence and the out-of-memory rule.
//!
//! The rule (plan 6.3, owner-approved): a unit that runs out of device memory **shrinks the
//! model's batch-class cap once** (to half the unit's rows, at least one) and is **retried once**
//! in pieces no larger than the new cap. A piece that runs out of memory again fails only its own
//! jobs, with [`JobError::OutOfMemory`]; the other pieces, the runner and the model carry on. Later
//! batches larger than the cap are cut to it before they run, so the shrink holds for the life of
//! the process, as a size that did not fit once is not retried on a guess.
//!
//! Sizes are rows, as the batcher's are. A job is never split (its rows are one input range), so a
//! job with more rows than the cap runs alone and, if it runs out of memory again, fails alone.

use gpu_sched::{Batch, BatchItem};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::caps::ClassCap;
use crate::device::DeviceBackend;
use crate::governor::ModelId;
use crate::model::{Fault, Job, JobError, Model};

/// What one attempt at a unit came to.
enum Attempt<O> {
    Done(Vec<O>),
    Fault(Fault),
    Panicked,
}

/// A model with the cap it runs against: the executor of its runner thread.
pub(crate) struct UnitRunner<D: DeviceBackend, M: Model<D>> {
    pub(crate) model: M,
    pub(crate) cap: ClassCap,
    pub(crate) id: ModelId,
    pub(crate) _device: PhantomData<fn() -> D>,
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
        let size = unit.rows();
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
        let ran = catch_unwind(AssertUnwindSafe(|| self.model.run(unit)));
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
        self.model.warm_up(batch_size)
    }
}

impl<O> Attempt<O> {
    fn into_result(self) -> Result<Vec<O>, JobError> {
        match self {
            Self::Done(outputs) => Ok(outputs),
            Self::Fault(Fault::OutOfMemory) => Err(JobError::OutOfMemory),
            Self::Fault(Fault::Failed(message)) => Err(JobError::Failed(message)),
            Self::Panicked => Err(JobError::Panicked),
        }
    }
}

/// Cut `batch` into units of at most `cap` rows, keeping the order; a unit holds at least one job.
fn split<J, K: Clone>(batch: Batch<J, K>, cap: u32) -> Vec<Batch<J, K>> {
    let cap = cap.max(1);
    if batch.rows() <= cap {
        return vec![batch];
    }
    let Batch { key, items } = batch;
    let mut units = Vec::new();
    let (mut held, mut group) = (0_u32, Vec::new());
    for item in items {
        if !group.is_empty() && held.saturating_add(item.rows) > cap {
            units.push(Batch {
                key: key.clone(),
                items: std::mem::take(&mut group),
            });
            held = 0;
        }
        held = held.saturating_add(item.rows);
        group.push(item);
    }
    if !group.is_empty() {
        units.push(Batch { key, items: group });
    }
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

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::Duration;

    use gpu_sched::Class;

    use super::*;
    use crate::fake::FakeDevice;

    struct Call {
        reply: Sender<Result<u32, JobError>>,
    }

    impl Job for Call {
        type Output = u32;

        fn finish(self, result: Result<u32, JobError>) {
            let _ = self.reply.send(result);
        }
    }

    /// Answers each job with the rows of the unit it ran in; runs out of memory above `oom_rows`.
    struct Counting {
        oom_rows: u32,
        units: Vec<u32>,
    }

    impl Model<FakeDevice> for Counting {
        type Job = Call;
        type Key = u32;

        fn run(&mut self, batch: &Batch<Call, u32>) -> Result<Vec<u32>, Fault> {
            let rows = batch.rows();
            self.units.push(rows);
            if rows > self.oom_rows {
                return Err(Fault::OutOfMemory);
            }
            Ok(vec![rows; batch.items.len()])
        }
    }

    fn unit(oom_rows: u32) -> UnitRunner<FakeDevice, Counting> {
        UnitRunner {
            model: Counting {
                oom_rows,
                units: Vec::new(),
            },
            cap: ClassCap::default(),
            id: ModelId::new("m"),
            _device: PhantomData,
        }
    }

    type Replies = Vec<Receiver<Result<u32, JobError>>>;

    fn batch(rows: &[u32]) -> (Batch<Call, u32>, Replies) {
        let mut replies = Vec::new();
        let items = rows
            .iter()
            .map(|&rows| {
                let (reply, rx) = mpsc::channel();
                replies.push(rx);
                BatchItem {
                    item: Call { reply },
                    rows,
                    class: Class::Ingest,
                    queued: Duration::ZERO,
                }
            })
            .collect();
        (Batch { key: 0, items }, replies)
    }

    fn answers(replies: &Replies) -> Vec<Result<u32, JobError>> {
        replies
            .iter()
            .map(|r| r.recv().unwrap_or(Err(JobError::Panicked)))
            .collect()
    }

    #[test]
    fn a_batch_over_the_cap_is_cut_by_rows_without_splitting_a_job() {
        let mut u = unit(u32::MAX);
        let _ = u.cap.shrink_below(10); // cap 5
        let (b, replies) = batch(&[3, 3, 1, 4, 2]);
        u.run_batch(b);
        assert_eq!(u.model.units, [3, 4, 4, 2]);
        assert_eq!(
            answers(&replies),
            [3, 4, 4, 4, 2].map(Ok),
            "each job is answered by the unit that held it, in order"
        );
    }

    #[test]
    fn a_job_with_more_rows_than_the_cap_runs_alone() {
        let mut u = unit(u32::MAX);
        let _ = u.cap.shrink_below(4); // cap 2
        let (b, replies) = batch(&[1, 5, 1]);
        u.run_batch(b);
        assert_eq!(u.model.units, [1, 5, 1]);
        assert_eq!(answers(&replies), [1, 5, 1].map(Ok));
    }

    #[test]
    fn out_of_memory_halves_the_rows_and_retries_in_pieces_of_that_size() {
        let mut u = unit(4);
        let (b, replies) = batch(&[3, 3]);
        u.run_batch(b);
        // six rows ran out of memory; the cap is now three rows, and each job is one piece
        assert_eq!(u.model.units, [6, 3, 3]);
        assert_eq!(u.cap.get(), 3);
        assert_eq!(answers(&replies), [3, 3].map(Ok));
    }

    #[test]
    fn a_piece_that_runs_out_of_memory_again_fails_only_its_own_jobs() {
        let mut u = unit(2);
        let (b, replies) = batch(&[1, 1, 3, 1]);
        u.run_batch(b);
        // six rows fail, cap 3; pieces [1, 1] (2 rows) run, [3] (3 rows) fails again, [1] runs
        assert_eq!(u.model.units, [6, 2, 3, 1]);
        assert_eq!(
            answers(&replies),
            vec![Ok(2), Ok(2), Err(JobError::OutOfMemory), Ok(1)]
        );
    }
}
