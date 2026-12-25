//! Running batches on a model: the panic fence, the batches in flight and the out-of-memory rule.
//!
//! A batch is launched, which queues it on the card, and completed later, which waits for its
//! outputs and answers its jobs ([`Executor`]); the runner thread launches the next batch before
//! it completes the current one ([`MAX_IN_FLIGHT`] at most), and answers come in launch order.
//! A model that does not split its passes ([`Model::launch`]'s default) finishes a batch inside
//! the launch: nothing waits on the card, and with no batch ahead of it its jobs are answered
//! there, before another batch is launched.
//!
//! The rule (plan 6.3, owner-approved): a unit that runs out of device memory **shrinks the
//! model's batch-class cap once** (to half the unit's rows, at least one) and is **retried once**
//! in pieces no larger than the new cap. A piece that runs out of memory again fails only its own
//! jobs, with [`JobError::OutOfMemory`]; the other pieces, the runner and the model carry on. Later
//! batches larger than the cap are cut to it before they run, so the shrink holds for the life of
//! the process, as a size that did not fit once is not retried on a guess. The retry, and the rerun
//! after a refused job, run to their answers one piece at a time, after the other batches in
//! flight have been waited for (their outputs held until their turn to be answered).
//!
//! Sizes are rows, as the batcher's are. A job is never split (its rows are one input range), so a
//! job with more rows than the cap runs alone and, if it runs out of memory again, fails alone.

use gpu_sched::{Batch, BatchItem};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::caps::ClassCap;
use crate::device::DeviceBackend;
use crate::governor::ModelId;
use crate::model::{Fault, Finish, Job, JobError, Launched, Model};
use crate::runner::{Executor, MAX_IN_FLIGHT};

/// What one attempt at a unit came to.
enum Attempt<O> {
    Done(Vec<O>),
    Fault(Fault),
    Panicked,
}

/// What running a unit came to, and the unit without the jobs the model refused.
type Settled<J, K> = (Attempt<<J as Job>::Output>, Batch<J, K>);

/// Where a launched unit stands.
enum Stage<M, J: Job, K> {
    /// Queued on the card; the closure waits for it.
    Queued(Finish<M, J, K>),
    /// Finished, or failed to launch: the outcome waits for its turn to be answered.
    Settled(Attempt<J::Output>),
}

/// A unit launched and not yet answered.
struct Flying<M, J: Job, K> {
    unit: Batch<J, K>,
    stage: Stage<M, J, K>,
}

/// A model with the cap it runs against and the units it has in flight: the executor of its
/// runner thread.
pub(crate) struct UnitRunner<D: DeviceBackend, M: Model<D>> {
    model: M,
    cap: ClassCap,
    id: ModelId,
    flying: VecDeque<Flying<M, M::Job, M::Key>>,
    _device: PhantomData<fn() -> D>,
}

impl<D: DeviceBackend, M: Model<D>> UnitRunner<D, M> {
    pub(crate) fn new(model: M, cap: ClassCap, id: ModelId) -> Self {
        Self {
            model,
            cap,
            id,
            flying: VecDeque::new(),
            _device: PhantomData,
        }
    }

    /// Queue `unit` on the model. At most [`MAX_IN_FLIGHT`] units are in flight: when they are
    /// all here, the oldest is completed first. A unit that is finished when its launch returns is
    /// answered now if none is ahead of it: held here, its jobs would wait for the whole next
    /// batch.
    fn launch_unit(&mut self, unit: Batch<M::Job, M::Key>) {
        while self.flying.len() >= MAX_IN_FLIGHT {
            self.complete_oldest();
        }
        let ran = catch_unwind(AssertUnwindSafe(|| self.model.launch(&unit)));
        let stage = match ran {
            Ok(Ok(Launched::Queued(finish))) => Stage::Queued(finish),
            Ok(Ok(Launched::Done(outputs))) => Stage::Settled(Attempt::Done(outputs)),
            Ok(Err(fault)) => Stage::Settled(Attempt::Fault(fault)),
            Err(_) => {
                tracing::error!(model = %self.id, "a model panicked launching a unit; its jobs fail");
                Stage::Settled(Attempt::Panicked)
            }
        };
        self.flying.push_back(Flying { unit, stage });
        while self
            .flying
            .front()
            .is_some_and(|oldest| matches!(oldest.stage, Stage::Settled(_)))
        {
            self.complete_oldest();
        }
    }

    /// Wait for what `stage` queued, if it queued anything.
    fn settle(
        &mut self,
        unit: &Batch<M::Job, M::Key>,
        stage: Stage<M, M::Job, M::Key>,
    ) -> Attempt<<M::Job as Job>::Output> {
        match stage {
            Stage::Settled(attempt) => attempt,
            Stage::Queued(finish) => {
                match catch_unwind(AssertUnwindSafe(|| finish(&mut self.model, unit))) {
                    Ok(Ok(outputs)) => Attempt::Done(outputs),
                    Ok(Err(fault)) => Attempt::Fault(fault),
                    Err(_) => {
                        tracing::error!(model = %self.id, "a model panicked on a unit; its jobs fail");
                        Attempt::Panicked
                    }
                }
            }
        }
    }

    /// Wait for every unit still in flight and keep what each came to, unanswered, in its place.
    fn settle_flying(&mut self) {
        let mut all = std::mem::take(&mut self.flying);
        for flying in &mut all {
            let stage = std::mem::replace(&mut flying.stage, Stage::Settled(Attempt::Panicked));
            flying.stage = Stage::Settled(self.settle(&flying.unit, stage));
        }
        self.flying = all;
    }

    /// Answer a unit by what it came to.
    fn resolve(&mut self, unit: Batch<M::Job, M::Key>, attempt: Attempt<<M::Job as Job>::Output>) {
        match attempt {
            Attempt::Fault(Fault::OutOfMemory) => {
                self.settle_flying();
                self.in_pieces(unit);
            }
            Attempt::Fault(Fault::Refused { job, message }) => {
                self.settle_flying();
                match refuse(unit, job, message) {
                    Ok(unit) if unit.items.is_empty() => {}
                    Ok(unit) => self.run_unit(unit),
                    Err((unit, fault)) => answer(unit, Err(into_error(fault))),
                }
            }
            other => answer(unit, other.into_result()),
        }
    }

    /// Run `unit` to its answers, now: the rerun of what a refusal left.
    fn run_unit(&mut self, unit: Batch<M::Job, M::Key>) {
        let (attempt, unit) = self.attempt_unrefused(unit);
        match attempt {
            Attempt::Fault(Fault::OutOfMemory) => self.in_pieces(unit),
            other => answer(unit, other.into_result()),
        }
    }

    /// `unit` ran out of memory: shrink the cap and run it again in pieces that fit.
    fn in_pieces(&mut self, unit: Batch<M::Job, M::Key>) {
        let size = unit.rows();
        let cap = self.cap.shrink_below(size);
        tracing::warn!(model = %self.id, size, cap, "a unit ran out of device memory; retrying once in smaller pieces");
        for piece in split(unit, cap) {
            let (attempt, piece) = self.attempt_unrefused(piece);
            let result = match attempt {
                Attempt::Fault(Fault::OutOfMemory) => Err(JobError::OutOfMemory),
                other => other.into_result(),
            };
            answer(piece, result);
        }
    }

    /// Runs `unit`; each job the model refuses ([`Fault::Refused`]) is answered with its refusal
    /// alone and the unit is run again without it, so the other jobs still get their answers. The
    /// unit comes back without the refused jobs.
    fn attempt_unrefused(&mut self, mut unit: Batch<M::Job, M::Key>) -> Settled<M::Job, M::Key> {
        loop {
            let attempt = self.attempt(&unit);
            let Attempt::Fault(Fault::Refused { job, message }) = attempt else {
                return (attempt, unit);
            };
            match refuse(unit, job, message) {
                Ok(rest) if rest.items.is_empty() => return (Attempt::Done(Vec::new()), rest),
                Ok(rest) => unit = rest,
                Err((unit, fault)) => return (Attempt::Fault(fault), unit),
            }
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

impl<D: DeviceBackend, M: Model<D>> Executor<M::Job, M::Key> for UnitRunner<D, M> {
    /// Cut `batch` to the cap and launch each piece. Its jobs are answered in launch order: here
    /// when a piece is finished and none is ahead of it, else by [`Self::complete_oldest`].
    fn launch(&mut self, batch: Batch<M::Job, M::Key>) {
        let cap = self.cap.get();
        for unit in split(batch, cap) {
            self.launch_unit(unit);
        }
    }

    fn complete_oldest(&mut self) {
        let Some(Flying { unit, stage }) = self.flying.pop_front() else {
            return;
        };
        let attempt = self.settle(&unit, stage);
        self.resolve(unit, attempt);
    }

    fn in_flight(&self) -> usize {
        self.flying.len()
    }
}

/// Answer the job `job` of `unit` with the refusal `message`, alone, and give the unit back
/// without it. A refusal naming no job of the unit is the unit's failure, with the unit.
fn refuse<J: Job, K>(
    mut unit: Batch<J, K>,
    job: usize,
    message: String,
) -> Result<Batch<J, K>, (Batch<J, K>, Fault)> {
    if job >= unit.items.len() {
        let fault = Fault::Failed(format!(
            "the model refused job {job} of a unit of {}: {message}",
            unit.items.len()
        ));
        return Err((unit, fault));
    }
    let BatchItem { item, .. } = unit.items.remove(job);
    item.finish(Err(JobError::Failed(message)));
    Ok(unit)
}

impl<O> Attempt<O> {
    fn into_result(self) -> Result<Vec<O>, JobError> {
        match self {
            Self::Done(outputs) => Ok(outputs),
            Self::Fault(fault) => Err(into_error(fault)),
            Self::Panicked => Err(JobError::Panicked),
        }
    }
}

/// What a fault is to the jobs it failed.
fn into_error(fault: Fault) -> JobError {
    match fault {
        Fault::OutOfMemory => JobError::OutOfMemory,
        Fault::Failed(message) | Fault::Refused { message, .. } => JobError::Failed(message),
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
    use std::sync::{Arc, Mutex};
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
        /// A job of this many rows is refused by name.
        refuses: Option<u32>,
    }

    impl Model<FakeDevice> for Counting {
        type Job = Call;
        type Key = u32;

        fn run(&mut self, batch: &Batch<Call, u32>) -> Result<Vec<u32>, Fault> {
            let rows = batch.rows();
            self.units.push(rows);
            if let Some(at) = batch
                .items
                .iter()
                .position(|i| Some(i.rows) == self.refuses)
            {
                return Err(Fault::Refused {
                    job: at,
                    message: format!("refused a job of {} rows", batch.items[at].rows),
                });
            }
            if rows > self.oom_rows {
                return Err(Fault::OutOfMemory);
            }
            Ok(vec![rows; batch.items.len()])
        }
    }

    fn unit(oom_rows: u32) -> UnitRunner<FakeDevice, Counting> {
        UnitRunner::new(
            Counting {
                oom_rows,
                units: Vec::new(),
                refuses: None,
            },
            ClassCap::default(),
            ModelId::new("m"),
        )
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

    #[test]
    fn a_batch_finished_inside_its_launch_is_answered_before_the_next_launch_begins() {
        /// Notes at each run whether the first batch's job already has its answer.
        struct Watching {
            first: Receiver<Result<u32, JobError>>,
            answered: Vec<bool>,
        }
        impl Model<FakeDevice> for Watching {
            type Job = Call;
            type Key = u32;
            fn run(&mut self, batch: &Batch<Call, u32>) -> Result<Vec<u32>, Fault> {
                self.answered.push(self.first.try_recv().is_ok());
                Ok(vec![batch.rows(); batch.items.len()])
            }
        }
        let (first, mut first_replies) = batch(&[1]);
        let (second, second_replies) = batch(&[2]);
        let model = Watching {
            first: first_replies.remove(0),
            answered: Vec::new(),
        };
        let mut u = UnitRunner::new(model, ClassCap::default(), ModelId::new("m"));
        u.launch(first);
        assert_eq!(u.in_flight(), 0, "a finished batch is not held");
        u.launch(second);
        assert_eq!(u.model.answered, [false, true]);
        assert_eq!(answers(&second_replies), [Ok(2)]);
    }

    #[test]
    fn out_of_memory_inside_a_launch_is_retried_and_answered_by_that_launch() {
        let mut u = unit(4);
        let (b, replies) = batch(&[3, 3]);
        u.launch(b);
        assert_eq!(u.in_flight(), 0);
        assert_eq!(u.model.units, [6, 3, 3]);
        assert_eq!(answers(&replies), [3, 3].map(Ok));
    }

    /// Launch `batch` and complete everything in flight, as the runner thread does when nothing
    /// else is due.
    fn run_to_answers<M: Model<FakeDevice>>(
        u: &mut UnitRunner<FakeDevice, M>,
        batch: Batch<M::Job, M::Key>,
    ) {
        u.launch(batch);
        while u.in_flight() > 0 {
            u.complete_oldest();
        }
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
        run_to_answers(&mut u, b);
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
        run_to_answers(&mut u, b);
        assert_eq!(u.model.units, [1, 5, 1]);
        assert_eq!(answers(&replies), [1, 5, 1].map(Ok));
    }

    #[test]
    fn out_of_memory_halves_the_rows_and_retries_in_pieces_of_that_size() {
        let mut u = unit(4);
        let (b, replies) = batch(&[3, 3]);
        run_to_answers(&mut u, b);
        // six rows ran out of memory; the cap is now three rows, and each job is one piece
        assert_eq!(u.model.units, [6, 3, 3]);
        assert_eq!(u.cap.get(), 3);
        assert_eq!(answers(&replies), [3, 3].map(Ok));
    }

    #[test]
    fn a_piece_that_runs_out_of_memory_again_fails_only_its_own_jobs() {
        let mut u = unit(2);
        let (b, replies) = batch(&[1, 1, 3, 1]);
        run_to_answers(&mut u, b);
        // six rows fail, cap 3; pieces [1, 1] (2 rows) run, [3] (3 rows) fails again, [1] runs
        assert_eq!(u.model.units, [6, 2, 3, 1]);
        assert_eq!(
            answers(&replies),
            vec![Ok(2), Ok(2), Err(JobError::OutOfMemory), Ok(1)]
        );
    }

    #[test]
    fn a_refused_job_fails_alone_and_the_others_run_again_without_it() {
        let mut u = unit(u32::MAX);
        u.model.refuses = Some(7);
        let (b, replies) = batch(&[1, 7, 2, 7]);
        run_to_answers(&mut u, b);
        assert_eq!(
            u.model.units,
            [17, 10, 3],
            "each refusal is a run without that job"
        );
        assert_eq!(
            answers(&replies),
            [
                Ok(3),
                Err(JobError::Failed("refused a job of 7 rows".to_owned())),
                Ok(3),
                Err(JobError::Failed("refused a job of 7 rows".to_owned())),
            ]
        );
    }

    #[test]
    fn a_unit_whose_every_job_is_refused_runs_nothing_more_and_answers_each() {
        let mut u = unit(u32::MAX);
        u.model.refuses = Some(7);
        let (b, replies) = batch(&[7, 7]);
        run_to_answers(&mut u, b);
        assert_eq!(u.model.units, [14, 7]);
        assert!(
            answers(&replies)
                .iter()
                .all(|a| matches!(a, Err(JobError::Failed(_))))
        );
    }

    #[test]
    fn a_refusal_naming_a_job_outside_the_unit_fails_the_unit() {
        struct Wrong;
        impl Model<FakeDevice> for Wrong {
            type Job = Call;
            type Key = u32;
            fn run(&mut self, _batch: &Batch<Call, u32>) -> Result<Vec<u32>, Fault> {
                Err(Fault::Refused {
                    job: 5,
                    message: "nobody".to_owned(),
                })
            }
        }
        let mut u = UnitRunner::new(Wrong, ClassCap::default(), ModelId::new("m"));
        let (b, replies) = batch(&[1, 1]);
        run_to_answers(&mut u, b);
        for answer in answers(&replies) {
            assert!(matches!(answer, Err(JobError::Failed(m)) if m.contains("job 5")));
        }
    }

    /// A model with a fake stream: a launch logs `launch <rows>` and queues work whose wait logs
    /// `wait <rows>`; a unit's rows name it. What goes wrong is set by rows.
    struct Staged {
        log: Arc<Mutex<Vec<String>>>,
        /// A unit of exactly this many rows fails when it is waited for.
        fails_waiting: Option<u32>,
        /// A unit of exactly this many rows panics when it is waited for.
        panics_waiting: Option<u32>,
        /// A unit of more rows than this runs out of memory, waiting or running.
        oom_rows: u32,
        /// A unit of exactly this many rows is refused by its last job when it is waited for.
        refuses_waiting: Option<u32>,
        /// A unit of exactly this many rows fails to launch.
        fails_launching: Option<u32>,
    }

    impl Staged {
        fn new(log: &Arc<Mutex<Vec<String>>>) -> Self {
            Self {
                log: Arc::clone(log),
                fails_waiting: None,
                panics_waiting: None,
                oom_rows: u32::MAX,
                refuses_waiting: None,
                fails_launching: None,
            }
        }

        fn note(&self, line: String) {
            self.log.lock().unwrap().push(line);
        }
    }

    impl Model<FakeDevice> for Staged {
        type Job = Call;
        type Key = u32;

        fn run(&mut self, batch: &Batch<Call, u32>) -> Result<Vec<u32>, Fault> {
            let rows = batch.rows();
            self.note(format!("run {rows}"));
            if rows > self.oom_rows {
                return Err(Fault::OutOfMemory);
            }
            Ok(vec![rows; batch.items.len()])
        }

        fn launch(&mut self, batch: &Batch<Call, u32>) -> Result<Launched<Self, Call, u32>, Fault> {
            let rows = batch.rows();
            self.note(format!("launch {rows}"));
            if self.fails_launching == Some(rows) {
                return Err(Fault::Failed("the launch failed".to_owned()));
            }
            Ok(Launched::Queued(Box::new(move |m: &mut Self, batch| {
                m.note(format!("wait {rows}"));
                assert!(
                    m.panics_waiting != Some(rows),
                    "planted panic while waiting"
                );
                if m.fails_waiting == Some(rows) {
                    return Err(Fault::Failed("the wait failed".to_owned()));
                }
                if rows > m.oom_rows {
                    return Err(Fault::OutOfMemory);
                }
                if m.refuses_waiting == Some(rows) {
                    return Err(Fault::Refused {
                        job: batch.items.len() - 1,
                        message: "the last job is refused".to_owned(),
                    });
                }
                Ok(vec![rows; batch.items.len()])
            })))
        }
    }

    fn staged(
        configure: impl FnOnce(&mut Staged),
    ) -> (UnitRunner<FakeDevice, Staged>, Arc<Mutex<Vec<String>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut model = Staged::new(&log);
        configure(&mut model);
        let u = UnitRunner::new(model, ClassCap::default(), ModelId::new("m"));
        (u, log)
    }

    fn log_of(log: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
        log.lock().unwrap().clone()
    }

    fn unanswered(replies: &Replies) -> bool {
        replies.iter().all(|r| r.try_recv().is_err())
    }

    #[test]
    fn a_batch_is_queued_on_the_card_and_answered_only_when_it_is_completed() {
        let (mut u, log) = staged(|_| {});
        let (first, first_replies) = batch(&[1]);
        let (second, second_replies) = batch(&[2]);
        u.launch(first);
        u.launch(second);
        assert_eq!(
            log_of(&log),
            ["launch 1", "launch 2"],
            "both queued, none waited for"
        );
        assert_eq!(u.in_flight(), 2);
        assert!(unanswered(&first_replies) && unanswered(&second_replies));
        u.complete_oldest();
        assert_eq!(answers(&first_replies), [Ok(1)]);
        assert!(unanswered(&second_replies), "the second waits for its turn");
        u.complete_oldest();
        assert_eq!(answers(&second_replies), [Ok(2)]);
        assert_eq!(log_of(&log), ["launch 1", "launch 2", "wait 1", "wait 2"]);
        assert_eq!(u.in_flight(), 0);
    }

    #[test]
    fn a_third_batch_finds_the_oldest_completed_so_two_stay_in_flight() {
        let (mut u, log) = staged(|_| {});
        let (a, a_replies) = batch(&[1]);
        let (b, _b_replies) = batch(&[2]);
        let (c, _c_replies) = batch(&[3]);
        u.launch(a);
        u.launch(b);
        u.launch(c);
        assert_eq!(
            log_of(&log),
            ["launch 1", "launch 2", "wait 1", "launch 3"],
            "the card never holds more than {MAX_IN_FLIGHT} launched batches"
        );
        assert_eq!(u.in_flight(), MAX_IN_FLIGHT);
        assert_eq!(answers(&a_replies), [Ok(1)]);
    }

    #[test]
    fn a_batch_that_fails_when_waited_for_answers_its_own_jobs_and_leaves_the_next_correct() {
        let (mut u, _log) = staged(|m| m.fails_waiting = Some(1));
        let (a, a_replies) = batch(&[1]);
        let (b, b_replies) = batch(&[2]);
        u.launch(a);
        u.launch(b);
        u.complete_oldest();
        assert_eq!(
            answers(&a_replies),
            [Err(JobError::Failed("the wait failed".to_owned()))]
        );
        u.complete_oldest();
        assert_eq!(answers(&b_replies), [Ok(2)]);
    }

    #[test]
    fn a_batch_that_panics_when_waited_for_fails_alone() {
        let (mut u, _log) = staged(|m| m.panics_waiting = Some(1));
        let (a, a_replies) = batch(&[1]);
        let (b, b_replies) = batch(&[2]);
        u.launch(a);
        u.launch(b);
        u.complete_oldest();
        assert_eq!(answers(&a_replies), [Err(JobError::Panicked)]);
        u.complete_oldest();
        assert_eq!(answers(&b_replies), [Ok(2)]);
    }

    #[test]
    fn a_batch_that_failed_to_launch_is_answered_in_its_turn_not_before_the_batch_ahead() {
        let (mut u, _log) = staged(|m| m.fails_launching = Some(2));
        let (a, a_replies) = batch(&[1]);
        let (b, b_replies) = batch(&[2]);
        let (c, c_replies) = batch(&[3]);
        u.launch(a);
        u.launch(b);
        assert!(
            unanswered(&b_replies),
            "it waits behind the batch ahead of it"
        );
        u.complete_oldest();
        assert_eq!(answers(&a_replies), [Ok(1)]);
        u.complete_oldest();
        assert_eq!(
            answers(&b_replies),
            [Err(JobError::Failed("the launch failed".to_owned()))]
        );
        u.launch(c);
        u.complete_oldest();
        assert_eq!(answers(&c_replies), [Ok(3)], "the model carries on");
    }

    #[test]
    fn out_of_memory_when_waited_for_retries_in_pieces_after_the_batches_behind_it_are_waited_for()
    {
        let (mut u, log) = staged(|m| m.oom_rows = 4);
        let (a, a_replies) = batch(&[3, 3]);
        let (b, b_replies) = batch(&[1]);
        u.launch(a);
        u.launch(b);
        u.complete_oldest();
        // the 6-row batch ran out of memory; the batch behind it was waited for before the
        // retry, and still waits for its turn to be answered
        assert_eq!(
            log_of(&log),
            ["launch 6", "launch 1", "wait 6", "wait 1", "run 3", "run 3"]
        );
        assert_eq!(u.cap.get(), 3);
        assert_eq!(answers(&a_replies), [3, 3].map(Ok));
        assert!(unanswered(&b_replies));
        u.complete_oldest();
        assert_eq!(answers(&b_replies), [Ok(1)]);
        assert_eq!(u.in_flight(), 0);
    }

    #[test]
    fn a_refusal_found_when_waited_for_fails_that_job_and_runs_the_others_again() {
        let (mut u, log) = staged(|m| m.refuses_waiting = Some(3));
        let (a, a_replies) = batch(&[1, 2]);
        u.launch(a);
        u.complete_oldest();
        assert_eq!(
            answers(&a_replies),
            [
                Ok(1),
                Err(JobError::Failed("the last job is refused".to_owned()))
            ]
        );
        assert_eq!(log_of(&log), ["launch 3", "wait 3", "run 1"]);
    }

    #[test]
    fn completing_with_nothing_in_flight_does_nothing() {
        let (mut u, log) = staged(|_| {});
        u.complete_oldest();
        assert!(log_of(&log).is_empty());
    }
}
