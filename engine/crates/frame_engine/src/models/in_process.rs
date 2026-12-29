//! The in-process filling of [`ModelCalls`]: a call becomes a job on a model of the
//! [`gpu_runtime::ModelRegistry`], and its answer comes back as the same [`OutputTensor`]s the
//! model server's does (plan section 6.1: no branch code changes).
//!
//! * **Bounded everywhere.** The queue is the batcher's (a full class answers
//!   [`CallError::Overload`] with a retry hint at once). A queued call waits until the request's
//!   deadline at most; the per-call timeout is counted from the moment its batch starts to run
//!   ([`InferJob::start`]), and never past that deadline. So a busy queue alone does not fail a call
//!   whose request still has time, and a pass that hangs is still given up on after the timeout.
//! * **Rows.** A call adds the batch dimension of its first input to a batch (the rule of
//!   <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md>). A call with more rows than the
//!   model's `max_batch` can never run: it is refused at once as `InvalidArgument`.
//! * **Whose turn.** A call's [`CallTurn`] names its owner (the batcher's round-robin key) and its class
//!   (whom it goes ahead of), and may shorten its wait for company: a video's frame has nothing to gain from the model's delay,
//!   a photo takes the model's configuration.
//! * **Input slots.** A job carries the device range of the region slice the writer filled, and
//!   the model reads it in place. That range is the caller's: it is never given back while the job
//!   could still read it. A future dropped with its job queued removes the job. A call over a
//!   writer's [`Handoff`] (the photo and video paths) then returns at once even with its job
//!   running: the slot goes back to the arena only behind the hand-off's gate, which stays shut
//!   while the job lives and while its queued read runs, so nothing waits on the host. A call with
//!   no hand-off has no such gate, and its dropped future waits, for at most [`DRAIN_BOUND`], for
//!   the unit to finish: the one blocking wait left in the path, which replaces handing a freed
//!   slice to a writer under a running kernel.
//! * **Event hand-off.** [`InProcess::infer_with`] takes the writer's [`Handoff`]: the model's stream
//!   waits for the kernels that filled its input on the device (`cuStreamWaitEvent`) instead of
//!   the host waiting for them before it asks, and the model leaves the event of its read for the
//!   writer to gate the slot's reuse on. The slot goes back to the arena only once the writer's own
//!   event and the model's read (when it queued one) are complete and no job over the hand-off is
//!   alive ([`Handoff::slot_gate`]): so whatever way a call ends, the prep stream's memset and
//!   resample are never still writing a slot another request has leased.

use std::future::Future;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use gpu_frame::model_calls::call_timeout;
use gpu_frame::{
    CallError, CallSuppression, CallTurn, InferCall, ModelCalls, OutputTensor, TurnClass,
};
use gpu_runtime::{
    EvictingGovernor, JobError, ModelHandle, ModelId, ModelRegistry, RegistryError, SubmitError,
    VramSnapshot, WeightStore,
};
use gpu_sched::{Class, FairnessKey, Submission};
use tokio::sync::oneshot;
use tokio::time::Instant;

use super::floors::DetectorFloors;
use super::job::{Flight, Handoff, InferJob, InputSpan, Outputs, ShapeKey, rows};
use super::metrics::{ByModel, ModelMetrics};

/// The longest a dropped call waits for a running unit that still reads its input.
pub const DRAIN_BOUND: Duration = Duration::from_secs(5);

/// What a call carries besides its model, its deadline and its place in the queue.
pub(crate) struct CallBody {
    /// The input tensors as device ranges.
    pub inputs: Vec<InputSpan>,
    /// The outputs to give, in this order.
    pub outputs: Vec<String>,
    /// The writer's hand-off, when the writer's kernels may still be running.
    pub ready: Option<Arc<Handoff>>,
    /// What the call asks a detector's suppression to use.
    pub suppression: CallSuppression,
}

impl CallBody {
    /// A call that asks the model for nothing of its own.
    #[cfg(test)]
    pub(crate) fn of(
        inputs: Vec<InputSpan>,
        outputs: Vec<String>,
        ready: Option<Arc<Handoff>>,
    ) -> Self {
        Self {
            inputs,
            outputs,
            ready,
            suppression: CallSuppression::NONE,
        }
    }
}

/// Where a call's queue entry stands in the scheduler: who is waiting and whose turn it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Queueing {
    /// The batcher's class.
    pub class: Class,
    /// The round-robin key of the call's owner.
    pub fairness: FairnessKey,
    /// How long the call may wait for a preferred batch; `None` is the model's configured delay.
    pub delay: Option<Duration>,
}

/// The class of a call in the scheduler's terms. The two enums carry the same names on purpose:
/// `gpu_frame` may not depend on the scheduler.
const fn class_of(turn: TurnClass) -> Class {
    match turn {
        TurnClass::Live => Class::Live,
        TurnClass::Interactive => Class::Interactive,
        TurnClass::Bulk => Class::Bulk,
        TurnClass::Backfill => Class::Backfill,
    }
}

impl Default for Queueing {
    fn default() -> Self {
        Self {
            class: Class::Bulk,
            fairness: FairnessKey::default(),
            delay: None,
        }
    }
}

impl Queueing {
    /// This queueing with what a call's own [`CallTurn`] asks for. The class is always the call's: it has
    /// one, so a default of the filling never decides who goes first.
    #[must_use]
    pub fn with_turn(self, turn: &CallTurn) -> Self {
        Self {
            class: class_of(turn.class),
            fairness: turn.owner.map_or(self.fairness, FairnessKey),
            delay: turn.delay.or(self.delay),
        }
    }
}

/// What the runtime holds on the card that the metrics read.
pub struct Residents<D: gpu_runtime::DeviceBackend> {
    /// The ledger of leased bytes.
    pub governor: Arc<EvictingGovernor>,
    /// The resident weights.
    pub weights: Arc<WeightStore<D>>,
}

/// The in-process filling.
pub struct InProcess<D: gpu_runtime::DeviceBackend> {
    registry: ModelRegistry<D>,
    residents: Residents<D>,
    per_call: Duration,
    queueing: Queueing,
    next_job: AtomicU64,
    floors: Arc<DetectorFloors>,
}

impl<D> InProcess<D>
where
    D: gpu_runtime::DeviceBackend,
    D::Buffer: Sync,
{
    /// The filling over `registry`: a call waits at most `per_call` for its answer once its batch
    /// runs (until its deadline while it is queued) and queues as `queueing` unless
    /// [`Self::infer_with`] says otherwise.
    pub fn new(
        registry: ModelRegistry<D>,
        residents: Residents<D>,
        per_call: Duration,
        queueing: Queueing,
    ) -> Self {
        Self {
            registry,
            residents,
            per_call,
            queueing,
            next_job: AtomicU64::new(1),
            floors: Arc::default(),
        }
    }

    /// This filling answering [`Self::detector_floor`] from `floors`, the table the engine's
    /// families fill as they load detectors.
    #[must_use]
    pub fn with_floors(mut self, floors: Arc<DetectorFloors>) -> Self {
        self.floors = floors;
        self
    }

    /// The lowest score a compact read of `model`'s output may drop, when `model` is a loaded
    /// detector that offers one: a caller whose threshold is at or above it may ask for the
    /// compact answer ([`crate::branches::faces::cells`]). `None`: read every anchor.
    #[must_use]
    pub fn detector_floor(&self, model: &str) -> Option<f32> {
        self.floors.get(model)
    }

    /// The registry the models are loaded into.
    pub fn registry(&self) -> &ModelRegistry<D> {
        &self.registry
    }

    /// One call, queued as the filling's default (and its own [`CallTurn`]), whose input is still
    /// being written behind `ready`.
    ///
    /// # Errors
    ///
    /// As [`ModelCalls::infer`].
    pub async fn infer_after(
        &self,
        call: InferCall<'_>,
        ready: Option<Arc<Handoff>>,
    ) -> Result<Vec<OutputTensor>, CallError> {
        let queueing = self.queueing.with_turn(&call.turn);
        self.infer_with(call, queueing, ready).await
    }

    /// One call, queued as `queueing`, whose inputs are still being written behind `ready`.
    ///
    /// # Errors
    ///
    /// As [`ModelCalls::infer`].
    pub async fn infer_with(
        &self,
        call: InferCall<'_>,
        queueing: Queueing,
        ready: Option<Arc<Handoff>>,
    ) -> Result<Vec<OutputTensor>, CallError> {
        let inputs = call
            .inputs
            .iter()
            .map(|t| InputSpan::of(t.name, t.datatype, t.shape, t.slice).with_host(t.body.cloned()))
            .collect();
        let body = CallBody {
            inputs,
            outputs: call.outputs.iter().map(|o| (*o).to_owned()).collect(),
            ready,
            suppression: call.suppression,
        };
        self.call(call.model, body, call.deadline, queueing).await
    }

    /// The call with its inputs already as device ranges.
    pub(crate) async fn call(
        &self,
        model: &str,
        body: CallBody,
        deadline: Instant,
        queueing: Queueing,
    ) -> Result<Vec<OutputTensor>, CallError> {
        let CallBody {
            inputs,
            outputs,
            ready,
            suppression,
        } = body;
        if deadline <= Instant::now() {
            return Err(CallError::Deadline);
        }
        let handle = self
            .registry
            .acquire::<InferJob, ShapeKey>(&ModelId::new(model))
            .map_err(registry_refusal)?;
        let id = self.next_job.fetch_add(1, Ordering::Relaxed);
        let key = ShapeKey::of(&inputs);
        let batch_rows = rows(&inputs);
        let call_rows = u32::try_from(batch_rows)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or_else(|| CallError::Model {
                code: "InvalidArgument".into(),
                message: format!("{model}: a call of {batch_rows} rows"),
            })?;
        let gated = ready.is_some();
        let (mut job, answer, flight) = InferJob::new(id, inputs, outputs, ready);
        job.suppression = suppression;
        let pending = Pending {
            handle: &handle,
            id,
            flight,
            gated,
        };
        handle
            .submit(Submission {
                class: queueing.class,
                fairness: queueing.fairness,
                key,
                rows: call_rows,
                delay: queueing.delay,
                deadline: Some(deadline.into_std()),
                item: job,
            })
            .map_err(|e| match e {
                SubmitError::Busy(busy) => CallError::Overload {
                    retry_after: busy.retry_after,
                    detail: format!("{model}: the {:?} queue is full", queueing.class),
                },
                SubmitError::TooManyRows(refused) => CallError::Model {
                    code: "InvalidArgument".into(),
                    message: format!(
                        "{model}: a call of {} rows does not fit a batch of {}",
                        refused.rows, refused.max_batch
                    ),
                },
                SubmitError::Closed(_) => {
                    CallError::Unavailable(format!("{model} is shutting down"))
                }
            })?;
        let reply = answer_within(answer, &pending.flight, self.per_call, deadline).await;
        drop(pending);
        match reply {
            None => Err(CallError::Deadline),
            Some(Err(_)) => Err(CallError::Unavailable(format!(
                "{model}: the job was dropped without an answer"
            ))),
            Some(Ok(Ok(outputs))) => Ok(outputs),
            Some(Ok(Err(e))) => Err(job_refusal(model, &e)),
        }
    }

    /// Bytes leased on the ledger now, as `(weights, workspace)`.
    pub fn leased_by_kind(&self) -> (u64, u64) {
        let snapshot = self.residents.governor.snapshot();
        (
            snapshot.leased_weights_bytes,
            snapshot.leased_workspace_bytes,
        )
    }

    /// The card's memory: its budget, every lease on it and what the device reports.
    pub fn card_memory(&self) -> VramSnapshot {
        self.residents.governor.snapshot()
    }

    /// Set the card gauges (`weight_store_bytes`, each model's
    /// `device_bytes`) from what the runtime holds now; the health tick calls it.
    pub fn sample(&self, metrics: &ModelMetrics, models: &[String]) {
        let to_i64 = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
        metrics
            .weight_store_bytes
            .set(to_i64(self.residents.weights.resident_bytes()));
        let snapshot = self.residents.governor.snapshot();
        let loaded = self.registry.statuses();
        let added = loaded
            .iter()
            .map(|(id, _)| id.as_str())
            .filter(|id| !models.iter().any(|m| m == id));
        for model in models.iter().map(String::as_str).chain(added) {
            let held: u64 = snapshot
                .leases
                .iter()
                .filter(|l| l.model.as_str() == model)
                .map(|l| l.bytes)
                .sum();
            metrics
                .device_bytes
                .get_or_create(&ByModel {
                    model: model.to_owned(),
                })
                .set(to_i64(held));
        }
    }
}

impl<D> ModelCalls for InProcess<D>
where
    D: gpu_runtime::DeviceBackend,
    D::Buffer: Sync,
{
    fn infer<'a>(
        &'a self,
        call: InferCall<'a>,
    ) -> impl Future<Output = Result<Vec<OutputTensor>, CallError>> + Send + 'a {
        let queueing = self.queueing.with_turn(&call.turn);
        self.infer_with(call, queueing, None)
    }
}

/// What a job's caller receives: its answer, or that the job was dropped without one.
type Reply = Result<Result<Outputs, JobError>, oneshot::error::RecvError>;

/// The reply of a submitted job: waited for until `deadline` while the job is queued, and for at
/// most `per_call` (still not past `deadline`) once its batch runs. `None` when the time is up.
pub(crate) async fn answer_within(
    mut answer: oneshot::Receiver<Result<Outputs, JobError>>,
    flight: &Flight,
    per_call: Duration,
    deadline: Instant,
) -> Option<Reply> {
    tokio::select! {
        biased;
        reply = &mut answer => return Some(reply),
        () = tokio::time::sleep_until(deadline) => return None,
        () = flight.started() => {}
    }
    let limit = call_timeout(per_call, deadline, Instant::now())?;
    tokio::time::timeout(limit, answer).await.ok()
}

/// A call's job in the queue or running: while it lives, the input it reads is not the caller's
/// to free. Dropping it (the future ended or was dropped) cancels a queued job; a running one is
/// left to the hand-off's gate when the call has one, and waited for when it has none.
struct Pending<'h> {
    handle: &'h ModelHandle<InferJob, ShapeKey>,
    id: u64,
    flight: Arc<Flight>,
    /// The job carries the writer's [`Handoff`]: its slot is given back behind
    /// [`Handoff::slot_gate`], which counts the job until it is dropped.
    gated: bool,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if self.flight.is_over() {
            return;
        }
        let id = self.id;
        drop(self.handle.cancel_where(|job| job.id == id));
        if self.gated {
            return;
        }
        if !self.flight.wait_over(DRAIN_BOUND) {
            tracing::error!(
                job = id,
                "a model call was dropped while its unit still ran, and the unit did not finish \
                 within {DRAIN_BOUND:?}"
            );
        }
    }
}

/// Why the registry has no model to give the call.
fn registry_refusal(e: RegistryError) -> CallError {
    match e {
        RegistryError::Unknown(model) => CallError::Model {
            code: "NotFound".into(),
            message: format!("model {model} is not loaded"),
        },
        RegistryError::State { .. } | RegistryError::StillLeased { .. } => {
            CallError::Unavailable(e.to_string())
        }
        other => CallError::Model {
            code: "Internal".into(),
            message: other.to_string(),
        },
    }
}

/// What a job's failure means to the caller.
pub(crate) fn job_refusal(model: &str, e: &JobError) -> CallError {
    match e {
        JobError::OutOfMemory => CallError::Overload {
            retry_after: Duration::from_millis(100),
            detail: format!("{model}: {e}"),
        },
        JobError::Expired => CallError::Deadline,
        JobError::Failed(_) | JobError::Panicked | _ => CallError::Model {
            code: "Internal".into(),
            message: format!("{model}: {e}"),
        },
    }
}
