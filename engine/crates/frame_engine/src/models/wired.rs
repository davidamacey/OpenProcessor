//! The wiring every family shares (card P2.4): the registry's model over a family's forward pass.
//!
//! A family crate owns its session ([`vit_rs::exec::DeviceSession`], [`yolors::exec::DeviceSession`],
//! ...): it holds its weights through the card's weight store and its activations in an arena of
//! its own, captured in CUDA graphs at fixed addresses (a graph bakes the addresses of its
//! buffers, so activations cannot be a slot shared between models). The builder leases the
//! session's arena, planned for the precision the session serves, from the governor for the
//! model's life. Each session runs on a stream of its own (`CudaSessions::session_runtime`).
//!
//! [`Forward`] is the seam: a batch of jobs (device ranges the frame kernels wrote, already waited
//! for) in, every output of the model for each job out. [`WiredModel`] does what is the same for
//! every family: waits for the writers, refuses an input of the wrong size, gives each job the
//! outputs it asked for in its order. The engine opens the real `Forward` (a device session);
//! tests open one over the family's CPU reference.

use std::any::Any;
use std::sync::Arc;

use gpu_frame::OutputTensor;
use gpu_nn::net::cuda::DeviceSource;
use gpu_runtime::{
    DeviceBackend, EvictingGovernor, Fault, Launched, Lease, LoadContext, LoadError, Model,
    ModelBuilder, ModelId,
};
use gpu_sched::Batch;

use super::job::{InferJob, InputSpan, Outputs, ShapeKey, rows as call_rows};

/// The datatype of the image planes every session [`first_inputs`] feeds reads.
const PLANES_DATATYPE: &str = "UINT8";

/// A family's forward pass over a batch of jobs.
pub trait Forward: Send + 'static {
    /// One answer per job, in order: every output of the model for that job's rows.
    ///
    /// # Errors
    ///
    /// [`Fault::OutOfMemory`] to have the runtime shrink the unit and retry once;
    /// [`Fault::Refused`] naming one job (by its place in `jobs`) to have the runtime answer that
    /// job alone and run the others again; [`Fault::Failed`] otherwise.
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault>;

    /// [`Self::forward`] split in two: queue the pass on the card and return before its outputs
    /// are read, so the runtime can queue the next batch behind it ([`Launch::Queued`]);
    /// [`Self::finish`] answers it. The default runs the pass to the end ([`Launch::Done`]); a
    /// session that holds the card's work in flight overrides both and holds, until the pass is
    /// finished, everything that work uses.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`].
    fn launch(&mut self, jobs: &[&InferJob]) -> Result<Launch, Fault> {
        self.forward(jobs).map(Launch::Done)
    }

    /// Waits for the pass [`Self::launch`] queued for `jobs` and answers it as [`Self::forward`]
    /// would have.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`]; [`Fault::Failed`] for a pass this forward pass did not queue (the
    /// default: a forward pass that queues nothing).
    fn finish(&mut self, jobs: &[&InferJob], pending: Pending) -> Result<Vec<Outputs>, Fault> {
        let _ = (jobs, pending);
        Err(not_queued())
    }
}

/// What a launch came to: the answer, or a pass queued on the card.
pub enum Launch<T = Vec<Outputs>> {
    /// The pass is finished.
    Done(T),
    /// The pass is queued on the card; the session that queued it finishes it.
    Queued(Pending),
}

/// A pass a session queued and has not answered: its own record of it, handed back to the same
/// session to finish. A session that is handed another's refuses it.
pub struct Pending(Box<dyn Any + Send>);

impl Pending {
    /// A queued pass recorded as `pass`.
    pub fn new<T: Any + Send>(pass: T) -> Self {
        Self(Box::new(pass))
    }

    /// The record of the pass, when it is a `T`.
    ///
    /// # Errors
    ///
    /// [`Fault::Failed`] for a pass another kind of session queued.
    pub fn take<T: Any>(self) -> Result<T, Fault> {
        self.0.downcast::<T>().map(|pass| *pass).map_err(|_| {
            Fault::Failed("a queued pass handed to a session that did not queue it".into())
        })
    }
}

/// The failure of a finish asked of a session that queues nothing.
#[must_use]
pub fn not_queued() -> Fault {
    Fault::Failed("a pass finished on a session that queues none".into())
}

/// Opens a family's session on the card being loaded (weights through `ctx.weights`).
pub type Open<D> =
    Arc<dyn Fn(&LoadContext<'_, D>) -> Result<Box<dyn Forward>, LoadError> + Send + Sync>;

/// What a wired builder needs from the engine beyond its manifest.
pub struct Wiring<D: DeviceBackend> {
    /// The card's ledger: the session's arena is a lease of it.
    pub governor: Arc<EvictingGovernor>,
    /// The batch the session is built for (the batcher's `max_batch`).
    pub max_batch: u32,
    /// Opens the session.
    pub open: Open<D>,
}

impl<D: DeviceBackend> Clone for Wiring<D> {
    fn clone(&self) -> Self {
        Self {
            governor: Arc::clone(&self.governor),
            max_batch: self.max_batch,
            open: Arc::clone(&self.open),
        }
    }
}

impl<D: DeviceBackend> Wiring<D> {
    /// Lease the session's `arena_bytes`, then open it: a model that does not fit is refused by
    /// the governor's arithmetic before anything is allocated.
    ///
    /// # Errors
    ///
    /// [`LoadError::Vram`] for a refused lease; whatever the opener says.
    pub fn load(
        &self,
        ctx: &LoadContext<'_, D>,
        arena_bytes: u64,
    ) -> Result<WiredModel<D>, LoadError> {
        let lease = self.governor.lease_workspace(ctx.id, arena_bytes)?;
        let forward = (self.open)(ctx)?;
        Ok(WiredModel {
            forward,
            max_rows: self.max_batch as usize,
            id: ctx.id.clone(),
            _lease: lease,
            _device: std::marker::PhantomData,
        })
    }
}

/// What a family knows about its session's memory before it is opened.
pub trait SessionPlan: Send + Sync + 'static {
    /// The bytes of the session's arena for batches of up to `max_batch`.
    ///
    /// # Errors
    ///
    /// The memory plan overflowed.
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String>;
}

/// The largest arena `arena` plans for any of `programs` at a batch size of `1..=max_batch`.
///
/// # Errors
///
/// The first plan that fails.
pub fn largest_arena<'a, E: std::fmt::Display>(
    programs: impl IntoIterator<Item = &'a gpu_nn::net::Program>,
    max_batch: u32,
    arena: impl Fn(&gpu_nn::net::Program, usize) -> Result<u64, E>,
) -> Result<u64, String> {
    let mut most = 0;
    for program in programs {
        for batch in 1..=max_batch as usize {
            most = most.max(arena(program, batch).map_err(|e| e.to_string())?);
        }
    }
    Ok(most)
}

/// The builder every family shares: it plans its session's arena, then leases it and opens the
/// session through the wiring.
pub struct WiredBuilder<D: DeviceBackend, P: SessionPlan> {
    plan: P,
    wiring: Wiring<D>,
}

impl<D: DeviceBackend, P: SessionPlan> WiredBuilder<D, P> {
    /// A builder of the session `plan` describes.
    pub fn with_plan(plan: P, wiring: Wiring<D>) -> Self {
        Self { plan, wiring }
    }

    /// The family's plan.
    #[must_use]
    pub fn plan(&self) -> &P {
        &self.plan
    }

    /// The bytes of the session's arena: the largest plan of any batch size it serves.
    ///
    /// # Errors
    ///
    /// The memory plan overflowed.
    pub fn session_bytes(&self) -> Result<u64, String> {
        self.plan.arena_bytes(self.wiring.max_batch)
    }
}

impl<D: DeviceBackend, P: SessionPlan> ModelBuilder<D> for WiredBuilder<D, P> {
    type Model = WiredModel<D>;

    fn build(&self, ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        let bytes = self.session_bytes().map_err(LoadError::Failed)?;
        self.wiring.load(ctx, bytes)
    }
}

/// The registry's model over a [`Forward`].
pub struct WiredModel<D: DeviceBackend> {
    forward: Box<dyn Forward>,
    /// The rows one forward pass takes: the session is built for batches of up to this many.
    max_rows: usize,
    id: ModelId,
    _lease: Lease,
    _device: std::marker::PhantomData<fn() -> D>,
}

impl<D: DeviceBackend> Model<D> for WiredModel<D> {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(&mut self, batch: &Batch<InferJob, ShapeKey>) -> Result<Vec<Outputs>, Fault> {
        let jobs: Vec<&InferJob> = batch.items.iter().map(|i| &i.item).collect();
        for job in &jobs {
            check_inputs(&self.id, job)?;
        }
        let full = forward_in_groups(self.forward.as_mut(), self.max_rows, &jobs)?;
        pick_all(&self.id, &jobs, full)
    }

    /// A batch that is one group of the session's rows is queued and waited for later; a batch of
    /// several groups runs to its answers here, as each group's pass would otherwise meet the
    /// buffers the one before still holds.
    fn launch(
        &mut self,
        batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Launched<Self, InferJob, ShapeKey>, Fault> {
        let jobs: Vec<&InferJob> = batch.items.iter().map(|i| &i.item).collect();
        if !is_one_group(self.max_rows, &jobs) {
            return self.run(batch).map(Launched::Done);
        }
        for job in &jobs {
            check_inputs(&self.id, job)?;
        }
        match self.forward.launch(&jobs)? {
            Launch::Done(full) => pick_all(&self.id, &jobs, full).map(Launched::Done),
            Launch::Queued(pending) => Ok(Launched::Queued(Box::new(move |model, batch| {
                let jobs: Vec<&InferJob> = batch.items.iter().map(|i| &i.item).collect();
                let full = model.forward.finish(&jobs, pending)?;
                pick_all(&model.id, &jobs, full)
            }))),
        }
    }
}

/// The outputs each job asked for, from the forward pass's answers for `jobs`.
fn pick_all(
    model: &ModelId,
    jobs: &[&InferJob],
    full: Vec<Outputs>,
) -> Result<Vec<Outputs>, Fault> {
    if full.len() != jobs.len() {
        return Err(Fault::Failed(format!(
            "{model}: the forward pass answered {} jobs of {}",
            full.len(),
            jobs.len()
        )));
    }
    jobs.iter()
        .zip(full)
        .map(|(job, all)| pick(model, job, &all))
        .collect()
}

/// Whether [`forward_in_groups`] runs `jobs` as one group: a single call, or calls that together
/// fit `max_rows`.
fn is_one_group(max_rows: usize, jobs: &[&InferJob]) -> bool {
    jobs.len() <= 1
        || jobs
            .iter()
            .map(|job| usize::try_from(call_rows(&job.inputs)).unwrap_or(1).max(1))
            .sum::<usize>()
            <= max_rows
}

/// Run `jobs` through `forward` in consecutive groups of at most `max_rows` rows, and answer each job
/// in order.
///
/// The batcher counts calls, not rows: a call of 32 crops and three more of 32 are four items of a
/// batch whose size 4 is under any `max_batch`, yet 128 rows on a session built for 32. A group
/// never splits a call (its rows are one input range); a call that alone exceeds `max_rows` is passed
/// on as it is and the session refuses it by name.
///
/// # Errors
///
/// The first group's failure.
fn forward_in_groups(
    forward: &mut dyn Forward,
    max_rows: usize,
    jobs: &[&InferJob],
) -> Result<Vec<Outputs>, Fault> {
    let mut answers = Vec::with_capacity(jobs.len());
    let (mut start, mut held) = (0, 0);
    for (at, job) in jobs.iter().enumerate() {
        let rows = usize::try_from(call_rows(&job.inputs)).unwrap_or(1).max(1);
        if at > start && held + rows > max_rows {
            answers.extend(
                forward
                    .forward(&jobs[start..at])
                    .map_err(|f| in_unit(f, start))?,
            );
            (start, held) = (at, 0);
        }
        held += rows;
    }
    if start < jobs.len() {
        answers.extend(
            forward
                .forward(&jobs[start..])
                .map_err(|f| in_unit(f, start))?,
        );
    }
    Ok(answers)
}

/// A refusal of a job by its place in the group `first` jobs into the unit, as its place in the unit.
fn in_unit(fault: Fault, first: usize) -> Fault {
    match fault {
        Fault::Refused { job, message } => Fault::Refused {
            job: first + job,
            message,
        },
        other => other,
    }
}

/// Refuse an input whose bytes are not what its shape and datatype call for.
fn check_inputs(model: &ModelId, job: &InferJob) -> Result<(), Fault> {
    for input in &job.inputs {
        if input.expected_bytes() != Some(input.len) {
            return Err(Fault::Failed(format!(
                "{model}: input {:?} holds {} bytes but its shape {:?} of {} calls for {:?}",
                input.name,
                input.len,
                input.shape,
                input.datatype,
                input.expected_bytes()
            )));
        }
    }
    Ok(())
}

/// The outputs `job` asked for, in its order.
fn pick(model: &ModelId, job: &InferJob, all: &[OutputTensor]) -> Result<Outputs, Fault> {
    job.outputs
        .iter()
        .map(|name| {
            all.iter()
                .find(|t| &t.name == name)
                .cloned()
                .ok_or_else(|| Fault::Failed(format!("{model} has no output {name:?}")))
        })
        .collect()
}

/// A session's failure as the runtime's: the card's out-of-memory error asks for the shrink and
/// retry rule, everything else fails the unit.
#[must_use]
pub fn fault(error: &dyn std::error::Error) -> Fault {
    let text = error.to_string();
    if text.contains("CUDA_ERROR_OUT_OF_MEMORY") {
        Fault::OutOfMemory
    } else {
        Fault::Failed(text)
    }
}

/// The device ranges of each job's first input, in job order, and the rows they hold together. A
/// range carries its writer's event (the session's stream waits for it) and the place the
/// session leaves the event of its read.
///
/// Every session that reads its input this way (both executors) reads `uint8` planes: the `rust`
/// executor's first layer reads [`gpu_nn::net::ProgramInput::Planes`] and every TensorRT engine is
/// built with the `uint8` input prefix (`export/trt/uint8_input.py`). A call whose config tables
/// another datatype (the FP32 face pair, `scrfd_10g_bnkps` and `arcface_w600k_r50`, which plan 00
/// section 5.2 does not serve natively) is refused by name here, before its bytes reach a session
/// sized for planes.
///
/// # Errors
///
/// [`Fault::Failed`] for a job with no input or one whose batch dimension is not a positive count;
/// [`Fault::Refused`] for a job whose input is not `UINT8`.
pub fn first_inputs(jobs: &[&InferJob]) -> Result<(Vec<DeviceSource>, Vec<usize>), Fault> {
    let mut parts = Vec::with_capacity(jobs.len());
    let mut rows = Vec::with_capacity(jobs.len());
    for (at, job) in jobs.iter().enumerate() {
        let span: &InputSpan = job
            .inputs
            .first()
            .ok_or_else(|| Fault::Failed("a call with no input".into()))?;
        if span.datatype != PLANES_DATATYPE {
            return Err(Fault::Refused {
                job: at,
                message: format!(
                    "input {:?} is {}: the native sessions of this model read {PLANES_DATATYPE} image planes (its uint8 build is the one served)",
                    span.name, span.datatype
                ),
            });
        }
        let n = span
            .shape
            .first()
            .copied()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                Fault::Failed(format!("input {:?}: shape {:?}", span.name, span.shape))
            })?;
        let mut part = DeviceSource::new(span.addr, span.len);
        if let Some(handoff) = &job.ready {
            part = part
                .after(handoff.event())
                .reporting(Arc::clone(handoff.consumed()));
        }
        parts.push(part);
        rows.push(n);
    }
    Ok((parts, rows))
}

/// The `(height, width)` every job's first input is made of (`[batch, channels, height, width]`):
/// a batch holds one shape (the batcher keys on it), so a job of another is refused here too,
/// never run at the first one's.
///
/// # Errors
///
/// [`Fault::Failed`] for a job with no input, one that is not four-dimensional, or jobs of two
/// shapes.
pub fn first_input_hw(jobs: &[&InferJob]) -> Result<(usize, usize), Fault> {
    let mut found: Option<(usize, usize)> = None;
    for job in jobs {
        let span = job
            .inputs
            .first()
            .ok_or_else(|| Fault::Failed("a call with no input".into()))?;
        let hw = match span.shape.as_slice() {
            [_, _, h, w] => usize::try_from(*h).ok().zip(usize::try_from(*w).ok()),
            _ => None,
        }
        .ok_or_else(|| {
            Fault::Failed(format!(
                "input {:?}: shape {:?} is not [batch, channels, height, width]",
                span.name, span.shape
            ))
        })?;
        match found {
            Some(first) if first != hw => {
                return Err(Fault::Failed(format!(
                    "a batch of two input shapes, {first:?} and {hw:?}"
                )));
            }
            _ => found = Some(hw),
        }
    }
    found.ok_or_else(|| Fault::Failed("a batch of no calls".into()))
}

/// An `FP32` tensor of `shape` from `values`.
#[must_use]
pub fn fp32(name: &str, shape: Vec<i64>, values: &[f32]) -> OutputTensor {
    OutputTensor {
        name: name.to_owned(),
        datatype: "FP32".to_owned(),
        shape,
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// An `INT32` tensor of `shape` from `values`.
#[must_use]
pub fn int32(name: &str, shape: Vec<i64>, values: &[i32]) -> OutputTensor {
    OutputTensor {
        name: name.to_owned(),
        datatype: "INT32".to_owned(),
        shape,
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// `n` as a tensor dimension.
#[must_use]
pub fn dim(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The rows of each job cut from `buffer` (`[sum of rows][row_len]`), in job order.
///
/// # Errors
///
/// [`Fault::Failed`] when the buffer is not exactly the rows of the jobs.
pub fn split_rows<'a>(
    buffer: &'a [f32],
    rows: &[usize],
    row_len: usize,
) -> Result<Vec<&'a [f32]>, Fault> {
    let total: usize = rows.iter().sum();
    if buffer.len() != total * row_len {
        return Err(Fault::Failed(format!(
            "{} output values for {total} rows of {row_len}",
            buffer.len()
        )));
    }
    let mut at = 0;
    Ok(rows
        .iter()
        .map(|&n| {
            let part = &buffer[at..at + n * row_len];
            at += n * row_len;
            part
        })
        .collect())
}

/// What the tests of the families share: calls over made-up device ranges and a session that
/// answers from the ranges' order instead of from a card.
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::{Arc, Mutex};

    use gpu_nn::net::cuda::DeviceSource;
    use gpu_runtime::fake::{FakeDevice, FakeProbe};
    use gpu_runtime::{EvictingGovernor, Fault, LoadContext, VramBudget};

    use super::super::job::{InferJob, InputSpan};
    use super::super::rows::{BestRows, EmbedForward, RowsRun};
    use super::{Forward, Wiring};

    /// A call of `shape` (batch first, `UINT8`) whose bytes sit at device address `addr`.
    pub(crate) fn job_of(id: u64, shape: &[i64], addr: u64) -> InferJob {
        let bytes: i64 = shape.iter().product();
        let span = InputSpan {
            name: "images".into(),
            datatype: "UINT8".into(),
            shape: shape.to_vec(),
            addr,
            len: usize::try_from(bytes).expect("a size"),
            host: None,
        };
        InferJob::new(id, vec![span], vec![], None).0
    }

    /// What a [`FakeRows`] was asked: the batch and the addresses of the parts.
    pub(crate) type Seen = Arc<Mutex<Vec<(usize, Vec<u64>)>>>;

    /// A width of an output row from the call's trailing shape.
    type Width = Box<dyn Fn(&[i64]) -> usize + Send>;

    /// A session whose output for image `i` of a run is `width(trailing)` values, all `i`; with
    /// `best` rows of that many values, its best read answers index 0 and value `i` per row.
    pub(crate) struct FakeRows {
        width: Width,
        seen: Seen,
        best: Option<usize>,
    }

    impl RowsRun for FakeRows {
        fn rows(
            &mut self,
            trailing: &[i64],
            batch: usize,
            parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            let width = (self.width)(trailing);
            self.seen
                .lock()
                .expect("lock")
                .push((batch, parts.iter().map(|p| p.addr).collect()));
            Ok((0..batch)
                .flat_map(|i| std::iter::repeat_n(i as f32, width))
                .collect())
        }

        fn best_rows(
            &mut self,
            trailing: &[i64],
            batch: usize,
            parts: &[DeviceSource],
        ) -> Result<Option<BestRows>, Fault> {
            let Some(d) = self.best else {
                return Ok(None);
            };
            let rows = self.rows(trailing, batch, parts)?;
            let values: Vec<f32> = rows.chunks(d).map(|row| row[0]).collect();
            Ok(Some((vec![0; values.len()], values)))
        }
    }

    /// A session's arena is the largest memory plan `plan` gives up to the wiring's batch (4), and
    /// the plan grows with the batch.
    pub(crate) fn assert_arena_follows_plan<P: super::SessionPlan>(
        what: &str,
        builder: &super::WiredBuilder<FakeDevice, P>,
        plan: impl Fn(usize) -> u64,
    ) {
        assert_eq!(builder.session_bytes().expect("a plan"), plan(4), "{what}");
        assert!(plan(4) > plan(1), "{what}");
    }

    /// A governor over `budget` bytes of a fake card.
    pub(crate) fn governor(budget: u64) -> Arc<EvictingGovernor> {
        Arc::new(
            EvictingGovernor::new(
                VramBudget {
                    budget_bytes: budget,
                    headroom_bytes: 0,
                    reserved_external_bytes: 0,
                },
                Arc::new(FakeProbe::new(budget, budget)),
            )
            .expect("a budget"),
        )
    }

    /// A wiring of `max_batch` whose session answers embeddings of width 4 from a [`FakeRows`].
    pub(crate) fn wiring(max_batch: u32) -> Wiring<FakeDevice> {
        Wiring {
            governor: governor(1 << 30),
            max_batch,
            open: Arc::new(|_ctx: &LoadContext<'_, FakeDevice>| {
                Ok(
                    Box::new(EmbedForward::new(rows_of_run(4).0, "image_embeddings"))
                        as Box<dyn Forward>,
                )
            }),
        }
    }

    /// A [`FakeRows`] of `width` and the record of what it was asked.
    pub(crate) fn rows_of_run(width: usize) -> (FakeRows, Seen) {
        rows_by(move |_| width)
    }

    /// A [`rows_of_run`] whose best read takes rows of `d` values.
    pub(crate) fn best_of_run(width: usize, d: usize) -> (FakeRows, Seen) {
        let (mut run, seen) = rows_of_run(width);
        run.best = Some(d);
        (run, seen)
    }

    /// A [`FakeRows`] whose width follows the call's trailing shape.
    pub(crate) fn rows_by(width: impl Fn(&[i64]) -> usize + Send + 'static) -> (FakeRows, Seen) {
        let seen = Seen::default();
        (
            FakeRows {
                width: Box::new(width),
                seen: Arc::clone(&seen),
                best: None,
            },
            seen,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use gpu_runtime::fake::FakeDevice;
    use gpu_sched::{BatchItem, Class};

    use super::test_support::{governor, job_of};
    use super::*;

    /// A forward pass that records how many rows each run was given and refuses more than `limit`.
    struct Counting {
        limit: usize,
        runs: Vec<usize>,
    }

    impl Forward for Counting {
        fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
            let rows: usize = jobs
                .iter()
                .map(|j| usize::try_from(call_rows(&j.inputs)).expect("rows"))
                .sum();
            if rows > self.limit {
                return Err(Fault::Failed(format!(
                    "a batch of {rows} on a session built for 1 to {}",
                    self.limit
                )));
            }
            self.runs.push(rows);
            Ok(jobs.iter().map(|_| Vec::new()).collect())
        }
    }

    /// RR5 py-gpu: `scrfd_10g_bnkps` tables `input.1` as FP32 `[3, 640, 640]`, and its TensorRT
    /// session (built with the uint8 prefix, like every engine) failed deep inside with "a device
    /// input of Some(4915200) bytes ..., 1228800 bytes expected". The call is refused by name before
    /// any session sees it, and only that call: the plane call batched beside it still runs.
    #[test]
    fn an_input_that_is_not_uint8_planes_is_refused_by_name_before_a_session_reads_it() {
        let planes = job_of(1, &[1, 3, 640, 640], 0x1000);
        let mut float = job_of(2, &[1, 3, 640, 640], 0x2000);
        float.inputs[0].name = "input.1".into();
        float.inputs[0].datatype = "FP32".into();
        float.inputs[0].len *= 4;
        let refused = first_inputs(&[&planes, &float]).expect_err("refused");
        assert!(
            matches!(&refused, Fault::Refused { job: 1, message }
                if message.contains("\"input.1\" is FP32") && message.contains("UINT8 image planes")),
            "{refused:?}"
        );
        let (parts, rows) = first_inputs(&[&planes]).expect("planes are read");
        assert_eq!((parts.len(), rows), (1, vec![1]));
    }

    #[test]
    fn calls_of_many_rows_run_in_groups_the_session_was_built_for() {
        let shapes: [&[i64]; 5] = [&[3, 1], &[3, 1], &[3, 1], &[1, 1], &[2, 1]];
        let jobs: Vec<InferJob> = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| job_of(i as u64, s, 0x1000 * (i as u64 + 1)))
            .collect();
        let refs: Vec<&InferJob> = jobs.iter().collect();
        let mut forward = Counting {
            limit: 4,
            runs: Vec::new(),
        };
        let answers = forward_in_groups(&mut forward, 4, &refs).expect("every group fits");
        assert_eq!(answers.len(), 5, "one answer per call, in order");
        assert_eq!(
            forward.runs,
            [3, 3, 4, 2],
            "no group above four rows, no call split"
        );
        let mut alone = Counting {
            limit: 2,
            runs: Vec::new(),
        };
        assert!(
            forward_in_groups(&mut alone, 2, &refs[..1]).is_err(),
            "a call above the limit by itself is the session's to refuse"
        );
    }

    #[test]
    fn a_job_refused_in_a_later_group_is_named_by_its_place_in_the_whole_unit() {
        /// Refuses a call of one row, by its place in the group it was given.
        struct Picky;
        impl Forward for Picky {
            fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
                match jobs.iter().position(|j| call_rows(&j.inputs) == 1) {
                    Some(job) => Err(Fault::Refused {
                        job,
                        message: "one row".to_owned(),
                    }),
                    None => Ok(jobs.iter().map(|_| Vec::new()).collect()),
                }
            }
        }
        let shapes: [&[i64]; 4] = [&[3, 1], &[3, 1], &[2, 1], &[1, 1]];
        let jobs: Vec<InferJob> = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| job_of(i as u64, s, 0x1000 * (i as u64 + 1)))
            .collect();
        let refs: Vec<&InferJob> = jobs.iter().collect();
        // groups of at most four rows: [0], [1], [2, 3]; the refused call is the second of its group
        let refused = forward_in_groups(&mut Picky, 4, &refs);
        assert!(
            matches!(&refused, Err(Fault::Refused { job: 3, .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn rows_are_cut_per_job_and_a_wrong_buffer_is_refused() {
        let buffer = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let cut = split_rows(&buffer, &[1, 2], 2).expect("cuts");
        assert_eq!((cut[0], cut[1]), (&buffer[..2], &buffer[2..]));
        assert!(split_rows(&buffer, &[1, 1], 2).is_err());
        assert!(split_rows(&buffer, &[4], 2).is_err());
    }

    #[test]
    fn tensors_are_little_endian_with_their_datatype() {
        let t = fp32("a", vec![1, 2], &[1.0, -2.0]);
        assert_eq!((t.datatype.as_str(), t.data.len()), ("FP32", 8));
        assert_eq!(&t.data[..4], &1.0f32.to_le_bytes());
        let t = int32("b", vec![2], &[7, -1]);
        assert_eq!(
            (t.datatype.as_str(), &t.data[4..]),
            ("INT32", &(-1i32).to_le_bytes()[..])
        );
    }

    /// A forward pass over a fake stream: it answers each call with a tensor of the rows it ran
    /// with, and says in `log` when a pass was queued and when it was waited for.
    struct FakeStream {
        log: Arc<Mutex<Vec<String>>>,
        queues: bool,
    }

    impl FakeStream {
        fn answer(rows: &[usize]) -> Vec<Outputs> {
            let total = i32::try_from(rows.iter().sum::<usize>()).expect("rows");
            rows.iter()
                .map(|_| vec![int32("out", vec![1], &[total])])
                .collect()
        }
    }

    impl Forward for FakeStream {
        fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
            let rows: Vec<usize> = jobs
                .iter()
                .map(|j| usize::try_from(call_rows(&j.inputs)).expect("rows"))
                .collect();
            self.log.lock().unwrap().push(format!("forward {rows:?}"));
            Ok(Self::answer(&rows))
        }

        fn launch(&mut self, jobs: &[&InferJob]) -> Result<Launch, Fault> {
            if !self.queues {
                return self.forward(jobs).map(Launch::Done);
            }
            let rows: Vec<usize> = jobs
                .iter()
                .map(|j| usize::try_from(call_rows(&j.inputs)).expect("rows"))
                .collect();
            self.log.lock().unwrap().push(format!("launch {rows:?}"));
            Ok(Launch::Queued(Pending::new(rows)))
        }

        fn finish(&mut self, _jobs: &[&InferJob], pending: Pending) -> Result<Vec<Outputs>, Fault> {
            let rows: Vec<usize> = pending.take()?;
            self.log.lock().unwrap().push(format!("wait {rows:?}"));
            Ok(Self::answer(&rows))
        }
    }

    fn model_over(forward: FakeStream, max_rows: usize) -> WiredModel<FakeDevice> {
        let id = ModelId::new("m");
        let lease = governor(1 << 20).lease_workspace(&id, 1).expect("a lease");
        WiredModel {
            forward: Box::new(forward),
            max_rows,
            id,
            _lease: lease,
            _device: std::marker::PhantomData,
        }
    }

    /// A batch of calls of `rows` rows each, every one asking for `out`.
    fn batch_of(rows: &[i64]) -> Batch<InferJob, ShapeKey> {
        let items = rows
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let shape = [n, 1];
                let bytes = usize::try_from(n).expect("rows");
                let span = InputSpan {
                    name: "images".into(),
                    datatype: "UINT8".into(),
                    shape: shape.to_vec(),
                    addr: 0x1000 * (i as u64 + 1),
                    len: bytes,
                    host: None,
                };
                let job = InferJob::new(i as u64, vec![span], vec!["out".to_owned()], None).0;
                BatchItem {
                    item: job,
                    rows: u32::try_from(n).expect("rows"),
                    class: Class::Ingest,
                    queued: std::time::Duration::ZERO,
                }
            })
            .collect();
        Batch {
            key: ShapeKey::of(&[]),
            items,
        }
    }

    fn values(outputs: &[Outputs]) -> Vec<Vec<u8>> {
        outputs.iter().map(|o| o[0].data.to_vec()).collect()
    }

    #[test]
    fn a_single_group_batch_is_queued_and_its_outputs_are_cut_when_it_is_waited_for() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut model = model_over(
            FakeStream {
                log: Arc::clone(&log),
                queues: true,
            },
            4,
        );
        let batch = batch_of(&[1, 2]);
        let Launched::Queued(wait) = model.launch(&batch).expect("queued") else {
            panic!("a session that queues passes is launched, not finished");
        };
        assert_eq!(
            *log.lock().unwrap(),
            ["launch [1, 2]"],
            "nothing waited for yet"
        );
        let outputs = wait(&mut model, &batch).expect("waited for");
        assert_eq!(*log.lock().unwrap(), ["launch [1, 2]", "wait [1, 2]"]);
        assert_eq!(
            values(&outputs),
            values(
                &model
                    .run(&batch)
                    .expect("the same batch run to its answers")
            ),
            "the split pass answers what the one-step pass answers"
        );
    }

    #[test]
    fn a_batch_of_several_groups_runs_to_its_answers_at_launch() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut model = model_over(
            FakeStream {
                log: Arc::clone(&log),
                queues: true,
            },
            4,
        );
        let batch = batch_of(&[3, 3]);
        assert!(matches!(
            model.launch(&batch).expect("run"),
            Launched::Done(_)
        ));
        assert_eq!(*log.lock().unwrap(), ["forward [3]", "forward [3]"]);
    }

    #[test]
    fn a_session_that_does_not_queue_is_finished_at_launch() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut model = model_over(
            FakeStream {
                log: Arc::clone(&log),
                queues: false,
            },
            4,
        );
        assert!(matches!(
            model.launch(&batch_of(&[2])).expect("run"),
            Launched::Done(_)
        ));
        assert_eq!(*log.lock().unwrap(), ["forward [2]"]);
    }

    #[test]
    fn a_call_with_a_wrong_input_size_is_refused_before_anything_is_queued() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut model = model_over(
            FakeStream {
                log: Arc::clone(&log),
                queues: true,
            },
            4,
        );
        let mut batch = batch_of(&[2]);
        batch.items[0].item.inputs[0].len += 1;
        assert!(model.launch(&batch).is_err());
        assert!(log.lock().unwrap().is_empty());
    }
}
