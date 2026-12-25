//! A range engine's sessions (plan 29 section 3.5): one TensorRT engine whose one optimisation
//! profile is a range of input shapes, served at every shape of the range from one arena.
//!
//! - [`RangePlan`]: what the engine's record says of the range (the profile, the channels of a row,
//!   the rows and batch at the ceiling, the scratch) and the check of a shape asked: inside the
//!   range, and for the detector each side a multiple of 32, which a profile cannot say.
//! - [`RangeProbe`]: one execution context kept to ask the engine for the rows of its output at a
//!   shape (`IExecutionContext::getTensorShape`, once every input shape is set).
//! - [`RangeTrunk`]: the [`Trunk`] of one shape. Each batch it serves gets an execution context
//!   when the session binds it, held to the rows the probe read.
//! - [`ContextPool`]: the engine's execution contexts no session holds. A session takes its
//!   contexts from the pool and gives them back when it is dropped; a context is created only when
//!   the pool is empty. Creating a context is the expensive step of a new shape (about 170 to 330
//!   ms each for the recogniser on an A6000, measured), setting its input shape, addresses and
//!   scratch again is not.
//! - [`RangeRows`]: the [`RowsRun`] of the engine. The sessions of the warm shapes are made at load
//!   at every batch and never dropped; any other shape of the range is made on its first call at
//!   the one batch asked, keyed `(shape, batch)` (one context, and one graph once it is used a
//!   second time), counted with its seconds as a shape load, and kept up to the
//!   caps of [`ppocr_rs::buckets`] counted in keys (the least recently used lazy key goes first,
//!   and its context goes back to the pool for the next key). A shape outside the range, a
//!   detector side that is not a multiple of 32 or a batch past the largest fails the call naming
//!   both.
//!
//! Every session of the engine shares one arena, one input buffer and one read-back block, sized
//! once for the range's largest shape and batch ([`RangePlan::ceiling`]); they run one after
//! another on the runtime's one stream. [`RangePlan::lease`] declares those and every context the
//! caps let the engine hold with its graph ([`CONTEXT_BYTES`]), so the governor refuses before the
//! card fills.
//!
//! Docs read (TensorRT 11.5): developer guide, "Working with Dynamic Shapes" (a dimension built as
//! `-1` takes any extent inside the profile's `min..=max`; `setInputShape` after
//! `setOptimizationProfileAsync`, before `enqueueV3`); `NvInferRuntime.h`
//! `IExecutionContext::getTensorShape` (an output's dimensions are resolved once every input shape
//! is set) and `ICudaEngine::getDeviceMemorySizeForProfileV2` (the scratch of a context of the
//! profile at its largest shapes: one range serves every context that does not run concurrently);
//! "Optimizing TensorRT Performance", CUDA Graphs ("Graphs captured with TensorRT are specific to
//! the input size and the state of the execution context"; "Modifying the context from which the
//! graph was captured will result in undefined behavior when executing the graph"; "after changing
//! the shapes of inputs ... call `enqueueV3()` once to flush deferred updates before capturing the
//! graph"; one execution context per captured graph, their memory shared through
//! `kUSER_MANAGED`). A pooled context is bound again only after the graph captured from it is
//! destroyed: a session drops its graphs before its trunk, whose drop gives the contexts back.
//!
//! Prior art: trtutils PR 285 (PP-OCR recognition on TensorRT) keeps a pool of contexts, one per
//! input shape, all in one `kUSER_MANAGED` device-memory block (about 2 MiB a context, as here),
//! so a context's shape never changes and its graphs always replay; it sets the input shape on
//! every new context, as [`RangeTrunk`] does on every bind. Two departures: an evicted key's
//! context is bound again for the next key instead of destroyed (creating one is the slow step,
//! which trtutils pays again after each eviction), and widths are not rounded up to a bucket:
//! [`ppocr_rs::buckets`] runs a call at the shape asked, never a near one, and the PR's own table
//! shows a coarse bucket (128) changing the recognised text (CER 2.41 % to 3.09 %). With
//! contexts reused, a width never seen costs one bind and the pass that answers it (its graph is
//! captured when the width comes again), so the number of distinct widths does not need a bound
//! beyond the cap of keys.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use gpu_nn::net::BufferId;
use gpu_nn::net::cuda::{
    Bindings, ContextKey, DeviceSource, ReadMode, ShapeProfile, ShapeSpec, SharedSizes, Trunk,
    TrunkError, TrunkLayout, TrunkOutput,
};
use gpu_runtime::{Fault, LoadError};
use gpu_trt::{Context, Engine, TrtError};
use ppocr_rs::buckets::{MAX_LAZY, MAX_LAZY_DET, Shape, ShapeSlots};

use super::detect::{TrunkRun, finite_best, finite_rows};
use super::embed::{Rows, Serving, tail_of};
use super::engine_json::{EngineRecord, ShapeRange};
use super::trunk::{CHANNELS, bind_error};
use crate::models::metrics::ShapeLoads;
use crate::models::non_finite::NonFinite;
use crate::models::rows::{BestRows, RowsRun};
use crate::models::wired::fault;

/// Device bytes one execution context of a range engine holds with the CUDA graph captured from
/// it and its session's own small buffers, outside TensorRT's allocator (whose allocations, the
/// context's own included, are leased as they are made). No API reports them, so they are measured
/// (`trt_ocr_range_device`, RTX A6000, TensorRT 11.5, the FP32 OCR engines, the driver's free
/// memory read at its 2 MiB granularity): 33 recogniser contexts took 60 MiB (1.8 MiB each), 40
/// detector contexts 108 MiB (2.7 MiB each). Rounded up to 4 MiB.
pub const CONTEXT_BYTES: u64 = 4 << 20;

/// What a range engine's record says of its one range profile, and what is served from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangePlan {
    /// What the rows are: the detector's map or the recogniser's probabilities.
    pub kind: Rows,
    /// The range of input shapes.
    pub range: ShapeRange,
    /// The profile's index in the engine.
    pub profile: u32,
    /// The engine's name for its input.
    pub input: String,
    /// The engine's name for its output.
    pub output: String,
    /// The values of one row.
    pub channels: usize,
    /// The rows of one image at the range's largest shape.
    pub max_rows: usize,
    /// The largest batch.
    pub max_batch: usize,
    /// The scratch of a context of the profile (`getDeviceMemorySizeForProfileV2`).
    pub scratch: u64,
    /// The shapes whose sessions are made at load and never dropped.
    pub warm: Vec<(usize, usize)>,
}

impl RangePlan {
    /// The plan of `record`'s engine serving `serving` at batches up to `max_batch`.
    ///
    /// # Errors
    ///
    /// The text of the refusal: `serving` does not ask for one true range, the engine has no
    /// profile of it at these batches, more than one output or another role, an output that is not
    /// `[max_batch, rows, C]` at the ceiling, or a warm shape the range does not serve.
    pub fn of(record: &EngineRecord, serving: &Serving, max_batch: usize) -> Result<Self, String> {
        let kind = serving.kind;
        let range = match serving.profiles[..] {
            [range] if range.only().is_none() => range,
            _ => {
                return Err(format!(
                    "a range session serves one range profile, {} were asked for",
                    serving.profiles.len()
                ));
            }
        };
        let (index, profile) = record
            .profiles
            .iter()
            .enumerate()
            .find(|(_, p)| p.shapes == range)
            .ok_or_else(|| format!("the engine has no profile of the range {range}"))?;
        if profile.min > 1 || usize::try_from(profile.max) != Ok(max_batch) {
            return Err(format!(
                "the profile of {range} serves batches {} to {}, the model 1 to {max_batch}",
                profile.min, profile.max
            ));
        }
        let ([input], [output]) = (&record.inputs[..], &record.outputs[..]) else {
            return Err(format!(
                "the engine has {} inputs and {} outputs, a {} network has one of each",
                record.inputs.len(),
                record.outputs.len(),
                kind.role()
            ));
        };
        if output.role != kind.role() {
            return Err(format!(
                "output {} fills role {:?}, a {} network's is {:?}",
                output.name,
                output.role,
                kind.role(),
                kind.role()
            ));
        }
        let resolved = profile
            .outputs
            .iter()
            .find(|(name, _)| *name == output.name)
            .map(|(_, shape)| shape.as_slice());
        let sized = |v: i64| usize::try_from(v).ok().filter(|v| *v > 0);
        let (max_rows, channels) = match resolved {
            Some(&[batch, rows, c]) if batch == profile.max => sized(rows).zip(sized(c)),
            _ => None,
        }
        .ok_or_else(|| {
            format!(
                "output {} resolves to {resolved:?} at the range's largest shape, not [{max_batch}, rows, C]",
                output.name
            )
        })?;
        let plan = Self {
            kind,
            range,
            profile: index as u32,
            input: input.name.clone(),
            output: output.name.clone(),
            channels,
            max_rows,
            max_batch,
            scratch: profile.device_memory_bytes.unsigned_abs(),
            warm: serving.warm.clone(),
        };
        for &hw in &plan.warm {
            plan.shape_of(hw)?;
        }
        Ok(plan)
    }

    /// The slot of the input shape `(h, w)`.
    ///
    /// # Errors
    ///
    /// The refusal naming the shape and the range: a shape outside the range, or a detector side
    /// that is not a multiple of 32.
    pub fn shape_of(&self, (h, w): (usize, usize)) -> Result<Shape, String> {
        let range = self.range;
        if !range.contains((h, w)) {
            return Err(format!(
                "the input shape {h}x{w} is outside the range {range} the engine was built for"
            ));
        }
        match self.kind {
            Rows::Map => Shape::det(h, w),
            Rows::Probabilities => Shape::rec(w),
            Rows::Embedding | Rows::Slots => {
                return Err(format!(
                    "a {} network has no range engine",
                    self.kind.role()
                ));
            }
        }
        .map_err(|e| format!("the input shape {h}x{w} is not one of the range {range}: {e}"))
    }

    /// The most lazy `(shape, batch)` keys held beyond the warm shapes.
    #[must_use]
    pub fn max_lazy(&self) -> usize {
        if self.kind == Rows::Map {
            MAX_LAZY_DET
        } else {
            MAX_LAZY
        }
    }

    /// How a session of the engine reads its rows back: an FP32 recogniser by a pageable copy (its
    /// product read is the best class of each row, taken on the card, so a pinned block of
    /// `classes` probabilities per step at the ceiling would be held for nothing), every other
    /// through the shared pinned block, with the guard's flags.
    #[must_use]
    pub fn read_mode(&self, guard: bool) -> ReadMode {
        if self.kind == Rows::Probabilities && !guard {
            ReadMode::Pageable
        } else {
            ReadMode::Pinned
        }
    }

    /// The buffers every session of the engine shares, sized for the range's largest shape and
    /// batch: the arena (the output, the engine's scratch), the input and the read-back block.
    ///
    /// # Errors
    ///
    /// The text of a layout refused.
    pub fn ceiling(&self, guard: bool) -> Result<SharedSizes, String> {
        let tail = tail_of(self.kind, (self.max_rows, self.channels))?;
        let (h, w) = self.range.max;
        let trunk = RangeTrunk::planned(self, self.max_rows);
        let spec = ShapeSpec {
            tail: &tail,
            input_bytes: CHANNELS * h * w,
        };
        let layout =
            TrunkLayout::plan(&[spec], &trunk, self.max_batch).map_err(|e| e.to_string())?;
        let flags = if guard { 4 * self.max_batch } else { 0 };
        let read = match self.read_mode(guard) {
            ReadMode::Pinned => self.max_rows * self.channels * 4 * self.max_batch + flags,
            ReadMode::Pageable => 0,
        };
        Ok(SharedSizes::of(&layout, read))
    }

    /// The most execution contexts the engine holds: one per batch of each warm shape, one per
    /// lazy key up to the cap, and the one a new key is made with before the least recently used
    /// key gives its own back ([`ShapeSlots::get_or_make`] makes, then drops).
    #[must_use]
    pub fn max_contexts(&self) -> u64 {
        (self.warm.len() * self.max_batch + self.max_lazy() + 1) as u64
    }

    /// The device bytes of the engine's sessions: the shared arena and input, and for each context
    /// the engine may hold ([`Self::max_contexts`]) its device memory and graph
    /// ([`CONTEXT_BYTES`]), its session's one-byte tail input and, with the guard, its flags.
    /// Computed from the record alone, before the engine is deserialized.
    ///
    /// # Errors
    ///
    /// As [`Self::ceiling`].
    pub fn lease(&self, guard: bool) -> Result<u64, String> {
        let shared = self.ceiling(guard)?;
        let flags = if guard { 4 * self.max_batch as u64 } else { 0 };
        Ok(shared.arena + shared.input as u64 + self.max_contexts() * (CONTEXT_BYTES + 1 + flags))
    }
}

/// One execution context kept to ask a range engine for its output's rows at a shape.
pub struct RangeProbe {
    context: Context,
}

impl RangeProbe {
    /// A probe of `engine` on the profile of `plan`, switched on `stream` (the raw `CUstream` the
    /// sessions run on, that of the range's buffers: they are allocated before the probe is made).
    ///
    /// # Errors
    ///
    /// [`LoadError::Vram`] when the governor refused the context's memory; otherwise TensorRT made
    /// no context or refused the profile.
    pub fn new(engine: &Engine, plan: &RangePlan, stream: u64) -> Result<Self, LoadError> {
        engine.workspace_allocated();
        let mut context = Context::new_user_managed(engine)?;
        context.set_profile(plan.profile, stream)?;
        Ok(Self { context })
    }

    /// The rows of one image of the output at `(h, w)`.
    ///
    /// # Errors
    ///
    /// The text of the refusal: TensorRT refused the shape, or the output did not resolve to
    /// `[1, rows, C]` with the record's channels and no more rows than at the ceiling.
    pub fn rows(&mut self, plan: &RangePlan, hw: (usize, usize)) -> Result<usize, String> {
        resolve_rows(&mut self.context, plan, hw, 1)
    }
}

/// Sets the input of `context` to `batch` images of `hw` and reads the rows the output resolves to,
/// held to the plan: rank 3, the batch asked, the record's channels, rows inside the ceiling.
fn resolve_rows(
    context: &mut Context,
    plan: &RangePlan,
    (h, w): (usize, usize),
    batch: usize,
) -> Result<usize, String> {
    let dims = [batch as i64, CHANNELS as i64, h as i64, w as i64];
    context
        .set_input_shape(&plan.input, &dims)
        .map_err(|e| e.to_string())?;
    let shape = context
        .tensor_shape(&plan.output)
        .map_err(|e| e.to_string())?;
    let rows = match shape[..] {
        [b, rows, c]
            if usize::try_from(b) == Ok(batch) && usize::try_from(c) == Ok(plan.channels) =>
        {
            usize::try_from(rows)
                .ok()
                .filter(|r| (1..=plan.max_rows).contains(r))
        }
        _ => None,
    };
    rows.ok_or_else(|| {
        format!(
            "output {} resolves to {shape:?} at {batch} x {h}x{w}; the record says [{batch}, rows, {}] with at most {} rows",
            plan.output, plan.channels, plan.max_rows
        )
    })
}

/// The execution contexts of a range engine that no session holds, on the engine's range profile
/// (module docs). Clones share the pool.
#[derive(Clone, Default)]
pub struct ContextPool(Arc<Mutex<Vec<Context>>>);

impl ContextPool {
    fn idle(&self) -> std::sync::MutexGuard<'_, Vec<Context>> {
        // Every update is one push or pop, so a panic elsewhere leaves the list whole.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A context of `engine` on the profile of `plan`, switched on `stream` when it is created: an
    /// idle one, else a new one.
    ///
    /// # Errors
    ///
    /// TensorRT made no context or refused the profile.
    fn take(&self, engine: &Engine, plan: &RangePlan, stream: u64) -> Result<Context, TrtError> {
        let idle = self.idle().pop();
        if let Some(context) = idle {
            return Ok(context);
        }
        let mut context = Context::new_user_managed(engine)?;
        context.set_profile(plan.profile, stream)?;
        Ok(context)
    }

    fn give(&self, contexts: impl IntoIterator<Item = Context>) {
        self.idle().extend(contexts);
    }

    /// The contexts no session holds.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.idle().len()
    }
}

/// One shape of a range engine as the trunk of a session (module docs).
pub struct RangeTrunk {
    // Field order is drop order: the contexts go before the engine they were made from.
    contexts: HashMap<usize, Context>,
    pool: ContextPool,
    shape: [ShapeProfile; 1],
    hw: (usize, usize),
    plan: RangePlan,
    engine: Option<Engine>,
}

impl std::fmt::Debug for RangeTrunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeTrunk")
            .field("hw", &self.hw)
            .field("contexts", &self.contexts.len())
            .finish_non_exhaustive()
    }
}

impl RangeTrunk {
    fn build(
        plan: &RangePlan,
        (hw, rows): ((usize, usize), usize),
        (engine, pool): (Option<Engine>, ContextPool),
    ) -> Self {
        let output = TrunkOutput {
            name: plan.output.clone(),
            map: BufferId(0),
            bytes_per_image: (rows * plan.channels * 4) as u64,
        };
        Self {
            contexts: HashMap::new(),
            pool,
            shape: [ShapeProfile {
                min_batch: 1,
                max_batch: plan.max_batch,
                input_bytes_per_image: CHANNELS * hw.0 * hw.1,
                outputs: vec![output],
            }],
            hw,
            plan: plan.clone(),
            engine,
        }
    }

    /// The range's largest shape with `rows` rows, for the layout of the shared buffers: it has no
    /// engine and binds nothing.
    fn planned(plan: &RangePlan, rows: usize) -> Self {
        Self::build(plan, (plan.range.max, rows), (None, ContextPool::default()))
    }

    /// The shape `hw` of `engine`, whose output has `rows` rows there ([`RangeProbe::rows`]), its
    /// contexts taken from `pool` and given back to it when the trunk is dropped.
    #[must_use]
    pub fn at(
        (engine, pool): (Engine, &ContextPool),
        plan: &RangePlan,
        hw: (usize, usize),
        rows: usize,
    ) -> Self {
        Self::build(plan, (hw, rows), (Some(engine), pool.clone()))
    }

    /// The rows of one image of the output at this shape.
    #[must_use]
    pub fn rows(&self) -> usize {
        (self.shape[0].outputs[0].bytes_per_image / 4) as usize / self.plan.channels
    }

    fn context(&self, batch: usize, stream: u64, at: &Bindings) -> Result<Context, LoadError> {
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| LoadError::Failed("a planned trunk has no engine".to_owned()))?;
        let [output] = at.outputs[..] else {
            return Err(LoadError::Failed(format!(
                "{} output addresses, the engine has one output",
                at.outputs.len()
            )));
        };
        let mut context = self.pool.take(engine, &self.plan, stream)?;
        let rows =
            resolve_rows(&mut context, &self.plan, self.hw, batch).map_err(LoadError::Failed)?;
        if rows != self.rows() {
            return Err(LoadError::Failed(format!(
                "the output has {rows} rows at a batch of {batch} and {} at a batch of 1",
                self.rows()
            )));
        }
        context.set_tensor_address(&self.plan.input, at.input)?;
        context.set_tensor_address(&self.plan.output, output)?;
        context.set_device_memory(at.scratch, self.plan.scratch)?;
        Ok(context)
    }
}

impl Drop for RangeTrunk {
    fn drop(&mut self) {
        // The session drops its graphs before its trunk: no graph captured from these contexts is
        // left when they are bound again.
        self.pool
            .give(self.contexts.drain().map(|(_, context)| context));
    }
}

impl Trunk for RangeTrunk {
    fn shapes(&self) -> &[ShapeProfile] {
        &self.shape
    }

    fn scratch_bytes(&self) -> u64 {
        self.plan.scratch
    }

    fn bind(&mut self, key: ContextKey, at: &Bindings, stream: u64) -> Result<(), TrunkError> {
        let bound = if key.shape == 0 {
            self.context(key.batch, stream, at)
        } else {
            Err(LoadError::Failed(
                "a range trunk serves one shape".to_owned(),
            ))
        };
        let context = bound.map_err(|e| bind_error(key, e))?;
        self.contexts.insert(key.batch, context);
        Ok(())
    }

    fn enqueue(&mut self, key: ContextKey, stream: u64) -> Result<(), TrunkError> {
        let failed = |reason: String| TrunkError::Enqueue { key, reason };
        let context = self
            .contexts
            .get_mut(&key.batch)
            .filter(|_| key.shape == 0)
            .ok_or_else(|| failed("no context was bound".to_owned()))?;
        context.enqueue(stream).map_err(|e| failed(e.to_string()))
    }
}

/// Makes the session of one shape of a range engine in the engine's shared buffers: at every batch
/// `1..=max_batch`, or at one batch alone.
pub trait MakeShape: Send {
    /// The session of `(h, w)`, its one shape: every batch bound and captured, or the batch
    /// `only_batch` alone, when it names one, bound and not yet run (its second run captures it).
    ///
    /// # Errors
    ///
    /// [`LoadError::Vram`] when the governor refused the engine memory; otherwise the engine's or
    /// the session's refusal.
    fn make(
        &mut self,
        hw: (usize, usize),
        only_batch: Option<usize>,
    ) -> Result<Box<dyn TrunkRun>, LoadError>;
}

/// A range engine's sessions as the family's rows run reads them (module docs).
pub struct RangeRows {
    // Field order is drop order: the sessions go before the maker, which holds the engine.
    warm: Vec<(Shape, Box<dyn TrunkRun>)>,
    lazy: ShapeSlots<Box<dyn TrunkRun>, (Shape, usize)>,
    maker: Box<dyn MakeShape>,
    plan: Arc<RangePlan>,
    non_finite: NonFinite,
    loads: ShapeLoads,
}

impl RangeRows {
    /// The sessions of `plan`'s engine made by `maker`, the warm shapes made now; the images that
    /// fail as not finite are counted in `non_finite`, the calls that make a lazy key in `loads`.
    ///
    /// # Errors
    ///
    /// A warm shape's session could not be made.
    pub fn new(
        mut maker: Box<dyn MakeShape>,
        plan: Arc<RangePlan>,
        (non_finite, loads): (NonFinite, ShapeLoads),
    ) -> Result<Self, LoadError> {
        let mut warm = Vec::with_capacity(plan.warm.len());
        for &hw in &plan.warm {
            let shape = plan.shape_of(hw).map_err(LoadError::Failed)?;
            warm.push((shape, maker.make(hw, None)?));
        }
        Ok(Self {
            warm,
            lazy: ShapeSlots::new([]),
            maker,
            plan,
            non_finite,
            loads,
        })
    }

    /// The warm shapes, held at every batch.
    #[must_use]
    pub fn warm(&self) -> Vec<Shape> {
        self.warm.iter().map(|(shape, _)| *shape).collect()
    }

    /// The lazy `(shape, batch)` keys held.
    #[must_use]
    pub fn lazy(&self) -> Vec<(Shape, usize)> {
        self.lazy.shapes()
    }

    /// The session of the input `trailing` (`[3, h, w]`) for a batch of `batch`: a warm shape's, or
    /// the lazy key's, made at that batch when it is not held, and whether it was made now.
    fn session(
        &mut self,
        trailing: &[i64],
        batch: usize,
    ) -> Result<(&mut dyn TrunkRun, bool), Fault> {
        let hw = match trailing {
            [3, h, w] => (
                usize::try_from(*h).unwrap_or(0),
                usize::try_from(*w).unwrap_or(0),
            ),
            other => {
                return Err(Fault::Failed(format!(
                    "an input of shape {other:?}, a trunk session takes [3, h, w]"
                )));
            }
        };
        let shape = self.plan.shape_of(hw).map_err(Fault::Failed)?;
        if batch == 0 || batch > self.plan.max_batch {
            return Err(Fault::Failed(format!(
                "a batch of {batch} at {}x{}; the engine's range {} serves batches 1 to {}",
                hw.0, hw.1, self.plan.range, self.plan.max_batch
            )));
        }
        if let Some(at) = self.warm.iter().position(|(warm, _)| *warm == shape) {
            return Ok((self.warm[at].1.as_mut(), false));
        }
        let maker = &mut self.maker;
        let mut made = false;
        let session = self.lazy.get_or_make((shape, batch), || {
            made = true;
            maker.make(hw, Some(batch)).map_err(|e| fault(&e))
        })?;
        Ok((session.as_mut(), made))
    }

    /// Runs `run` on the session of the input `trailing` for a batch of `batch`, counting a call
    /// that made its session as a shape load: the seconds are the making's and the run's.
    fn run_at<T>(
        &mut self,
        trailing: &[i64],
        batch: usize,
        run: impl FnOnce(&mut dyn TrunkRun) -> Result<T, Fault>,
    ) -> Result<T, Fault> {
        let started = Instant::now();
        let (session, made) = self.session(trailing, batch)?;
        let out = run(session);
        if made {
            self.loads.record(started.elapsed());
        }
        out
    }
}

impl RowsRun for RangeRows {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let read = self.run_at(trailing, batch, |session| session.run(0, batch, parts))?;
        finite_rows(&self.non_finite, read, (batch, parts))
    }

    /// The best class of every row, taken on the card: the OCR recogniser's read.
    fn best_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<BestRows>, Fault> {
        let channels = self.plan.channels;
        let read = self.run_at(trailing, batch, |session| {
            session.run_best(0, batch, parts, channels)
        })?;
        finite_best(&self.non_finite, read, (batch, parts)).map(Some)
    }
}

#[cfg(test)]
pub(crate) mod tests;
