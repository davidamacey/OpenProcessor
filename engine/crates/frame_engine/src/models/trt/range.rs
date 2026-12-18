//! A range engine's sessions (plan 29 section 3.5): one TensorRT engine whose one optimisation
//! profile is a range of input shapes, served at every shape of the range from one arena.
//!
//! - [`RangePlan`]: what the engine's record says of the range (the profile, the channels of a row,
//!   the rows and batch at the ceiling, the scratch) and the check of a shape asked: inside the
//!   range, and for the detector each side a multiple of 32, which a profile cannot say.
//! - [`RangeProbe`]: one execution context kept to ask the engine for the rows of its output at a
//!   shape (`IExecutionContext::getTensorShape`, once every input shape is set).
//! - [`RangeTrunk`]: the [`Trunk`] of one shape. Each batch gets its own execution context when the
//!   session binds it, held to the rows the probe read.
//! - [`RangeRows`]: the [`RowsRun`] of the engine. The sessions of the warm shapes are made at load
//!   and never dropped; any other shape of the range is made on its first call and kept up to the
//!   caps of [`ppocr_rs::buckets`] (the least recently used lazy shape goes first), the same slots
//!   and caps as the `rust` executor's `ShapeSessions`. A shape outside the range, a detector side
//!   that is not a multiple of 32 or a batch past the largest fails the call naming both.
//!
//! Every session of the engine shares one arena, one input buffer and one read-back block, sized
//! once for the range's largest shape and batch ([`RangePlan::ceiling`]); they run one after
//! another on the runtime's one stream.
//!
//! Docs read (TensorRT 11.5): developer guide, "Working with Dynamic Shapes" (a dimension built as
//! `-1` takes any extent inside the profile's `min..=max`; `setInputShape` after
//! `setOptimizationProfileAsync`, before `enqueueV3`); `NvInferRuntime.h`
//! `IExecutionContext::getTensorShape` (an output's dimensions are resolved once every input shape
//! is set) and `ICudaEngine::getDeviceMemorySizeForProfileV2` (the scratch of a context of the
//! profile at its largest shapes: one range serves every context that does not run concurrently);
//! "Optimizing TensorRT Performance", CUDA Graphs (a graph is valid for the shapes and addresses
//! it was captured with; one execution context per captured graph).

use std::collections::HashMap;
use std::sync::Arc;

use gpu_nn::net::BufferId;
use gpu_nn::net::cuda::{
    Bindings, ContextKey, DeviceSource, ReadMode, ShapeProfile, ShapeSpec, SharedSizes, Trunk,
    TrunkError, TrunkLayout, TrunkOutput,
};
use gpu_runtime::Fault;
use gpu_trt::{Context, Engine, TrtError};
use ppocr_rs::buckets::{MAX_LAZY, MAX_LAZY_DET, Shape, ShapeSlots};

use super::detect::{TrunkRun, finite_best, finite_rows};
use super::embed::{Rows, Serving, tail_of};
use super::engine_json::{EngineRecord, ShapeRange};
use super::trunk::CHANNELS;
use crate::models::non_finite::NonFinite;
use crate::models::rows::{BestRows, RowsRun};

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

    /// The most lazy shapes held beyond the warm ones.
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

    /// The device bytes of the engine's sessions: the shared arena and input, and for each session
    /// held (the warm ones and the lazy cap) its own one-byte tail input and, with the guard, its
    /// flags. Computed from the record alone, before the engine is deserialized.
    ///
    /// # Errors
    ///
    /// As [`Self::ceiling`].
    pub fn lease(&self, guard: bool) -> Result<u64, String> {
        let shared = self.ceiling(guard)?;
        let flags = if guard { 4 * self.max_batch as u64 } else { 0 };
        let held = (self.warm.len() + self.max_lazy()) as u64;
        Ok(shared.arena + shared.input as u64 + held * (1 + flags))
    }
}

/// One execution context kept to ask a range engine for its output's rows at a shape.
pub struct RangeProbe {
    context: Context,
}

impl RangeProbe {
    /// A probe of `engine` on the profile of `plan`, switched on `stream` (the raw `CUstream` the
    /// sessions run on).
    ///
    /// # Errors
    ///
    /// TensorRT made no context or refused the profile.
    pub fn new(engine: &Engine, plan: &RangePlan, stream: u64) -> Result<Self, TrtError> {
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

/// One shape of a range engine as the trunk of a session (module docs).
pub struct RangeTrunk {
    // Field order is drop order: the contexts go before the engine they were made from.
    contexts: HashMap<usize, Context>,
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
    fn build(plan: &RangePlan, hw: (usize, usize), rows: usize, engine: Option<Engine>) -> Self {
        let output = TrunkOutput {
            name: plan.output.clone(),
            map: BufferId(0),
            bytes_per_image: (rows * plan.channels * 4) as u64,
        };
        Self {
            contexts: HashMap::new(),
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
        Self::build(plan, plan.range.max, rows, None)
    }

    /// The shape `hw` of `engine`, whose output has `rows` rows there ([`RangeProbe::rows`]).
    #[must_use]
    pub fn at(engine: Engine, plan: &RangePlan, hw: (usize, usize), rows: usize) -> Self {
        Self::build(plan, hw, rows, Some(engine))
    }

    /// The rows of one image of the output at this shape.
    #[must_use]
    pub fn rows(&self) -> usize {
        (self.shape[0].outputs[0].bytes_per_image / 4) as usize / self.plan.channels
    }

    fn context(&self, batch: usize, stream: u64, at: &Bindings) -> Result<Context, String> {
        let engine = self
            .engine
            .as_ref()
            .ok_or("a planned trunk has no engine")?;
        let [output] = at.outputs[..] else {
            return Err(format!(
                "{} output addresses, the engine has one output",
                at.outputs.len()
            ));
        };
        let refused = |e: TrtError| e.to_string();
        let mut context = Context::new_user_managed(engine).map_err(refused)?;
        context
            .set_profile(self.plan.profile, stream)
            .map_err(refused)?;
        let rows = resolve_rows(&mut context, &self.plan, self.hw, batch)?;
        if rows != self.rows() {
            return Err(format!(
                "the output has {rows} rows at a batch of {batch} and {} at a batch of 1",
                self.rows()
            ));
        }
        context
            .set_tensor_address(&self.plan.input, at.input)
            .map_err(refused)?;
        context
            .set_tensor_address(&self.plan.output, output)
            .map_err(refused)?;
        context
            .set_device_memory(at.scratch, self.plan.scratch)
            .map_err(refused)?;
        Ok(context)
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
            Err("a range trunk serves one shape".to_owned())
        };
        let context = bound.map_err(|reason| TrunkError::Bind { key, reason })?;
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

/// Makes the session of one shape of a range engine: every batch `1..=max_batch` of it, in the
/// engine's shared buffers.
pub trait MakeShape: Send {
    /// The session of `(h, w)`, its one shape.
    ///
    /// # Errors
    ///
    /// The engine's or the session's refusal.
    fn make(&mut self, hw: (usize, usize)) -> Result<Box<dyn TrunkRun>, Fault>;
}

/// A range engine's sessions as the family's rows run reads them (module docs).
pub struct RangeRows {
    // Field order is drop order: the sessions go before the maker, which holds the engine.
    slots: ShapeSlots<Box<dyn TrunkRun>>,
    maker: Box<dyn MakeShape>,
    plan: Arc<RangePlan>,
    non_finite: NonFinite,
}

impl RangeRows {
    /// The sessions of `plan`'s engine made by `maker`, the warm shapes made now; the images that
    /// fail as not finite are counted in `non_finite`.
    ///
    /// # Errors
    ///
    /// A warm shape's session could not be made.
    pub fn new(
        mut maker: Box<dyn MakeShape>,
        plan: Arc<RangePlan>,
        non_finite: NonFinite,
    ) -> Result<Self, Fault> {
        let mut warm = Vec::with_capacity(plan.warm.len());
        for &hw in &plan.warm {
            let shape = plan.shape_of(hw).map_err(Fault::Failed)?;
            warm.push((shape, maker.make(hw)?));
        }
        Ok(Self {
            slots: ShapeSlots::new(warm),
            maker,
            plan,
            non_finite,
        })
    }

    /// The shapes held, the warm ones first.
    #[must_use]
    pub fn held(&self) -> Vec<Shape> {
        self.slots.shapes()
    }

    /// The session of the input `trailing` (`[3, h, w]`) for a batch of `batch`, made when it is
    /// not held.
    fn session(&mut self, trailing: &[i64], batch: usize) -> Result<&mut Box<dyn TrunkRun>, Fault> {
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
        let maker = &mut self.maker;
        self.slots.get_or_make(shape, || maker.make(hw))
    }
}

impl RowsRun for RangeRows {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let read = self.session(trailing, batch)?.run(0, batch, parts)?;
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
        let read = self
            .session(trailing, batch)?
            .run_best(0, batch, parts, channels)?;
        finite_best(&self.non_finite, read, (batch, parts)).map(Some)
    }
}

#[cfg(test)]
mod tests;
