//! A TensorRT stand-in for card-free tests (the pattern of `gpu_runtime::fake`): [`FakeTrt`] implements
//! [`TrtApi`] at the level of the C shim, so [`crate::Runtime`], [`crate::Engine`], [`crate::Context`]
//! and the callbacks run exactly as over the real library.
//!
//! What it emulates of TensorRT 11.5: plans registered by their bytes (an unknown plan is refused with
//! `kINVALID_ARGUMENT`); deserialization allocating the plan's weights through the runtime's GPU
//! allocator and failing with `kFAILED_ALLOCATION` on null; an execution context allocating its
//! persistent memory the same way, when `FakeTrt::context_memory` says it has any; profile, shape
//! and name checks reported through the error recorder; the weights freed through the allocator when
//! the engine is destroyed, a context's memory when the context is; an allocation that misses the
//! alignment asked for is a violation.
//! It also records every create, destroy and enqueue, and any use of a destroyed handle or any destroy
//! out of TensorRT's order as a [`FakeEvent::Violation`].

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::TrtApi;
use crate::engine::{DataType, IoMode, ProfileShape, TensorFormat};
use crate::errors::ErrorCode;
use crate::ffi::{Callbacks, RawContext, RawEngine, RawRuntime, Shim, ShimSource};
use crate::library::TrtVersion;
use crate::runtime::{Logger, Severity};

/// One IO tensor of a fake plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakeTensor {
    /// Name.
    pub name: String,
    /// Input or output.
    pub mode: IoMode,
    /// Element type.
    pub dtype: DataType,
    /// Shape with `-1` for dynamic dimensions.
    pub shape: Vec<i64>,
    /// Layout (the same under every profile).
    pub format: TensorFormat,
}

/// One optimisation profile of a fake plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakeProfile {
    /// Every input's bounds.
    pub inputs: Vec<ProfileShape>,
    /// `getDeviceMemorySizeForProfileV2`.
    pub device_memory: u64,
}

/// What a registered plan deserializes to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakePlan {
    /// IO tensors in TensorRT's order.
    pub tensors: Vec<FakeTensor>,
    /// Optimisation profiles.
    pub profiles: Vec<FakeProfile>,
    /// Sizes of the device allocations deserialization makes through the allocator.
    pub weights: Vec<u64>,
    /// The alignment those allocations ask for (TensorRT 11.5 asked 512 on the card).
    pub weight_alignment: u64,
}

/// How an output's second extent (its rows) follows the first input's `[batch, channels, h, w]`: what
/// the network behind a real engine does, declared to the fake for an engine built with a range
/// profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FakeRows {
    /// One row per pixel: `h * w`.
    Area,
    /// One row per `divisor` columns: `w / divisor`.
    WidthOver(i64),
}

impl FakeRows {
    fn of(self, input: &[i64]) -> Option<i64> {
        match (self, input) {
            (Self::Area, [_, _, h, w]) => Some(h * w),
            (Self::WidthOver(divisor), [_, _, _, w]) if divisor > 0 => Some(w / divisor),
            _ => None,
        }
    }
}

/// A call `FakeTrt::fail_next` can make fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FakeCall {
    /// `createInferRuntime_INTERNAL`.
    RuntimeCreate,
    /// `deserializeCudaEngine`.
    Deserialize,
    /// `createExecutionContext`.
    ContextCreate,
    /// `setOptimizationProfileAsync`.
    SetProfile,
    /// `setDeviceMemoryV2` (reports through the recorder only; the call returns nothing).
    SetDeviceMemory,
    /// `enqueueV3`.
    Enqueue,
}

/// What the fake saw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FakeEvent {
    /// A runtime was created (its index).
    RuntimeCreated(usize),
    /// A runtime was destroyed.
    RuntimeDestroyed(usize),
    /// An engine was deserialized.
    EngineCreated(usize),
    /// An engine was destroyed.
    EngineDestroyed(usize),
    /// A context was created.
    ContextCreated(usize),
    /// A context was destroyed.
    ContextDestroyed(usize),
    /// `enqueueV3` ran with this state.
    Enqueued {
        /// The context.
        context: usize,
        /// The stream.
        stream: u64,
        /// The profile.
        profile: i32,
        /// Bound addresses, by name, sorted.
        addresses: Vec<(String, u64)>,
        /// Input shapes, by name, sorted.
        shapes: Vec<(String, Vec<i64>)>,
        /// The scratch range.
        scratch: Option<(u64, i64)>,
    },
    /// Something TensorRT would treat as undefined behaviour: a destroyed handle used, or an object
    /// destroyed before what it made.
    Violation(String),
}

struct RuntimeEntry {
    callbacks: Callbacks,
    alive: bool,
}

struct EngineEntry {
    runtime: usize,
    plan: FakePlan,
    allocations: Vec<u64>,
    alive: bool,
}

struct ContextEntry {
    engine: usize,
    profile: i32,
    shapes: HashMap<String, Vec<i64>>,
    addresses: HashMap<String, u64>,
    scratch: Option<(u64, i64)>,
    memory: Option<u64>,
    alive: bool,
}

#[derive(Default)]
struct State {
    plans: Vec<(Vec<u8>, FakePlan)>,
    rows: HashMap<String, FakeRows>,
    failures: HashMap<FakeCall, (ErrorCode, String)>,
    context_bytes: u64,
    runtimes: Vec<RuntimeEntry>,
    engines: Vec<EngineEntry>,
    contexts: Vec<ContextEntry>,
    events: Vec<FakeEvent>,
}

/// The fake TensorRT (module docs).
#[derive(Clone)]
pub struct FakeTrt {
    version: TrtVersion,
    shim: Arc<FakeShim>,
}

impl Default for FakeTrt {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for FakeTrt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeTrt")
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

impl FakeTrt {
    /// A fake at the vendored version whose messages go nowhere.
    pub fn new() -> Self {
        Self::with_logger(Logger::new(|_, _| {}))
    }

    /// A fake at the vendored version whose one logger (the real library's: TensorRT keeps the first
    /// logger it is given) is `logger`.
    pub fn with_logger(logger: Logger) -> Self {
        Self {
            version: TrtVersion::vendored(),
            shim: Arc::new(FakeShim(Mutex::default(), logger)),
        }
    }

    /// `plan` deserializes to `fake`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn add_plan(&self, plan: &[u8], fake: FakePlan) {
        self.shim.state().plans.push((plan.to_vec(), fake));
    }

    /// The rows of the output `tensor` follow the first input's shape by `rule` once every input
    /// shape is set (`getTensorShape` on a context); without a rule a dynamic extent after the batch
    /// stays `-1`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn resolve_rows(&self, tensor: &str, rule: FakeRows) {
        self.shim.state().rows.insert(tensor.to_owned(), rule);
    }

    /// Every context made from now on allocates `bytes` of persistent memory through the runtime's
    /// GPU allocator, as TensorRT 11.5 does (2,048 bytes on the card for the OCR detector), freed
    /// with the context.
    #[cfg(any(test, feature = "test-support"))]
    pub fn context_memory(&self, bytes: u64) {
        self.shim.state().context_bytes = bytes;
    }

    /// The next `call` fails, reporting `code` and `description` through the error recorder.
    #[cfg(any(test, feature = "test-support"))]
    pub fn fail_next(&self, call: FakeCall, code: ErrorCode, description: &str) {
        self.shim
            .state()
            .failures
            .insert(call, (code, description.to_owned()));
    }

    /// Every event so far.
    pub fn events(&self) -> Vec<FakeEvent> {
        self.shim.state().events.clone()
    }
}

impl ShimSource for FakeTrt {
    fn shim(&self) -> Arc<dyn Shim> {
        Arc::clone(&self.shim) as Arc<dyn Shim>
    }
}

impl TrtApi for FakeTrt {
    fn version(&self) -> TrtVersion {
        self.version
    }
}

struct FakeShim(Mutex<State>, Logger);

fn c(text: &str) -> CString {
    CString::new(text.replace('\0', " ")).unwrap_or_default()
}

impl FakeShim {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    fn violation(&mut self, what: String) {
        self.events.push(FakeEvent::Violation(what));
    }

    fn report(&self, runtime: usize, code: ErrorCode, description: &str) {
        if let Some(rt) = self.runtimes.get(runtime) {
            rt.callbacks.report_error(code.raw(), &c(description));
        }
    }

    /// Reports and consumes a planned failure of `call`.
    fn planned_failure(&mut self, runtime: usize, call: FakeCall) -> bool {
        match self.failures.remove(&call) {
            Some((code, description)) => {
                self.report(runtime, code, &description);
                true
            }
            None => false,
        }
    }

    fn engine(&mut self, raw: &RawEngine) -> Option<&EngineEntry> {
        let index = raw.index();
        match self.engines.get(index) {
            Some(e) if e.alive && self.runtimes.get(e.runtime).is_some_and(|r| r.alive) => {
                self.engines.get(index)
            }
            _ => {
                self.violation(format!(
                    "engine {index} used after it or its runtime was destroyed"
                ));
                None
            }
        }
    }

    fn context_index(&mut self, raw: &RawContext) -> Option<usize> {
        let index = raw.index();
        let ok = self
            .contexts
            .get(index)
            .is_some_and(|c| c.alive && self.engines.get(c.engine).is_some_and(|e| e.alive));
        if ok {
            Some(index)
        } else {
            self.violation(format!(
                "context {index} used after it or its engine was destroyed"
            ));
            None
        }
    }

    fn runtime_of_context(&self, index: usize) -> usize {
        self.engines[self.contexts[index].engine].runtime
    }

    fn input_bounds(&self, context: usize, name: &str) -> Option<ProfileShape> {
        let ctx = &self.contexts[context];
        let plan = &self.engines[ctx.engine].plan;
        let profile = plan.profiles.get(usize::try_from(ctx.profile).ok()?)?;
        profile.inputs.iter().find(|p| p.name == name).cloned()
    }
}

impl Shim for FakeShim {
    fn logger(&self) -> Logger {
        self.1.clone()
    }

    fn runtime_create(&self, callbacks: &Callbacks) -> Option<RawRuntime> {
        let mut s = self.state();
        if let Some((code, description)) = s.failures.remove(&FakeCall::RuntimeCreate) {
            callbacks.report_error(code.raw(), &c(&description));
            return None;
        }
        let index = s.runtimes.len();
        s.runtimes.push(RuntimeEntry {
            callbacks: callbacks.clone(),
            alive: true,
        });
        // As the real shim's trampoline does: a logger that panics never unwinds into TensorRT.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.1.log(Severity::Info, "fake runtime created");
        }));
        s.events.push(FakeEvent::RuntimeCreated(index));
        Some(RawRuntime::from_index(index))
    }

    fn runtime_destroy(&self, raw: &RawRuntime) {
        let mut s = self.state();
        let index = raw.index();
        if s.engines.iter().any(|e| e.alive && e.runtime == index) {
            s.violation(format!("runtime {index} destroyed while an engine lives"));
        }
        match s.runtimes.get_mut(index) {
            Some(rt) if rt.alive => rt.alive = false,
            _ => s.violation(format!("runtime {index} destroyed twice")),
        }
        s.events.push(FakeEvent::RuntimeDestroyed(index));
    }

    fn engine_deserialize(&self, raw: &RawRuntime, plan: &[u8]) -> Option<RawEngine> {
        let mut s = self.state();
        let runtime = raw.index();
        if !s.runtimes.get(runtime).is_some_and(|r| r.alive) {
            s.violation(format!("runtime {runtime} used after it was destroyed"));
            return None;
        }
        if s.planned_failure(runtime, FakeCall::Deserialize) {
            return None;
        }
        let Some(fake) = s
            .plans
            .iter()
            .find(|(bytes, _)| bytes == plan)
            .map(|(_, p)| p.clone())
        else {
            s.report(
                runtime,
                ErrorCode::InvalidArgument,
                "the plan is not a serialized engine",
            );
            return None;
        };
        let mut allocations = Vec::new();
        for &size in &fake.weights {
            let alignment = fake.weight_alignment;
            let address = s.runtimes[runtime].callbacks.allocate(size, alignment, 0);
            if address != 0 && alignment != 0 && !address.is_multiple_of(alignment) {
                s.violation(format!(
                    "weights at {address:#x} miss the {alignment}-byte alignment"
                ));
            }
            if address == 0 {
                for &a in &allocations {
                    s.runtimes[runtime].callbacks.deallocate(a);
                }
                s.report(
                    runtime,
                    ErrorCode::FailedAllocation,
                    "weights allocation failed",
                );
                return None;
            }
            allocations.push(address);
        }
        let index = s.engines.len();
        s.engines.push(EngineEntry {
            runtime,
            plan: fake,
            allocations,
            alive: true,
        });
        s.events.push(FakeEvent::EngineCreated(index));
        Some(RawEngine::from_index(index))
    }

    fn engine_destroy(&self, raw: &RawEngine) {
        let mut s = self.state();
        let index = raw.index();
        if s.contexts.iter().any(|c| c.alive && c.engine == index) {
            s.violation(format!("engine {index} destroyed while a context lives"));
        }
        if s.engine(raw).is_none() {
            return;
        }
        let entry = &mut s.engines[index];
        entry.alive = false;
        let (runtime, allocations) = (entry.runtime, std::mem::take(&mut entry.allocations));
        for a in allocations {
            if !s.runtimes[runtime].callbacks.deallocate(a) {
                s.violation(format!("engine {index}: the allocator did not know {a:#x}"));
            }
        }
        s.events.push(FakeEvent::EngineDestroyed(index));
    }

    fn nb_io_tensors(&self, raw: &RawEngine) -> i32 {
        self.state()
            .engine(raw)
            .map_or(-1, |e| e.plan.tensors.len() as i32)
    }

    fn io_tensor_name(&self, raw: &RawEngine, index: i32) -> Option<String> {
        let mut s = self.state();
        let e = s.engine(raw)?;
        e.plan
            .tensors
            .get(usize::try_from(index).ok()?)
            .map(|t| t.name.clone())
    }

    fn tensor_io_mode(&self, raw: &RawEngine, name: &CStr) -> i32 {
        tensor(self, raw, name, |t| match t.mode {
            IoMode::Input => 1,
            IoMode::Output => 2,
        })
        .unwrap_or(0)
    }

    fn tensor_data_type(&self, raw: &RawEngine, name: &CStr) -> i32 {
        tensor(self, raw, name, |t| dtype_raw(t.dtype)).unwrap_or(-1)
    }

    fn tensor_format(&self, raw: &RawEngine, name: &CStr, _profile: i32) -> i32 {
        tensor(self, raw, name, |t| match t.format {
            TensorFormat::Linear => 0,
            TensorFormat::Vectorized(v) => v,
        })
        .unwrap_or(-1)
    }

    fn tensor_shape(&self, raw: &RawEngine, name: &CStr) -> Option<Vec<i64>> {
        tensor(self, raw, name, |t| t.shape.clone())
    }

    fn nb_profiles(&self, raw: &RawEngine) -> i32 {
        self.state()
            .engine(raw)
            .map_or(-1, |e| e.plan.profiles.len() as i32)
    }

    fn profile_shape(
        &self,
        raw: &RawEngine,
        name: &CStr,
        profile: i32,
        selector: i32,
    ) -> Option<Vec<i64>> {
        let mut s = self.state();
        let e = s.engine(raw)?;
        let p = e.plan.profiles.get(usize::try_from(profile).ok()?)?;
        let name = name.to_str().ok()?;
        let shape = p.inputs.iter().find(|i| i.name == name)?;
        match selector {
            0 => Some(shape.min.clone()),
            1 => Some(shape.opt.clone()),
            2 => Some(shape.max.clone()),
            _ => None,
        }
    }

    fn device_memory_for_profile(&self, raw: &RawEngine, profile: i32) -> i64 {
        let mut s = self.state();
        s.engine(raw)
            .and_then(|e| e.plan.profiles.get(usize::try_from(profile).ok()?))
            .map_or(-1, |p| p.device_memory as i64)
    }

    fn engine_stat(&self, raw: &RawEngine, stat: i32) -> i64 {
        let mut s = self.state();
        match (s.engine(raw), stat) {
            (Some(e), 0) => e.plan.weights.iter().sum::<u64>() as i64,
            _ => -1,
        }
    }

    fn context_create(&self, raw: &RawEngine) -> Option<RawContext> {
        let mut s = self.state();
        let runtime = s.engine(raw)?.runtime;
        if s.planned_failure(runtime, FakeCall::ContextCreate) {
            return None;
        }
        let mut memory = None;
        if s.context_bytes > 0 {
            let address = s.runtimes[runtime]
                .callbacks
                .allocate(s.context_bytes, 512, 0);
            if address == 0 {
                s.report(
                    runtime,
                    ErrorCode::FailedAllocation,
                    "context allocation failed",
                );
                return None;
            }
            memory = Some(address);
        }
        let index = s.contexts.len();
        s.contexts.push(ContextEntry {
            engine: raw.index(),
            profile: 0,
            shapes: HashMap::new(),
            addresses: HashMap::new(),
            scratch: None,
            memory,
            alive: true,
        });
        s.events.push(FakeEvent::ContextCreated(index));
        Some(RawContext::from_index(index))
    }

    fn context_destroy(&self, raw: &RawContext) {
        let mut s = self.state();
        let Some(index) = s.context_index(raw) else {
            return;
        };
        let runtime = s.runtime_of_context(index);
        s.contexts[index].alive = false;
        if let Some(address) = s.contexts[index].memory.take()
            && !s.runtimes[runtime].callbacks.deallocate(address)
        {
            s.violation(format!(
                "context {index}: the allocator did not know {address:#x}"
            ));
        }
        s.events.push(FakeEvent::ContextDestroyed(index));
    }

    fn set_profile(&self, raw: &mut RawContext, profile: i32, _stream: u64) -> bool {
        let mut s = self.state();
        let Some(index) = s.context_index(raw) else {
            return false;
        };
        let runtime = s.runtime_of_context(index);
        if s.planned_failure(runtime, FakeCall::SetProfile) {
            return false;
        }
        let count = s.engines[s.contexts[index].engine].plan.profiles.len();
        if usize::try_from(profile).map_or(true, |p| p >= count) {
            s.report(
                runtime,
                ErrorCode::InvalidArgument,
                "profile index out of range",
            );
            return false;
        }
        let ctx = &mut s.contexts[index];
        ctx.profile = profile;
        ctx.shapes.clear();
        true
    }

    fn set_input_shape(&self, raw: &mut RawContext, name: &CStr, dims: &[i64]) -> bool {
        let mut s = self.state();
        let Some(index) = s.context_index(raw) else {
            return false;
        };
        let runtime = s.runtime_of_context(index);
        let name = name.to_string_lossy().into_owned();
        let within = s.input_bounds(index, &name).is_some_and(|b| {
            b.min.len() == dims.len()
                && dims
                    .iter()
                    .zip(&b.min)
                    .zip(&b.max)
                    .all(|((d, lo), hi)| lo <= d && d <= hi)
        });
        if !within {
            s.report(
                runtime,
                ErrorCode::InvalidArgument,
                &format!("{name}: shape {dims:?} outside the profile"),
            );
            return false;
        }
        s.contexts[index].shapes.insert(name, dims.to_vec());
        true
    }

    /// An input answers its set shape (its declared one before). An output answers its declared shape
    /// with a dynamic leading extent (the batch) taken from the first input once every input shape is
    /// set, and a dynamic second extent (the rows) by the rule [`FakeTrt::resolve_rows`] gave the
    /// tensor; any other dynamic extent stays `-1`, the fake knows no network behind it.
    fn context_tensor_shape(&self, raw: &RawContext, name: &CStr) -> Option<Vec<i64>> {
        let mut s = self.state();
        let index = s.context_index(raw)?;
        let ctx = &s.contexts[index];
        let name = name.to_str().ok()?;
        let tensors = &s.engines[ctx.engine].plan.tensors;
        let tensor = tensors.iter().find(|t| t.name == name)?;
        if tensor.mode == IoMode::Input {
            return Some(ctx.shapes.get(name).unwrap_or(&tensor.shape).clone());
        }
        let first_input = tensors.iter().find(|t| t.mode == IoMode::Input)?;
        let all_set = tensors
            .iter()
            .filter(|t| t.mode == IoMode::Input)
            .all(|t| ctx.shapes.contains_key(&t.name));
        let mut shape = tensor.shape.clone();
        let input = ctx.shapes.get(&first_input.name).filter(|_| all_set);
        if let (Some(first), Some(batch)) = (
            shape.first_mut().filter(|d| **d == -1),
            input.and_then(|d| d.first()),
        ) {
            *first = *batch;
        }
        if let (Some(rows), Some(resolved)) = (
            shape.get_mut(1).filter(|d| **d == -1),
            input.and_then(|d| s.rows.get(name)?.of(d)),
        ) {
            *rows = resolved;
        }
        Some(shape)
    }

    fn set_tensor_address(&self, raw: &mut RawContext, name: &CStr, address: u64) -> bool {
        let mut s = self.state();
        let Some(index) = s.context_index(raw) else {
            return false;
        };
        let name = name.to_string_lossy().into_owned();
        let known = s.engines[s.contexts[index].engine]
            .plan
            .tensors
            .iter()
            .any(|t| t.name == name);
        if !known {
            let runtime = s.runtime_of_context(index);
            s.report(
                runtime,
                ErrorCode::InvalidArgument,
                &format!("{name}: no such tensor"),
            );
            return false;
        }
        s.contexts[index].addresses.insert(name, address);
        true
    }

    fn set_device_memory(&self, raw: &mut RawContext, address: u64, size: i64) {
        let mut s = self.state();
        let Some(index) = s.context_index(raw) else {
            return;
        };
        let runtime = s.runtime_of_context(index);
        if s.planned_failure(runtime, FakeCall::SetDeviceMemory) {
            return;
        }
        s.contexts[index].scratch = Some((address, size));
    }

    fn all_input_shapes_set(&self, raw: &RawContext) -> bool {
        let mut s = self.state();
        let Some(index) = s.context_index(raw) else {
            return false;
        };
        let ctx = &s.contexts[index];
        s.engines[ctx.engine]
            .plan
            .tensors
            .iter()
            .filter(|t| t.mode == IoMode::Input)
            .all(|t| ctx.shapes.contains_key(&t.name))
    }

    fn enqueue(&self, raw: &mut RawContext, stream: u64) -> bool {
        let mut s = self.state();
        let Some(index) = s.context_index(raw) else {
            return false;
        };
        let runtime = s.runtime_of_context(index);
        if s.planned_failure(runtime, FakeCall::Enqueue) {
            return false;
        }
        let ctx = &s.contexts[index];
        let mut addresses: Vec<_> = ctx.addresses.iter().map(|(k, v)| (k.clone(), *v)).collect();
        addresses.sort();
        let mut shapes: Vec<_> = ctx
            .shapes
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        shapes.sort();
        let event = FakeEvent::Enqueued {
            context: index,
            stream,
            profile: ctx.profile,
            addresses,
            shapes,
            scratch: ctx.scratch,
        };
        s.events.push(event);
        true
    }
}

fn tensor<T>(
    shim: &FakeShim,
    raw: &RawEngine,
    name: &CStr,
    f: impl FnOnce(&FakeTensor) -> T,
) -> Option<T> {
    let mut s = shim.state();
    let e = s.engine(raw)?;
    let name = name.to_str().ok()?;
    e.plan.tensors.iter().find(|t| t.name == name).map(f)
}

const fn dtype_raw(d: DataType) -> i32 {
    match d {
        DataType::Float => 0,
        DataType::Half => 1,
        DataType::Int8 => 2,
        DataType::Int32 => 3,
        DataType::Bool => 4,
        DataType::Uint8 => 5,
        DataType::Fp8 => 6,
        DataType::Bf16 => 7,
        DataType::Int64 => 8,
        DataType::Int4 => 9,
        DataType::Fp4 => 10,
        DataType::E8m0 => 11,
    }
}
