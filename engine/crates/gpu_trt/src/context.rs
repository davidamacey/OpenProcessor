//! An execution context (`IExecutionContext`) created with `kUSER_MANAGED` scratch, bound to the
//! caller's device addresses and run on the caller's stream (plan 09 section 3.3).
//!
//! TensorRT 11.5 C++ API, `IExecutionContext`, and the rules this type checks before a call reaches
//! TensorRT (failing closed, with the reason):
//!
//! - `setTensorAddress`: "The pointer must have at least 256-byte alignment"; a null address is
//!   refused (it would reset the binding).
//! - `setDeviceMemoryV2`: "The memory must be aligned with CUDA memory alignment property (using
//!   `cudaGetDeviceProperties()`)", 512 bytes on the cards the engine runs on
//!   ([`DEVICE_MEMORY_ALIGNMENT`]: twice the tensors'; TensorRT checks it with its own error, which a
//!   misplaced range here would otherwise reach), and `enqueueV3` is refused until a range at least
//!   `getDeviceMemorySizeForProfileV2` of the current profile is set.
//! - `setOptimizationProfileAsync` before `setInputShape`; `enqueueV3` only when every input shape is
//!   set (`allInputDimensionsSpecified`) and every IO tensor has an address.
//! - Streams are the caller's raw `CUstream` values; the default stream (0) is refused: `enqueueV3`
//!   warns it costs extra device synchronization, and it cannot be captured into a graph ("Optimizing
//!   TensorRT Performance", CUDA Graphs).
//!
//! A context is `Send` and not `Sync`, and every call takes `&mut self`: TensorRT forbids using one
//! context from two threads at once ("How TensorRT Works", Threading). It holds its engine, which
//! holds the runtime. Memory bound by address is the caller's to keep alive until the stream has run
//! the enqueued work; on a failed `enqueueV3` the caller synchronizes its stream before releasing it.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use crate::engine::{Engine, EngineInner, IoMode, MAX_RANK, c_name};
use crate::errors::TrtError;
use crate::ffi::RawContext;
use crate::runtime::RuntimeInner;

/// The alignment `setTensorAddress` requires of an IO tensor's address.
pub const ADDRESS_ALIGNMENT: u64 = 256;

/// The alignment `setDeviceMemoryV2` requires of the scratch range
/// ([`gpu_runtime::CONTEXT_MEMORY_ALIGNMENT`], which the arena layout places it by).
pub const DEVICE_MEMORY_ALIGNMENT: u64 = gpu_runtime::CONTEXT_MEMORY_ALIGNMENT;

/// An execution context of one engine.
pub struct Context {
    engine: Arc<EngineInner>,
    raw: RawContext,
    io: HashMap<String, IoMode>,
    profiles: u32,
    profile: u32,
    scratch_needed: u64,
    scratch: Option<(u64, u64)>,
    addresses: HashMap<String, u64>,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("profile", &self.profile)
            .field("scratch_needed", &self.scratch_needed)
            .finish_non_exhaustive()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let shim = &self.engine.runtime.shim;
        gpu_ctx_gate::context_wide(|| shim.context_destroy(&self.raw));
    }
}

fn check_stream(call: &'static str, stream: u64) -> Result<(), TrtError> {
    if stream == 0 {
        return Err(TrtError::refused(
            call,
            "the default stream (0); pass the session's own stream",
        ));
    }
    Ok(())
}

impl Context {
    /// `createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED)`: a context that
    /// allocates no scratch of its own, on profile 0.
    ///
    /// # Errors
    ///
    /// TensorRT created no context, or the engine's IO list or profile 0's scratch size could not be
    /// read.
    pub fn new_user_managed(engine: &Engine) -> Result<Self, TrtError> {
        let io = engine
            .io_tensors()?
            .into_iter()
            .map(|t| (t.name, t.mode))
            .collect();
        let profiles = engine.profile_count()?;
        let scratch_needed = engine.device_memory_for_profile(0)?;
        let inner = &engine.inner;
        let rt = &inner.runtime;
        let mut made = None;
        let answer = rt.call("createExecutionContext(kUSER_MANAGED)", || {
            made = gpu_ctx_gate::context_wide(|| rt.shim.context_create(&inner.raw));
            made.as_ref().map(|_| ())
        });
        // Owned before the answer is checked: a context made while an error was recorded is destroyed.
        let context = made.map(|raw| Self {
            engine: Arc::clone(inner),
            raw,
            io,
            profiles,
            profile: 0,
            scratch_needed,
            scratch: None,
            addresses: HashMap::new(),
        });
        answer?;
        context
            .ok_or_else(|| TrtError::refused("createExecutionContext(kUSER_MANAGED)", "no context"))
    }

    fn rt(&self) -> &RuntimeInner {
        &self.engine.runtime
    }

    /// The current optimisation profile.
    pub fn profile(&self) -> u32 {
        self.profile
    }

    /// Scratch bytes the current profile needs (`getDeviceMemorySizeForProfileV2`).
    pub fn scratch_needed(&self) -> u64 {
        self.scratch_needed
    }

    fn io_mode(&self, call: &'static str, name: &str) -> Result<IoMode, TrtError> {
        self.io
            .get(name)
            .copied()
            .ok_or_else(|| TrtError::refused(call, format!("the engine has no IO tensor {name:?}")))
    }

    /// `setOptimizationProfileAsync`: switch to `profile`, enqueued on `stream`. Input shapes must be set
    /// again afterwards.
    ///
    /// # Errors
    ///
    /// The profile does not exist, the stream is the default one, or TensorRT refused.
    pub fn set_profile(&mut self, profile: u32, stream: u64) -> Result<(), TrtError> {
        let call = "setOptimizationProfileAsync";
        if profile >= self.profiles {
            return Err(TrtError::refused(
                call,
                format!("profile {profile} of an engine with {}", self.profiles),
            ));
        }
        check_stream(call, stream)?;
        let needed = Engine {
            inner: Arc::clone(&self.engine),
        }
        .device_memory_for_profile(profile)?;
        let (shim, raw) = (Arc::clone(&self.rt().shim), &mut self.raw);
        self.engine.runtime.call(call, || {
            shim.set_profile(raw, profile as i32, stream).then_some(())
        })?;
        self.profile = profile;
        self.scratch_needed = needed;
        Ok(())
    }

    /// `setInputShape`: the concrete shape of input `name` for the next enqueue.
    ///
    /// # Errors
    ///
    /// `name` is not an input, the shape has a negative extent or more than 8 dimensions, or TensorRT
    /// refused it (outside the profile's bounds).
    pub fn set_input_shape(&mut self, name: &str, dims: &[i64]) -> Result<(), TrtError> {
        let call = "setInputShape";
        if self.io_mode(call, name)? != IoMode::Input {
            return Err(TrtError::refused(call, format!("{name:?} is an output")));
        }
        if dims.len() > MAX_RANK || dims.iter().any(|&d| d < 0) {
            return Err(TrtError::refused(
                call,
                format!(
                    "{name:?}: shape {dims:?} is not a concrete shape of at most {MAX_RANK} dimensions"
                ),
            ));
        }
        let c = c_name(call, name)?;
        let (shim, raw) = (Arc::clone(&self.rt().shim), &mut self.raw);
        self.engine
            .runtime
            .call(call, || shim.set_input_shape(raw, &c, dims).then_some(()))
    }

    /// `getTensorShape` of the context: the shape of IO tensor `name` under the input shapes set so far.
    /// TensorRT 11.5 C++ API, `IExecutionContext::getTensorShape`: an output's dimension is a `-1`
    /// wildcard while `setInputShape` has not been called for the inputs it depends on, and is
    /// resolved once it has; read it after the input shapes are set.
    ///
    /// # Errors
    ///
    /// `name` is not an IO tensor, or TensorRT reported no shape.
    pub fn tensor_shape(&mut self, name: &str) -> Result<Vec<i64>, TrtError> {
        let call = "getTensorShape";
        self.io_mode(call, name)?;
        let c = c_name(call, name)?;
        let (shim, raw) = (Arc::clone(&self.rt().shim), &self.raw);
        self.engine
            .runtime
            .call(call, || shim.context_tensor_shape(raw, &c))
    }

    /// `setTensorAddress`: bind IO tensor `name` to the device address.
    ///
    /// # Errors
    ///
    /// `name` is not an IO tensor, the address is null or not 256-byte aligned, or TensorRT refused.
    pub fn set_tensor_address(&mut self, name: &str, address: u64) -> Result<(), TrtError> {
        let call = "setTensorAddress";
        self.io_mode(call, name)?;
        if address == 0 || !address.is_multiple_of(ADDRESS_ALIGNMENT) {
            return Err(TrtError::refused(
                call,
                format!(
                    "{name:?}: address {address:#x} is not a non-null {ADDRESS_ALIGNMENT}-byte aligned device address"
                ),
            ));
        }
        let c = c_name(call, name)?;
        let (shim, raw) = (Arc::clone(&self.rt().shim), &mut self.raw);
        self.engine.runtime.call(call, || {
            shim.set_tensor_address(raw, &c, address).then_some(())
        })?;
        self.addresses.insert(name.to_owned(), address);
        Ok(())
    }

    /// `setDeviceMemoryV2`: the scratch range TensorRT uses during `enqueueV3`. Contexts that never run
    /// at once may share one range (plan 09 section 3.3).
    ///
    /// # Errors
    ///
    /// The range is not [`DEVICE_MEMORY_ALIGNMENT`]-byte aligned or too large to describe, or TensorRT
    /// recorded an error.
    pub fn set_device_memory(&mut self, address: u64, bytes: u64) -> Result<(), TrtError> {
        let call = "setDeviceMemoryV2";
        let size =
            i64::try_from(bytes).map_err(|_| TrtError::refused(call, format!("{bytes} bytes")))?;
        if (address == 0 && bytes != 0) || !address.is_multiple_of(DEVICE_MEMORY_ALIGNMENT) {
            return Err(TrtError::refused(
                call,
                format!(
                    "address {address:#x} is not a {DEVICE_MEMORY_ALIGNMENT}-byte aligned device address"
                ),
            ));
        }
        let (shim, raw) = (Arc::clone(&self.rt().shim), &mut self.raw);
        self.engine.runtime.call(call, || {
            shim.set_device_memory(raw, address, size);
            Some(())
        })?;
        self.scratch = Some((address, bytes));
        Ok(())
    }

    /// `enqueueV3`: queue the engine's work on `stream`. Asynchronous: the outputs are ready when the
    /// stream reaches this point.
    ///
    /// # Errors
    ///
    /// Refused before TensorRT when the stream is the default one, an IO tensor has no address, the
    /// scratch range is missing or smaller than the profile needs, or an input shape is not set;
    /// [`TrtError::Call`] when TensorRT fails to enqueue (the caller then synchronizes its stream before
    /// releasing any bound memory).
    pub fn enqueue(&mut self, stream: u64) -> Result<(), TrtError> {
        let call = "enqueueV3";
        check_stream(call, stream)?;
        let mut unbound: Vec<&str> = self
            .io
            .keys()
            .filter(|name| !self.addresses.contains_key(*name))
            .map(String::as_str)
            .collect();
        if !unbound.is_empty() {
            unbound.sort_unstable();
            return Err(TrtError::refused(
                call,
                format!("no address for {unbound:?}"),
            ));
        }
        let have = self.scratch.map_or(0, |(_, bytes)| bytes);
        if self.scratch_needed > 0 && have < self.scratch_needed {
            return Err(TrtError::refused(
                call,
                format!(
                    "profile {} needs {} scratch bytes, {have} are set",
                    self.profile, self.scratch_needed
                ),
            ));
        }
        let shim = Arc::clone(&self.rt().shim);
        if !shim.all_input_shapes_set(&self.raw) {
            return Err(TrtError::refused(call, "an input shape is not set"));
        }
        let raw = &mut self.raw;
        self.engine
            .runtime
            .call(call, || shim.enqueue(raw, stream).then_some(()))
    }
}
