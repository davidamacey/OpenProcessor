//! A deserialized TensorRT engine (`ICudaEngine`) and what it says about itself: IO tensors, profiles,
//! scratch per profile and weight bytes (TensorRT 11.5 C++ API, `ICudaEngine`).
//!
//! The engine holds its runtime: TensorRT requires every engine to be destroyed before its runtime
//! (`IRuntime::deserializeCudaEngine`). Deserializing a plan is running native code from it ("How
//! TensorRT Works", Engine Deserialization and the Trust Boundary): the caller deserializes only
//! engines the install built and whose checksum it verified (plan 09 section 4.4).

use std::ffi::CString;
use std::fmt;
use std::sync::Arc;

use crate::errors::TrtError;
use crate::ffi::{MAX_DIMS, RawEngine};
use crate::runtime::{Runtime, RuntimeInner};

/// The longest tensor name TensorRT accepts, without the terminator ("at most 4096 bytes including
/// the terminator", `ICudaEngine::getTensorShape` and the other name-taking calls).
pub const MAX_NAME_BYTES: usize = 4095;

/// `TensorIOMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoMode {
    /// `kINPUT`.
    Input,
    /// `kOUTPUT`.
    Output,
}

/// `DataType` (TensorRT 11.5, `NvInferRuntimeBase.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    missing_docs,
    reason = "each variant is TensorRT's enumerator of the same name"
)]
pub enum DataType {
    Float,
    Half,
    Int8,
    Int32,
    Bool,
    Uint8,
    Fp8,
    Bf16,
    Int64,
    Int4,
    Fp4,
    E8m0,
}

impl DataType {
    fn from_raw(raw: i32) -> Option<Self> {
        Some(match raw {
            0 => Self::Float,
            1 => Self::Half,
            2 => Self::Int8,
            3 => Self::Int32,
            4 => Self::Bool,
            5 => Self::Uint8,
            6 => Self::Fp8,
            7 => Self::Bf16,
            8 => Self::Int64,
            9 => Self::Int4,
            10 => Self::Fp4,
            11 => Self::E8m0,
            _ => return None,
        })
    }
}

/// `TensorFormat`: [`Self::Linear`], or the vectorized layout's TensorRT value (plan 09 section 4.4
/// refuses an engine whose IO tensors are not linear).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorFormat {
    /// `kLINEAR`: row major, last dimension unit stride.
    Linear,
    /// Any other `TensorFormat`, by value.
    Vectorized(i32),
}

/// One input or output of the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoTensor {
    /// The tensor's name.
    pub name: String,
    /// Input or output.
    pub mode: IoMode,
    /// Element type.
    pub dtype: DataType,
    /// Shape, `-1` for a dimension set per call.
    pub shape: Vec<i64>,
    /// Layout under each optimisation profile, in profile order.
    pub formats: Vec<TensorFormat>,
}

/// One input's shape bounds under a profile (`getProfileShape`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileShape {
    /// The input tensor.
    pub name: String,
    /// `OptProfileSelector::kMIN`.
    pub min: Vec<i64>,
    /// `OptProfileSelector::kOPT`.
    pub opt: Vec<i64>,
    /// `OptProfileSelector::kMAX`.
    pub max: Vec<i64>,
}

/// One optimisation profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile {
    /// Its index.
    pub index: u32,
    /// Every input's bounds.
    pub inputs: Vec<ProfileShape>,
}

/// The engine and the runtime it must not outlive. `Drop` destroys the engine before the runtime's
/// `Arc` is released.
pub(crate) struct EngineInner {
    pub(crate) runtime: Arc<RuntimeInner>,
    pub(crate) raw: RawEngine,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        gpu_ctx_gate::context_wide(|| self.runtime.shim.engine_destroy(&self.raw));
    }
}

/// A TensorRT engine (`ICudaEngine`).
#[derive(Clone)]
pub struct Engine {
    pub(crate) inner: Arc<EngineInner>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine").finish_non_exhaustive()
    }
}

/// A tensor name as TensorRT takes it.
pub(crate) fn c_name(call: &'static str, name: &str) -> Result<CString, TrtError> {
    if name.len() > MAX_NAME_BYTES {
        return Err(TrtError::refused(
            call,
            format!(
                "tensor name of {} bytes, more than {MAX_NAME_BYTES}",
                name.len()
            ),
        ));
    }
    CString::new(name)
        .map_err(|_| TrtError::refused(call, format!("tensor name {name:?} holds a NUL")))
}

/// A count or index TensorRT reports, refused when negative.
fn count(call: &'static str, raw: i32) -> Result<u32, TrtError> {
    u32::try_from(raw).map_err(|_| TrtError::refused(call, format!("TensorRT reported {raw}")))
}

impl Engine {
    /// `IRuntime::deserializeCudaEngine`: the engine of `plan`, its weights allocated through the
    /// runtime's allocator.
    ///
    /// # Errors
    ///
    /// [`TrtError::Allocation`] when an allocation was refused (a governor refusal converts to
    /// `LoadError::Vram`); [`TrtError::Call`] with what TensorRT recorded otherwise.
    pub fn deserialize(runtime: &Runtime, plan: &[u8]) -> Result<Self, TrtError> {
        let rt = &runtime.inner;
        if plan.is_empty() {
            return Err(TrtError::refused(
                "deserializeCudaEngine",
                "the plan is empty",
            ));
        }
        let mut made = None;
        let answer = rt.call("deserializeCudaEngine", || {
            made = gpu_ctx_gate::context_wide(|| rt.shim.engine_deserialize(&rt.raw, plan));
            made.as_ref().map(|_| ())
        });
        // Owned before the answer is checked: an engine made while an error was recorded is destroyed.
        let inner = made.map(|raw| EngineInner {
            runtime: Arc::clone(rt),
            raw,
        });
        answer?;
        let inner = inner.ok_or_else(|| TrtError::refused("deserializeCudaEngine", "no engine"))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn rt(&self) -> &RuntimeInner {
        &self.inner.runtime
    }

    fn query<T>(&self, call: &'static str, f: impl FnOnce() -> Option<T>) -> Result<T, TrtError> {
        self.rt().call(call, f)
    }

    /// The load's workspace arena is on the card: the governor stops counting its lease against
    /// the card's free memory, which now shows it, before this engine's contexts ask for theirs.
    /// Call it only where the arena is known to exist.
    pub fn workspace_allocated(&self) {
        self.rt().workspace_allocated();
    }

    /// `getNbOptimizationProfiles` (always at least 1).
    ///
    /// # Errors
    ///
    /// TensorRT reported no count.
    pub fn profile_count(&self) -> Result<u32, TrtError> {
        let shim = &self.rt().shim;
        let raw = self.query("getNbOptimizationProfiles", || {
            Some(shim.nb_profiles(&self.inner.raw))
        })?;
        match count("getNbOptimizationProfiles", raw)? {
            0 => Err(TrtError::refused(
                "getNbOptimizationProfiles",
                "the engine has no profile",
            )),
            n => Ok(n),
        }
    }

    /// Every input and output: `getNbIOTensors`, `getIOTensorName`, `getTensorIOMode`,
    /// `getTensorDataType`, `getTensorShape` and `getTensorFormat` per profile.
    ///
    /// # Errors
    ///
    /// A query failed, or answered a mode, type or rank TensorRT 11.5 does not define.
    pub fn io_tensors(&self) -> Result<Vec<IoTensor>, TrtError> {
        let shim = &self.rt().shim;
        let raw = &self.inner.raw;
        let profiles = self.profile_count()?;
        let n = count(
            "getNbIOTensors",
            self.query("getNbIOTensors", || Some(shim.nb_io_tensors(raw)))?,
        )?;
        let mut tensors = Vec::with_capacity(n as usize);
        for index in 0..n {
            let name = self.query("getIOTensorName", || shim.io_tensor_name(raw, index as i32))?;
            let c = c_name("getIOTensorName", &name)?;
            let mode = match self.query("getTensorIOMode", || Some(shim.tensor_io_mode(raw, &c)))? {
                1 => IoMode::Input,
                2 => IoMode::Output,
                other => {
                    return Err(TrtError::refused(
                        "getTensorIOMode",
                        format!("{name}: mode {other}"),
                    ));
                }
            };
            let dtype_raw =
                self.query("getTensorDataType", || Some(shim.tensor_data_type(raw, &c)))?;
            let dtype = DataType::from_raw(dtype_raw).ok_or_else(|| {
                TrtError::refused(
                    "getTensorDataType",
                    format!("{name}: data type {dtype_raw}"),
                )
            })?;
            let shape = self.query("getTensorShape", || shim.tensor_shape(raw, &c))?;
            let mut formats = Vec::with_capacity(profiles as usize);
            for profile in 0..profiles {
                let f = self.query("getTensorFormat", || {
                    Some(shim.tensor_format(raw, &c, profile as i32))
                })?;
                formats.push(match f {
                    0 => TensorFormat::Linear,
                    v if v > 0 => TensorFormat::Vectorized(v),
                    v => {
                        return Err(TrtError::refused(
                            "getTensorFormat",
                            format!("{name}: format {v}"),
                        ));
                    }
                });
            }
            tensors.push(IoTensor {
                name,
                mode,
                dtype,
                shape,
                formats,
            });
        }
        Ok(tensors)
    }

    /// Every profile's input bounds (`getProfileShape` with `kMIN`, `kOPT`, `kMAX`).
    ///
    /// # Errors
    ///
    /// A query failed.
    pub fn profiles(&self) -> Result<Vec<Profile>, TrtError> {
        let shim = &self.rt().shim;
        let raw = &self.inner.raw;
        let inputs: Vec<String> = self
            .io_tensors()?
            .into_iter()
            .filter(|t| t.mode == IoMode::Input)
            .map(|t| t.name)
            .collect();
        let mut profiles = Vec::new();
        for index in 0..self.profile_count()? {
            let mut shapes = Vec::with_capacity(inputs.len());
            for name in &inputs {
                let c = c_name("getProfileShape", name)?;
                let [min, opt, max] = [0, 1, 2].map(|selector| {
                    self.query("getProfileShape", || {
                        shim.profile_shape(raw, &c, index as i32, selector)
                    })
                });
                shapes.push(ProfileShape {
                    name: name.clone(),
                    min: min?,
                    opt: opt?,
                    max: max?,
                });
            }
            profiles.push(Profile {
                index,
                inputs: shapes,
            });
        }
        Ok(profiles)
    }

    /// `getDeviceMemorySizeForProfileV2`: the scratch bytes a context needs under `profile`.
    ///
    /// # Errors
    ///
    /// The profile does not exist, or TensorRT answered a negative size.
    pub fn device_memory_for_profile(&self, profile: u32) -> Result<u64, TrtError> {
        let call = "getDeviceMemorySizeForProfileV2";
        let profiles = self.profile_count()?;
        if profile >= profiles {
            return Err(TrtError::refused(
                call,
                format!("profile {profile} of an engine with {profiles}"),
            ));
        }
        let shim = &self.rt().shim;
        let bytes = self.query(call, || {
            Some(shim.device_memory_for_profile(&self.inner.raw, profile as i32))
        })?;
        u64::try_from(bytes)
            .map_err(|_| TrtError::refused(call, format!("TensorRT reported {bytes}")))
    }

    /// `getEngineStat(kTOTAL_WEIGHTS_SIZE)`: the bytes of the engine's weights.
    ///
    /// # Errors
    ///
    /// TensorRT answered a negative size.
    #[cfg(any(test, feature = "test-support"))]
    pub fn total_weights(&self) -> Result<u64, TrtError> {
        let call = "getEngineStat(kTOTAL_WEIGHTS_SIZE)";
        let shim = &self.rt().shim;
        let bytes = self.query(call, || Some(shim.engine_stat(&self.inner.raw, 0)))?;
        u64::try_from(bytes)
            .map_err(|_| TrtError::refused(call, format!("TensorRT reported {bytes}")))
    }
}

/// Shapes this crate passes to TensorRT have at most this many dimensions (`Dims64::MAX_DIMS`).
pub const MAX_RANK: usize = MAX_DIMS;
