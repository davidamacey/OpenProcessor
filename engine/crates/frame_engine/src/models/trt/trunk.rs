//! A TensorRT engine as the trunk of a [`gpu_nn`] trunk session (plan 09 section 3.3): one execution
//! context per `(shape, batch)` with user-managed scratch, each bound once to the session's
//! addresses before its graph is captured, and the outputs bound by the map their role names in
//! `engine.json`, never by position.
//!
//! Before anything is bound the deserialized engine is checked against its record (section 4.4
//! step 8): the same IO tensors with the same types and shapes, every one in a linear layout under
//! every profile, the same profiles and the same scratch per profile. The layout the session's
//! arena is leased for is computed from the record alone ([`PlannedTrunk`]), before the engine is
//! deserialized, and is the same layout the engine is then bound in.
//!
//! A shape is served by the first profile whose range contains it (plan 29 section 3.4): a fixed
//! engine's profiles are ranges of one shape, so that is equality for them.
//!
//! Docs read (TensorRT 11.5, the vendored `NvInferRuntime.h` and the developer guide):
//! `IExecutionContext` ("each execution context in concurrent use must use a separate optimization
//! profile": the contexts here run one at a time on one stream, so they share a profile and the
//! scratch range), `setOptimizationProfileAsync` ("must be called before calling `setInputShape()`
//! for all dynamic input tensors ... which in turn must be called before
//! `executeV2()`/`enqueueV3()`", on the enqueue stream), `setTensorAddress` (256-byte alignment), `setDeviceMemoryV2` with
//! `ExecutionContextAllocationStrategy::kUSER_MANAGED`; "Optimizing TensorRT Performance", CUDA
//! Graphs ("one execution context per captured graph"; "Locations of input and output buffers are
//! also captured as part of the graph"); "Dynamic Shapes: Core Concepts" (a profile is set before the
//! input shapes).

use std::collections::HashMap;

use gpu_nn::net::cuda::{
    Bindings, ContextKey, ShapeProfile, ShapeSpec, Trunk, TrunkError, TrunkOutput,
    TrunkSessionError,
};
use gpu_nn::net::{BufferId, Program};
use gpu_runtime::LoadError;
use gpu_trt::{Context, DataType, Engine, IoMode, IoTensor, TensorFormat, TrtError};

use super::engine_json::{EngineRecord, ProfileRecord};

/// The map of the tail each role of `engine.json` fills, for one input shape.
pub type RoleMaps = Vec<(&'static str, BufferId)>;

/// Channels of every engine's input planes.
pub const CHANNELS: usize = 3;

/// What a trunk session is built from, whatever the family: the shapes it serves, the tail program
/// of each (fed the engine's maps) and the map each role of `engine.json` fills at each.
pub trait TrunkTails {
    /// `(height, width)` of each shape.
    fn hw(&self) -> &[(usize, usize)];

    /// The map of each role, per shape.
    fn roles(&self) -> &[RoleMaps];

    /// The tail program of each shape.
    fn programs(&self) -> &[Program];

    /// The shapes of a trunk session over these tails.
    fn specs(&self) -> Vec<ShapeSpec<'_>> {
        self.programs()
            .iter()
            .zip(self.hw())
            .map(|(tail, (h, w))| ShapeSpec {
                tail,
                input_bytes: CHANNELS * h * w,
            })
            .collect()
    }
}

/// Tails that know the device bytes of a session of an engine of any record they fit: the arena, the
/// input and, with the guard, the flags.
pub trait LeasedTails: TrunkTails + Clone + Send + 'static {
    /// The bytes of a session of `record`'s engine at batches up to `max_batch`, once the record is
    /// shown to be this family's.
    ///
    /// # Errors
    ///
    /// The text of the refusal.
    fn lease(&self, record: &EngineRecord, max_batch: usize, guard: bool) -> Result<u64, String>;
}

/// Why an engine cannot be the trunk of a session: the record and the engine, or the record and
/// the tail, disagree.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("the TensorRT engine does not match: {0}")]
pub struct Mismatch(pub String);

fn mismatch(text: String) -> Mismatch {
    Mismatch(text)
}

/// The layout of the engine's work, as its record states it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Plan {
    shapes: Vec<ShapeProfile>,
    /// The record's (and the engine's) profile of each served shape.
    profiles: Vec<u32>,
    hw: Vec<(usize, usize)>,
    channels: usize,
    input: String,
    outputs: Vec<String>,
    scratch: u64,
}

/// The first profile of `record` whose range contains `(h, w)`, and its index in the engine.
pub fn profile_of(record: &EngineRecord, (h, w): (usize, usize)) -> Option<(u32, &ProfileRecord)> {
    record
        .profiles
        .iter()
        .enumerate()
        .find(|(_, p)| p.shapes.contains((h, w)))
        .map(|(i, p)| (i as u32, p))
}

fn positive(value: i64, what: &str) -> Result<usize, Mismatch> {
    usize::try_from(value)
        .ok()
        .filter(|v| *v > 0)
        .ok_or_else(|| mismatch(format!("{what} is {value}")))
}

/// Bytes of one image of an output under `profile`: `rows * C` floats of its resolved shape.
fn output_bytes(profile: &ProfileRecord, name: &str) -> Result<u64, Mismatch> {
    let (_, shape) = profile
        .outputs
        .iter()
        .find(|(n, _)| n == name)
        .ok_or_else(|| {
            mismatch(format!(
                "profile {} resolves no shape for output {name}",
                profile.shapes
            ))
        })?;
    let [batch, rows, c] = shape[..] else {
        return Err(mismatch(format!(
            "output {name} resolves to {shape:?}, not [batch, rows, C]"
        )));
    };
    if batch != profile.max {
        return Err(mismatch(format!(
            "output {name} resolves to a batch of {batch} at the profile's largest, {}",
            profile.max
        )));
    }
    let floats = u64::try_from(rows * c).map_err(|_| mismatch(format!("output {name} size")))?;
    Ok(floats * 4)
}

impl Plan {
    fn of(
        record: &EngineRecord,
        hw: &[(usize, usize)],
        roles: &[RoleMaps],
    ) -> Result<Self, Mismatch> {
        let [input] = &record.inputs[..] else {
            return Err(mismatch(format!(
                "{} inputs; a trunk takes one image input",
                record.inputs.len()
            )));
        };
        let channels = match input.shape[..] {
            [_, c, _, _] => positive(c, "the input's channels")?,
            _ => return Err(mismatch(format!("input shape {:?}", input.shape))),
        };
        let mut shapes = Vec::with_capacity(hw.len());
        let mut profiles = Vec::with_capacity(hw.len());
        let mut scratch = 0;
        for (&(h, w), roles) in hw.iter().zip(roles) {
            let (index, profile) = profile_of(record, (h, w))
                .ok_or_else(|| mismatch(format!("no profile at {h}x{w}")))?;
            let outputs = record
                .outputs
                .iter()
                .map(|o| {
                    let map = roles
                        .iter()
                        .find(|(role, _)| *role == o.role)
                        .map(|(_, map)| *map)
                        .ok_or_else(|| {
                            mismatch(format!(
                                "output {} fills role {:?}, which the tail does not read",
                                o.name, o.role
                            ))
                        })?;
                    Ok(TrunkOutput {
                        name: o.name.clone(),
                        map,
                        bytes_per_image: output_bytes(profile, &o.name)?,
                    })
                })
                .collect::<Result<Vec<_>, Mismatch>>()?;
            // refused here by name: the layout would only count the maps and the outputs
            if let Some((role, _)) = roles
                .iter()
                .find(|(role, _)| !record.outputs.iter().any(|o| o.role == *role))
            {
                let filled: Vec<&str> = record.outputs.iter().map(|o| o.role.as_str()).collect();
                return Err(mismatch(format!(
                    "no output fills role {role:?}, which the tail reads; the outputs fill {filled:?}"
                )));
            }
            shapes.push(ShapeProfile {
                min_batch: positive(profile.min, "a profile's smallest batch")?,
                max_batch: positive(profile.max, "a profile's largest batch")?,
                input_bytes_per_image: channels * h * w,
                outputs,
            });
            profiles.push(index);
            scratch = scratch.max(profile.device_memory_bytes.unsigned_abs());
        }
        Ok(Self {
            shapes,
            profiles,
            hw: hw.to_vec(),
            channels,
            input: input.name.clone(),
            outputs: record.outputs.iter().map(|o| o.name.clone()).collect(),
            scratch,
        })
    }
}

/// The engine's trunk as its record states it: what the session's arena is planned and leased
/// for before the engine is deserialized. It binds and runs nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTrunk(Plan);

impl PlannedTrunk {
    /// The trunk `record` describes, serving `hw` (`(height, width)`) with the tail maps `roles`
    /// (one list per shape, in the same order).
    ///
    /// # Errors
    ///
    /// [`Mismatch`] for a shape with no profile, an output whose role the tail does not read, a
    /// role the tail reads that no output fills, or a record whose shapes are not a trunk's.
    pub fn of(
        record: &EngineRecord,
        hw: &[(usize, usize)],
        roles: &[RoleMaps],
    ) -> Result<Self, Mismatch> {
        Plan::of(record, hw, roles).map(Self)
    }
}

impl Trunk for PlannedTrunk {
    fn shapes(&self) -> &[ShapeProfile] {
        &self.0.shapes
    }

    fn scratch_bytes(&self) -> u64 {
        self.0.scratch
    }

    fn bind(&mut self, key: ContextKey, _at: &Bindings, _stream: u64) -> Result<(), TrunkError> {
        Err(TrunkError::Bind {
            key,
            reason: "a planned trunk has no engine".to_owned(),
        })
    }

    fn enqueue(&mut self, key: ContextKey, _stream: u64) -> Result<(), TrunkError> {
        Err(TrunkError::Enqueue {
            key,
            reason: "a planned trunk has no engine".to_owned(),
        })
    }
}

fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Float => "float32",
        DataType::Half => "float16",
        DataType::Uint8 => "uint8",
        DataType::Int8 => "int8",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::Bool => "bool",
        DataType::Fp8 | DataType::Bf16 | DataType::Int4 | DataType::Fp4 | DataType::E8m0 => "other",
    }
}

fn trt_failed(error: &TrtError) -> Mismatch {
    mismatch(error.to_string())
}

/// Step 8 of section 4.4: the engine's IO tensors, layouts, profiles and scratch are the record's.
///
/// # Errors
///
/// [`Mismatch`] naming what differs.
pub fn check_engine(engine: &Engine, record: &EngineRecord) -> Result<(), Mismatch> {
    let io = engine.io_tensors().map_err(|e| trt_failed(&e))?;
    let described = |t: &IoTensor| (t.name.clone(), dtype_name(t.dtype), t.shape.clone());
    let of_mode = |mode| io.iter().filter(move |t| t.mode == mode);
    let inputs: Vec<_> = of_mode(IoMode::Input).map(described).collect();
    let outputs: Vec<_> = of_mode(IoMode::Output).map(described).collect();
    let want_in: Vec<_> = record
        .inputs
        .iter()
        .map(|t| (t.name.clone(), t.dtype.as_str(), t.shape.clone()))
        .collect();
    let want_out: Vec<_> = record
        .outputs
        .iter()
        .map(|t| (t.name.clone(), t.dtype.as_str(), t.shape.clone()))
        .collect();
    if inputs != want_in || outputs != want_out {
        return Err(mismatch(format!(
            "the engine's IO is {inputs:?} and {outputs:?}, engine.json says {want_in:?} and {want_out:?}"
        )));
    }
    if let Some(t) = io
        .iter()
        .find(|t| t.formats.iter().any(|f| *f != TensorFormat::Linear))
    {
        return Err(mismatch(format!(
            "{} is not linear under every profile: {:?}",
            t.name, t.formats
        )));
    }
    check_profiles(engine, record)
}

fn check_profiles(engine: &Engine, record: &EngineRecord) -> Result<(), Mismatch> {
    let profiles = engine.profiles().map_err(|e| trt_failed(&e))?;
    if profiles.len() != record.profiles.len() {
        return Err(mismatch(format!(
            "the engine has {} profiles, engine.json {}",
            profiles.len(),
            record.profiles.len()
        )));
    }
    for (index, (got, want)) in profiles.iter().zip(&record.profiles).enumerate() {
        let input = &record.inputs[0];
        let dims =
            |batch: i64, (h, w): (usize, usize)| vec![batch, input.shape[1], h as i64, w as i64];
        let same = match &got.inputs[..] {
            [only] => {
                only.name == input.name
                    && only.min == dims(want.min, want.shapes.min)
                    && only.opt == dims(want.opt, want.shapes.opt)
                    && only.max == dims(want.max, want.shapes.max)
            }
            _ => false,
        };
        if !same {
            return Err(mismatch(format!(
                "profile {index} is {:?}, engine.json says {} batch {} to {} (opt {})",
                got.inputs, want.shapes, want.min, want.max, want.opt
            )));
        }
        let scratch = engine
            .device_memory_for_profile(index as u32)
            .map_err(|e| trt_failed(&e))?;
        if i64::try_from(scratch).ok() != Some(want.device_memory_bytes) {
            return Err(mismatch(format!(
                "profile {index} needs {scratch} scratch bytes, engine.json says {}",
                want.device_memory_bytes
            )));
        }
    }
    Ok(())
}

/// A context that could not be bound: the VRAM governor's refusal of memory `TensorRT` asked for
/// stays the typed refusal, anything else is its text.
pub(super) fn bind_error(key: ContextKey, error: LoadError) -> TrunkError {
    match error {
        LoadError::Vram(source) => TrunkError::Refused { key, source },
        other => TrunkError::Bind {
            key,
            reason: other.to_string(),
        },
    }
}

/// What a session that could not be loaded is to the load: a binding the governor refused is
/// [`LoadError::Vram`], anything else fails the load with its text.
#[must_use]
pub fn load_error(error: TrunkSessionError) -> LoadError {
    match error {
        TrunkSessionError::Trunk(TrunkError::Refused { source, .. }) => LoadError::Vram(source),
        other => LoadError::Failed(other.to_string()),
    }
}

/// A deserialized TensorRT engine as the trunk of a session (module docs).
pub struct TrtTrunk {
    // Field order is drop order: the contexts go before the engine they were made from.
    contexts: HashMap<ContextKey, Context>,
    plan: Plan,
    engine: Engine,
}

impl std::fmt::Debug for TrtTrunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrtTrunk")
            .field("shapes", &self.plan.hw)
            .field("contexts", &self.contexts.len())
            .finish_non_exhaustive()
    }
}

impl TrtTrunk {
    /// `engine` (deserialized from the plan `record` describes) serving `hw` with the tail maps
    /// `roles`, once it is shown to be what its record says.
    ///
    /// # Errors
    ///
    /// [`Mismatch`] for an engine that is not its record's (step 8 of section 4.4), or a record that
    /// [`PlannedTrunk::of`] refuses.
    pub fn new(
        engine: Engine,
        record: &EngineRecord,
        hw: &[(usize, usize)],
        roles: &[RoleMaps],
    ) -> Result<Self, Mismatch> {
        check_engine(&engine, record)?;
        Ok(Self {
            contexts: HashMap::new(),
            plan: Plan::of(record, hw, roles)?,
            engine,
        })
    }

    fn context(&self, key: ContextKey, stream: u64, at: &Bindings) -> Result<Context, TrtError> {
        let p = &self.plan;
        let (h, w) = p.hw[key.shape];
        let mut context = Context::new_user_managed(&self.engine)?;
        context.set_profile(p.profiles[key.shape], stream)?;
        context.set_input_shape(
            &p.input,
            &[key.batch as i64, p.channels as i64, h as i64, w as i64],
        )?;
        context.set_tensor_address(&p.input, at.input)?;
        for (name, address) in p.outputs.iter().zip(&at.outputs) {
            context.set_tensor_address(name, *address)?;
        }
        context.set_device_memory(at.scratch, p.scratch)?;
        Ok(context)
    }
}

impl Trunk for TrtTrunk {
    fn shapes(&self) -> &[ShapeProfile] {
        &self.plan.shapes
    }

    fn scratch_bytes(&self) -> u64 {
        self.plan.scratch
    }

    fn bind(&mut self, key: ContextKey, at: &Bindings, stream: u64) -> Result<(), TrunkError> {
        if key.shape >= self.plan.hw.len() || at.outputs.len() != self.plan.outputs.len() {
            return Err(TrunkError::Bind {
                key,
                reason: format!(
                    "{} output addresses for a context of shape {} of {}",
                    at.outputs.len(),
                    key.shape,
                    self.plan.hw.len()
                ),
            });
        }
        // the addresses to bind are the arena's, so it is on the card
        self.engine.workspace_allocated();
        let context = self
            .context(key, stream, at)
            .map_err(|e| bind_error(key, e.into()))?;
        self.contexts.insert(key, context);
        Ok(())
    }

    fn enqueue(&mut self, key: ContextKey, stream: u64) -> Result<(), TrunkError> {
        let context = self
            .contexts
            .get_mut(&key)
            .ok_or_else(|| TrunkError::Enqueue {
                key,
                reason: "no context was bound".to_owned(),
            })?;
        context.enqueue(stream).map_err(|e| TrunkError::Enqueue {
            key,
            reason: e.to_string(),
        })
    }
}
