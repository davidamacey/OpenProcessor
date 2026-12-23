//! [`DeviceSession`]: the PE image encoder on a card, both shape buckets in one session, run by
//! `gpu_nn`'s device runner.
//!
//! The weights are the verified checkpoint's tensors re-laid for each bucket's program
//! ([`crate::weights::build`]) and uploaded through the card's [`WeightStore`]: the store keys a
//! tensor by the digest and shape of the bytes it holds, so a tensor both buckets use (every
//! block's projections and norms) is resident once, and only the position and rotary tables are
//! held per bucket. The activations of every bucket and batch size share one arena allocation made
//! when the session loads, sized for the largest plan, and each (bucket, batch) pair has its own
//! launches ([`Bound`]) and, at either precision, its own captured CUDA graph (card F3 of plan 12:
//! the FP32 forward is replayed from a graph, not launched step by step). The runner needs the
//! `gelu` and `attn` kernel areas and cuBLASLt ([`Runner::with_transformer`]); a binary without
//! them refuses before anything is read or allocated, and there is no fallback to the host path.
//!
//! The governor's lease for the arena is taken by the engine's builder before the session opens
//! (`frame_engine::models::wired`); the session allocates the arena itself and says so
//! ([`WeightStore::workspace_allocated`]).

mod captured;
mod from_device;

pub(crate) use captured::CapturedSet;

use std::path::Path;
use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::linear::Math;
use gpu_nn::net::Program;
pub use gpu_nn::net::cuda::Outcome;
use gpu_nn::net::cuda::{Bound, CudaRunError, DeviceArena, DeviceInput, LoadCounts, Runner};
pub use gpu_nn::net::fp16::Precision;
use gpu_nn::net::host::Arena;
use gpu_runtime::weights::HostTensor;
use gpu_runtime::{CudaDevice, ModelId, ResidentTensor, WeightError, WeightStore, parallel};

use crate::SpecError;
use crate::arch::{PeSpec, Stop, WeightSource, expected_tensors, lower};
use crate::manifest::Manifest;
use crate::plan;
use crate::weights::{self, LoadError};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// The card's FP16 session refused or failed: a program with no FP16 form, a weight FP16
    /// cannot hold, a kernel area that is not built, a batch or an input of the wrong size.
    #[error(transparent)]
    Session(#[from] gpu_nn::net::cuda::PrecisionError),
    /// The size is not a bucket of the model, the batch is empty or larger than the session was
    /// built for, or the input is the wrong size.
    #[error("{0}")]
    Batch(String),
    /// The device runner refused (an area or cuBLASLt is missing) or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The weight store refused a tensor (budget, hash, card).
    #[error(transparent)]
    Store(#[from] WeightError),
    /// The memory plan of a bucket overflowed.
    #[error(transparent)]
    Plan(#[from] gpu_runtime::PlanError),
    /// The weights were refused (missing, wrong shape or digest).
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The architecture could not be lowered at a bucket, or `run` was asked for another size.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The answer could not be decoded.
    #[error(transparent)]
    Decode(#[from] crate::cct::DecodeError),
}

/// Refuses a session built for no images.
///
/// # Errors
///
/// [`DeviceError::Batch`] for `max_batch == 0`.
pub(crate) fn check_batch(max_batch: usize) -> Result<(), DeviceError> {
    if max_batch == 0 {
        return Err(DeviceError::Batch(
            "a session serves at least one image".into(),
        ));
    }
    Ok(())
}

/// One program on the card: its weights resident and one bound launch list per batch size.
struct Resident {
    key: usize,
    program: Program,
    weights: Vec<Arc<ResidentTensor<CudaDevice>>>,
    // One per batch size, `bound[b - 1]`; they alias the set's arena, which they keep alive.
    bound: Vec<Bound>,
}

/// A program to load: its key (a PE bucket's position in its spec, 0 for a tower of one program), the
/// program and its weights by name and values.
pub(crate) struct Item {
    /// What `run` selects it by.
    pub key: usize,
    /// The launches.
    pub program: Program,
    /// The program's weights in [`gpu_nn::net::WeightId`] order, with a label for errors and metrics.
    pub weights: Vec<(String, Vec<f32>)>,
}

/// Token programs (the CLIP text towers) on a card at FP32, each for batches of up to `max_batch` rows, in
/// one arena allocation made when the set loads and sized for the largest plan, and one input buffer.
/// They are launched step by step: a captured session takes pixels, and a row of token ids is read
/// and checked against the vocabulary on every call. The runner needs the
/// areas of its programs and, for the transformer steps, cuBLASLt ([`Runner::with_transformer`]).
pub(crate) struct EagerSet {
    runner: Runner,
    residents: Vec<Resident>,
    input: DeviceInput,
    arena: DeviceArena,
    max_batch: usize,
}

impl EagerSet {
    /// Uploads every item's weights through the store (which keys a tensor by the digest and shape
    /// of the bytes it holds, so a tensor two programs share is resident once), plans every program
    /// at every batch size and binds it.
    pub(crate) fn load(
        runner: Runner,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        items: Vec<Item>,
        (max_batch, max_input_bytes): (usize, usize),
    ) -> Result<Self, DeviceError> {
        let mut lowered = Vec::with_capacity(items.len());
        for item in items {
            let tensors = parallel::map(item.weights, |(name, values)| {
                (name, HostTensor::f32(&values))
            });
            let resident = tensors
                .iter()
                .map(|(name, tensor)| store.load_host(owner, name, tensor))
                .collect::<Result<Vec<_>, _>>()?;
            lowered.push((item.key, item.program, resident));
        }
        let mut plans: Vec<Vec<Arena>> = Vec::with_capacity(lowered.len());
        for (_, program, _) in &lowered {
            plans.push(
                (1..=max_batch)
                    .map(|b| plan::arena(program, b))
                    .collect::<Result<_, _>>()?,
            );
        }
        let arena_bytes = plans
            .iter()
            .flatten()
            .map(|p| p.total_bytes)
            .max()
            .unwrap_or(0);
        let arena = runner.alloc_arena(arena_bytes)?;
        store.workspace_allocated(owner);
        let input = runner.alloc_input(max_batch * max_input_bytes)?;
        let mut residents = Vec::with_capacity(lowered.len());
        for ((key, program, weights), plans) in lowered.into_iter().zip(&plans) {
            let bound = plans
                .iter()
                .enumerate()
                .map(|(i, p)| Bound::new(&runner, &program, p, i + 1, &arena))
                .collect::<Result<Vec<_>, _>>()?;
            residents.push(Resident {
                key,
                program,
                weights,
                bound,
            });
        }
        Ok(Self {
            runner,
            residents,
            input,
            arena,
            max_batch,
        })
    }

    /// The program of `key`.
    pub(crate) fn program(&self, key: usize) -> Option<&Program> {
        self.residents
            .iter()
            .find(|r| r.key == key)
            .map(|r| &r.program)
    }

    /// The bytes of the one arena allocation.
    pub(crate) fn arena_bytes(&self) -> usize {
        self.arena.bytes()
    }

    /// Runs `batch` rows of token ids (`[batch][len]`) through the program of `key`, which must be
    /// fed ids, and returns its output buffer. The ids are checked against the program's
    /// vocabulary before anything is queued.
    pub(crate) fn run_ids(
        &mut self,
        key: usize,
        batch: usize,
        ids: &[i32],
    ) -> Result<Vec<f32>, DeviceError> {
        let Self {
            runner,
            residents,
            input: staged,
            max_batch,
            ..
        } = self;
        let resident = resident(residents, *max_batch, key, batch)?;
        resident.bound[batch - 1].upload_ids(runner, ids, staged)?;
        launch(runner, resident, batch, staged)
    }
}

/// The program of `key`, after the checks every run shares: a batch the set was built for.
fn resident(
    residents: &mut [Resident],
    max_batch: usize,
    key: usize,
    batch: usize,
) -> Result<&mut Resident, DeviceError> {
    if batch == 0 || batch > max_batch {
        return Err(DeviceError::Batch(format!(
            "a batch of {batch} on a session built for 1 to {max_batch}"
        )));
    }
    residents
        .iter_mut()
        .find(|r| r.key == key)
        .ok_or_else(|| DeviceError::Batch(format!("no program of key {key}")))
}

/// Queues the program of `resident` for `batch` inputs already uploaded and reads its output.
fn launch(
    runner: &Runner,
    resident: &mut Resident,
    batch: usize,
    staged: &DeviceInput,
) -> Result<Vec<f32>, DeviceError> {
    let weights: Vec<_> = resident.weights.iter().map(|t| t.buffer()).collect();
    let bound = &mut resident.bound[batch - 1];
    bound.run(runner, staged, &weights)?;
    Ok(bound.read_output(runner)?)
}

/// The math the linear layers of a session at `precision` multiply at. FP16 names none: its head
/// island keeps exact FP32 products, so the engine's TF32 setting (the default on compute
/// capability 8.0 and newer) must not reach it.
fn products(precision: Precision, named: Math) -> Math {
    match precision {
        Precision::Fp32 => named,
        Precision::Fp16 => Math::Fp32,
    }
}

/// The model on a card.
pub struct DeviceSession {
    set: CapturedSet,
    /// The `(height, width)` of every bucket; a bucket's position here is its key in `set`.
    shapes: Vec<(usize, usize)>,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("buckets", &self.shapes)
            .field("precision", &self.set.precision())
            .field("arena_bytes", &self.set.arena_bytes())
            .finish_non_exhaustive()
    }
}

/// The model to load: its folder, manifest and architecture (`S`, a family's spec).
#[derive(Debug)]
pub struct ModelFiles<'a, S> {
    /// The folder holding the weight file the manifest names.
    pub folder: &'a Path,
    /// Its manifest.
    pub manifest: &'a Manifest,
    /// Its architecture.
    pub spec: &'a S,
}

// By hand: the derive would ask `S: Copy`, and the fields are references.
impl<S> Clone for ModelFiles<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for ModelFiles<'_, S> {}

/// A label for a program weight in errors and metrics; a bucket's tables carry the bucket.
fn weight_name(source: &WeightSource, (height, width): (usize, usize)) -> String {
    match source {
        WeightSource::Plain(name) => name.clone(),
        other if height == width => format!("{other:?}@{height}"),
        other => format!("{other:?}@{height}x{width}"),
    }
}

impl DeviceSession {
    /// Loads `model` on `runtime`'s card for batches of up to `max_batch` images at every bucket
    /// of the spec, its linear layers multiplied at `math`: `Math::Fp32` is the exact forward the
    /// rung-3 parity judges, `Math::Tf32` the product forward on the TF32 tensor cores (every
    /// other step stays FP32).
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, or when cuBLASLt cannot be
    /// prepared, before anything is read or allocated; [`DeviceError::Spec`],
    /// [`DeviceError::Load`] and [`DeviceError::Store`] for an architecture or weights that are
    /// refused; [`DeviceError::Batch`] for `max_batch == 0`.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_, PeSpec>,
        max_batch: usize,
        math: Math,
    ) -> Result<Self, DeviceError> {
        Self::with_precision(runtime, owner, model, max_batch, (Precision::Fp32, math))
    }

    /// [`Self::new`] at `precision`, chosen as the detector and face crates choose theirs. At
    /// [`Precision::Fp16`] the activations are FP16 (products on the tensor cores with FP32
    /// accumulation, layer norm and attention softmax with FP32 statistics, the final
    /// normalisation in FP32), the weights are uploaded as FP16, every bucket's graphs are captured
    /// at FP16 only, and a batch in which an image's casts flagged a value FP16 cannot hold fails
    /// naming it (`fp16_non_finite`); `math` then names nothing (the head island keeps exact FP32
    /// products). At [`Precision::Fp32`] it is [`Self::new`]'s forward at `math`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; at FP16 also [`DeviceError::Session`] for a program with no FP16 form, a
    /// weight FP16 cannot hold, or a card below compute capability 8.0.
    pub fn with_precision(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_, PeSpec>,
        max_batch: usize,
        (precision, math): (Precision, Math),
    ) -> Result<Self, DeviceError> {
        check_batch(max_batch)?;
        let ckpt = weights::read(model.folder, model.manifest, &expected_tensors(model.spec))?;
        let mut items = Vec::new();
        for (key, &hw) in model.spec.buckets.iter().enumerate() {
            let one = lower(model.spec, hw, Stop::Embedding)?;
            let host = weights::build(&one.weights, &ckpt, model.spec, one.bucket)?;
            items.push(Item {
                key,
                program: one.program,
                weights: one
                    .weights
                    .iter()
                    .zip(host)
                    .map(|(plan, values)| (weight_name(&plan.source, hw), values))
                    .collect(),
            });
        }
        // The PE image encoder's fc1 and GELU run as one product at FP16 (plan 12, card F6).
        let set = CapturedSet::load_with(
            runtime,
            owner,
            items,
            max_batch,
            (
                (precision, products(precision, math)),
                precision == Precision::Fp16,
            ),
        )?;
        Ok(Self {
            set,
            shapes: model.spec.buckets.clone(),
        })
    }

    /// The key of the bucket `hw` in the set.
    pub(super) fn key_of(&self, hw: (usize, usize)) -> Result<usize, DeviceError> {
        self.shapes.iter().position(|&s| s == hw).ok_or_else(|| {
            SpecError::UnsupportedBucket {
                hw,
                buckets: self.shapes.clone(),
            }
            .into()
        })
    }

    /// The precision [`Self::run`] serves.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.set.precision()
    }

    /// The `(height, width)` of every input this session serves.
    #[must_use]
    pub fn buckets(&self) -> Vec<(usize, usize)> {
        self.shapes.clone()
    }

    /// The program of the bucket `hw`, `(height, width)`.
    #[must_use]
    pub fn program(&self, hw: (usize, usize)) -> Option<&Program> {
        self.key_of(hw).ok().and_then(|key| self.set.program(key))
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.set.arena_bytes()
    }

    /// What loading did: one eager pass and one captured graph per bucket and batch size, at either
    /// precision. Traffic never changes it.
    #[must_use]
    pub fn load_counts(&self) -> LoadCounts {
        self.set.load_counts()
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][height][width]`) at the bucket `hw`,
    /// `(height, width)`, and returns the embeddings, `[batch][output_dim]`, L2-normalised.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`].
    pub fn run(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        input: &[u8],
    ) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_at(hw, batch, input)?.rows)
    }

    /// [`Self::run`] with the precision the rows were computed in; at FP16 a batch in which an image
    /// overflowed fails naming it (`PrecisionError::NonFinite`), so the engine fails and counts it.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Spec`] for a size that is not a bucket; [`DeviceError::Batch`] for an empty
    /// or too large batch or an input of the wrong size; [`DeviceError::Cuda`] or
    /// [`DeviceError::Session`] when a launch or the copy fails.
    pub fn run_at(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        let key = self.key_of(hw)?;
        self.set.run(key, (batch, 3 * hw.0 * hw.1), input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engines_tf32_setting_reaches_an_fp32_session_and_never_an_fp16_one() {
        assert_eq!(products(Precision::Fp32, Math::Tf32), Math::Tf32);
        assert_eq!(products(Precision::Fp32, Math::Fp32), Math::Fp32);
        // An FP16 session refuses TF32 products (its head island is exact FP32), and the engine's
        // PE setting is TF32 on every card from 8.0 up, FP16 included.
        assert_eq!(products(Precision::Fp16, Math::Tf32), Math::Fp32);
    }
}
