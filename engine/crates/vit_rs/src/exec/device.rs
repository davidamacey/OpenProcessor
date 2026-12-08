//! [`DeviceSession`]: the PE image encoder on a card, both shape buckets in one session, run by
//! `gpu_nn`'s device runner.
//!
//! The weights are the verified checkpoint's tensors re-laid for each bucket's program
//! ([`crate::weights::build`]) and uploaded through the card's [`WeightStore`]: the store keys a
//! tensor by the digest and shape of the bytes it holds, so a tensor both buckets use (every
//! block's projections and norms) is resident once, and only the position and rotary tables are
//! held per bucket. The activations of every bucket and batch size share one arena allocation made
//! when the session loads, sized for the largest plan, and each (bucket, batch) pair has its own
//! launches ([`Bound`]). The runner needs the `gelu` and `attn` kernel areas and cuBLASLt
//! ([`Runner::with_transformer`]); a binary without them refuses before anything is read or
//! allocated, and there is no fallback to the host path.
//!
//! The model registry's scratch slot and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

use std::path::Path;
use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{Bound, CudaRunError, DeviceArena, DeviceInput, Runner};
use gpu_nn::net::host::Arena;
use gpu_runtime::{CudaDevice, ModelId, ResidentTensor, WeightError, WeightStore};

use crate::SpecError;
use crate::arch::{PeSpec, Stop, WeightSource, expected_tensors, lower};
use crate::manifest::Manifest;
use crate::plan;
use crate::weights::{self, LoadError};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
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
}

/// One shape bucket on the card.
struct Resident {
    size: usize,
    program: Program,
    weights: Vec<Arc<ResidentTensor<CudaDevice>>>,
    // One per batch size, `bound[b - 1]`; they alias the session's arena, which they keep alive.
    bound: Vec<Bound>,
}

/// The model on a card.
pub struct DeviceSession {
    runner: Runner,
    buckets: Vec<Resident>,
    input: DeviceInput,
    arena: DeviceArena,
    max_batch: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field(
                "buckets",
                &self.buckets.iter().map(|b| b.size).collect::<Vec<_>>(),
            )
            .field("max_batch", &self.max_batch)
            .field("arena_bytes", &self.arena.bytes())
            .finish_non_exhaustive()
    }
}

/// The model to load: its folder, manifest and architecture.
#[derive(Debug, Clone, Copy)]
pub struct ModelFiles<'a> {
    /// The folder holding the weight file the manifest names.
    pub folder: &'a Path,
    /// Its manifest.
    pub manifest: &'a Manifest,
    /// Its architecture.
    pub spec: &'a PeSpec,
}

/// A label for a program weight in errors and metrics; a bucket's tables carry the bucket.
fn weight_name(source: &WeightSource, size: usize) -> String {
    match source {
        WeightSource::Plain(name) => name.clone(),
        other => format!("{other:?}@{size}"),
    }
}

impl DeviceSession {
    /// Loads `model` on `runtime`'s card for batches of up to `max_batch` images at every bucket
    /// of the spec.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, or when cuBLASLt cannot be
    /// prepared, before anything is read or allocated; [`DeviceError::Spec`],
    /// [`DeviceError::Load`] and [`DeviceError::Store`] for an architecture or weights that are
    /// refused; [`DeviceError::Batch`] for `max_batch == 0`.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let runner = Runner::load(runtime)?.with_transformer()?;
        let ckpt = weights::read(model.folder, model.manifest, &expected_tensors(model.spec))?;
        let mut lowered = Vec::new();
        for &size in &model.spec.buckets {
            let one = lower(model.spec, size, Stop::Embedding)?;
            let host = weights::build(&one.weights, &ckpt, model.spec, one.bucket)?;
            let mut resident = Vec::with_capacity(host.len());
            for (plan, values) in one.weights.iter().zip(&host) {
                let name = weight_name(&plan.source, size);
                // The checkpoint's tensors were checked against the manifest's digests; the store
                // keys what it holds, the kernel layout.
                resident.push(store.load_f32(owner, &name, values)?);
            }
            lowered.push((size, one.program, resident));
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
        let widest = model.spec.buckets.iter().max().copied().unwrap_or(0);
        let input = runner.alloc_input(max_batch * 3 * widest * widest)?;
        let mut buckets = Vec::with_capacity(lowered.len());
        for ((size, program, weights), plans) in lowered.into_iter().zip(&plans) {
            let bound = plans
                .iter()
                .enumerate()
                .map(|(i, p)| Bound::new(&runner, &program, p, i + 1, &arena))
                .collect::<Result<Vec<_>, _>>()?;
            buckets.push(Resident {
                size,
                program,
                weights,
                bound,
            });
        }
        Ok(Self {
            runner,
            buckets,
            input,
            arena,
            max_batch,
        })
    }

    /// The input sides this session serves.
    #[must_use]
    pub fn buckets(&self) -> Vec<usize> {
        self.buckets.iter().map(|b| b.size).collect()
    }

    /// The program of the bucket of side `size`.
    #[must_use]
    pub fn program(&self, size: usize) -> Option<&Program> {
        self.buckets
            .iter()
            .find(|b| b.size == size)
            .map(|b| &b.program)
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena.bytes()
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][size][size]`) at the bucket of
    /// side `size` and returns the embeddings, `[batch][output_dim]`, L2-normalised.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Spec`] for a size that is not a bucket; [`DeviceError::Batch`] for an empty
    /// or too large batch or an input of the wrong size; [`DeviceError::Cuda`] when a launch or
    /// the copy fails.
    pub fn run(
        &mut self,
        size: usize,
        batch: usize,
        input: &[u8],
    ) -> Result<Vec<f32>, DeviceError> {
        let Some(bucket) = self.buckets.iter_mut().find(|b| b.size == size) else {
            return Err(SpecError::UnsupportedBucket {
                size,
                buckets: self.buckets.iter().map(|b| b.size).collect(),
            }
            .into());
        };
        if batch == 0 || batch > self.max_batch {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.max_batch
            )));
        }
        if input.len() != batch * 3 * size * size {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of 3x{size}x{size}",
                input.len()
            )));
        }
        self.runner.upload_input(input, &mut self.input)?;
        let weights: Vec<_> = bucket.weights.iter().map(|t| t.buffer()).collect();
        let bound = &mut bucket.bound[batch - 1];
        bound.run(&self.runner, &self.input, &weights)?;
        Ok(bound.read_output(&self.runner)?)
    }
}
