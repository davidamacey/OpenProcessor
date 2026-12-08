//! [`DeviceSession`]: a model on a card, run by `gpu_nn`'s device runner.
//!
//! The weights are the manifest-verified, re-laid tensors of [`crate::weights::load`], uploaded
//! through the card's [`WeightStore`] (so a tensor two models share is resident once; the store
//! keys a tensor by the digest of the bytes it holds, here the kernel layout) and read by the
//! kernels from there. The activations live in one arena allocation made when the session loads,
//! sized for the largest planned batch; each batch size has its own plan and its own launches
//! ([`Bound`]). The kernel areas are checked before anything is allocated, and a binary without
//! them refuses ([`CudaRunError::AreaNotBuilt`]) instead of falling back to the host path.
//!
//! The model registry's scratch slots and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

use std::path::Path;
use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{Bound, CudaRunError, DeviceArena, DeviceInput, Runner};
use gpu_nn::net::host::Arena;
use gpu_runtime::{
    CudaDevice, Dtype, ModelId, ResidentTensor, Sha256Digest, WeightError, WeightStore,
};
use safetensors::tensor::TensorView;

use crate::arch::{Spec, lower};
use crate::manifest::Manifest;
use crate::weights::{self, LoadError};
use crate::{Detections, SpecError, plan};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// The architecture could not be lowered.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The weights were refused (missing, wrong shape or digest).
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The weight store refused a tensor (budget, hash, card).
    #[error(transparent)]
    Store(#[from] WeightError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] gpu_runtime::PlanError),
    /// The device runner refused or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The batch is empty, larger than the session was built for, or the input is the wrong size.
    #[error("{0}")]
    Batch(String),
}

/// A model resident on a card.
pub struct DeviceSession {
    runner: Runner,
    program: Program,
    weights: Vec<Arc<ResidentTensor<CudaDevice>>>,
    input: DeviceInput,
    // One per batch size, `bound[b - 1]`; they alias `arena`, which they keep alive.
    bound: Vec<Bound>,
    arena: DeviceArena,
    input_hw: (usize, usize),
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("max_batch", &self.bound.len())
            .field("arena_bytes", &self.arena.bytes())
            .finish_non_exhaustive()
    }
}

/// The model to load: its folder, manifest and architecture.
#[derive(Debug, Clone, Copy)]
pub struct ModelFiles<'a> {
    /// The folder holding `model.safetensors`.
    pub folder: &'a Path,
    /// Its manifest.
    pub manifest: &'a Manifest,
    /// Its architecture.
    pub spec: &'a Spec,
}

impl DeviceSession {
    /// Loads `model` on `runtime`'s card for batches of up to `max_batch` images at `input_hw`.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, before anything is allocated;
    /// [`DeviceError::Spec`], [`DeviceError::Load`] and [`DeviceError::Store`] for an architecture
    /// or weights that are refused; [`DeviceError::Batch`] for `max_batch == 0`.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        (input_hw, max_batch): ((usize, usize), usize),
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let runner = Runner::load(runtime)?;
        let lowered = lower(model.spec, input_hw)?;
        let host = weights::load(model.folder, model.manifest, &lowered.weights)?;
        let mut resident = Vec::with_capacity(host.len());
        for (plan, values) in lowered.weights.iter().zip(&host) {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let view = TensorView::new(Dtype::F32, vec![values.len()], &bytes).map_err(|e| {
                DeviceError::Batch(format!("tensor `{}` is not a tensor: {e}", plan.name))
            })?;
            // The bytes were checked against the manifest's digest of the checkpoint tensor; the
            // store keys what it holds, the kernel layout.
            resident.push(store.load(owner, &plan.name, &view, Sha256Digest::of(&bytes))?);
        }
        let plans: Vec<Arena> = (1..=max_batch)
            .map(|b| plan::arena(&lowered.program, b))
            .collect::<Result<_, _>>()?;
        let arena_bytes = plans.iter().map(|p| p.total_bytes).max().unwrap_or(0);
        let arena = runner.alloc_arena(arena_bytes)?;
        let input = runner.alloc_input(max_batch * 3 * input_hw.0 * input_hw.1)?;
        let bound = plans
            .iter()
            .enumerate()
            .map(|(i, p)| Bound::new(&runner, &lowered.program, p, i + 1, &arena))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            runner,
            program: lowered.program,
            weights: resident,
            input,
            bound,
            arena,
            input_hw,
        })
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena.bytes()
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][h][w]`) and returns each image's
    /// detections.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch or an input of the wrong size;
    /// [`DeviceError::Cuda`] when a launch or the copy fails.
    pub fn run(&mut self, batch: usize, input: &[u8]) -> Result<Vec<Detections>, DeviceError> {
        let (h, w) = self.input_hw;
        if batch == 0 || batch > self.bound.len() {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.bound.len()
            )));
        }
        if input.len() != batch * 3 * h * w {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of 3x{h}x{w}",
                input.len()
            )));
        }
        self.runner.upload_input(input, &mut self.input)?;
        let weights: Vec<_> = self.weights.iter().map(|t| t.buffer()).collect();
        let bound = &mut self.bound[batch - 1];
        bound.run(&self.runner, &self.input, &weights)?;
        let rows = bound.read_output(&self.runner)?;
        Ok(Detections::split(&rows, batch))
    }
}
