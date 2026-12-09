//! [`DeviceSession`]: a network on a card, run by `gpu_nn`'s device runner.
//!
//! The weights are the checkpoint's tensors re-laid for the program ([`crate::recipe::build`]) and
//! uploaded through the card's [`WeightStore`] (a tensor two models share is resident once; the store
//! keys a tensor by the digest of the bytes it holds). The activations live in one arena allocation made
//! when the session loads, sized for the largest planned batch; each batch size has its own plan and its
//! own launches ([`Bound`]). The kernel areas are checked before anything is allocated, and a binary
//! without them refuses ([`CudaRunError::AreaNotBuilt`]) instead of falling back to the host path.
//!
//! The model registry's scratch slots and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

mod from_device;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::cuda::{Bound, CudaRunError, DeviceArena, DeviceInput, Runner};
use gpu_nn::net::host::Arena;
use gpu_nn::net::{Program, Step};
use gpu_runtime::{CudaDevice, ModelId, ResidentTensor, WeightError, WeightStore};

use crate::Lowered;
use crate::plan;
use crate::recipe::build;
use crate::weights::{Checkpoint, LoadError};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// The weights were refused (missing, wrong shape or size).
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

/// A network resident on a card.
pub struct DeviceSession {
    runner: Runner,
    program: Program,
    weights: Vec<Arc<ResidentTensor<CudaDevice>>>,
    input: DeviceInput,
    // One per batch size, `bound[b - 1]`; they alias `arena`, which they keep alive.
    bound: Vec<Bound>,
    arena: DeviceArena,
    per_image: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("max_batch", &self.bound.len())
            .field("arena_bytes", &self.arena.bytes())
            .finish_non_exhaustive()
    }
}

impl DeviceSession {
    /// Loads `lowered` with weights made from `ckpt` on `runtime`'s card for batches of up to
    /// `max_batch` images.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built (or cuBLASLt that cannot be prepared),
    /// before anything is allocated; [`DeviceError::Load`] and [`DeviceError::Store`] for weights that
    /// are refused; [`DeviceError::Batch`] for `max_batch == 0`.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        (lowered, ckpt): (Lowered, &Checkpoint),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let mut runner = Runner::load(runtime)?;
        if lowered
            .program
            .steps
            .iter()
            .any(|s| matches!(s, Step::MapLinear(_)))
        {
            runner = runner.with_linear()?;
        }
        let host = build(&lowered.weights, ckpt)?;
        let mut resident = Vec::with_capacity(host.len());
        for (plan, values) in lowered.weights.iter().zip(&host) {
            let label = match &plan.recipe {
                crate::recipe::Recipe::Plain(name) => name.clone(),
                other => format!("{other:?}"),
            };
            resident.push(store.load_f32(owner, &label, values)?);
        }
        let plans: Vec<Arena> = (1..=max_batch)
            .map(|b| plan::arena(&lowered.program, b))
            .collect::<Result<_, _>>()?;
        let arena_bytes = plans.iter().map(|p| p.total_bytes).max().unwrap_or(0);
        let arena = runner.alloc_arena(arena_bytes)?;
        let per_image = lowered.program.input.bytes(1);
        let input = runner.alloc_input(max_batch * per_image)?;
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
            per_image,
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

    /// Runs `batch` images of planar `uint8` input and returns the output buffer,
    /// `[batch][rows][c]`.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch or an input of the wrong size;
    /// [`DeviceError::Cuda`] when a launch or the copy fails.
    pub fn run(&mut self, batch: usize, input: &[u8]) -> Result<Vec<f32>, DeviceError> {
        if batch == 0 || batch > self.bound.len() {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.bound.len()
            )));
        }
        if input.len() != batch * self.per_image {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of {} bytes",
                input.len(),
                self.per_image
            )));
        }
        self.runner.upload_input(input, &mut self.input)?;
        let weights: Vec<_> = self.weights.iter().map(|t| t.buffer()).collect();
        let bound = &mut self.bound[batch - 1];
        bound.run(&self.runner, &self.input, &weights)?;
        Ok(bound.read_output(&self.runner)?)
    }
}
