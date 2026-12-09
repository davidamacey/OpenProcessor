//! [`DeviceSession`]: a model on a card, run by `gpu_nn`'s device runner.
//!
//! The weights are the manifest-verified, re-laid tensors of [`crate::weights::load`], uploaded
//! through the card's [`WeightStore`] (so a tensor two models share is resident once; the store
//! keys a tensor by the digest of the bytes it holds, here the kernel layout) and read by the
//! kernels from there. The activations live in one arena allocation made when the session loads,
//! sized for the largest planned batch; each batch size has its own plan and its own launches
//! ([`Bound`]). Every batch size is run once and captured as a CUDA graph when the session loads
//! ([`CapturedSession`]); `run(b)` uploads the input and replays the graph of `b`. The kernel areas
//! are checked before anything is allocated, and a binary without them refuses
//! ([`CudaRunError::AreaNotBuilt`]) instead of falling back to the host path.
//!
//! The model registry's scratch slots and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

use std::path::Path;
use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::cuda::{Bound, CapturedSession, CudaRunError, Runner};
use gpu_nn::net::host::Arena;
use gpu_nn::net::{Program, RowForm, Step};
use gpu_runtime::{CudaDevice, ModelId, WeightError, WeightStore};

use crate::arch::{Spec, Task, lower};
use crate::manifest::Manifest;
use crate::weights::{self, LoadError};
use crate::{Answer, SpecError, plan};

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
    captured: CapturedSession,
    program: Program,
    arena_bytes: usize,
    input_hw: (usize, usize),
    task: Task,
    classes: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("max_batch", &self.captured.max_batch())
            .field("arena_bytes", &self.arena_bytes)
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
    /// or weights that are refused; [`DeviceError::Batch`] for `max_batch == 0`; [`DeviceError::Cuda`]
    /// for a failed eager pass or capture of any batch size.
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
        let lowered = lower(model.spec, input_hw)?;
        let runner = runner_for(runtime, &lowered.program)?;
        let host = weights::load(model.folder, model.manifest, &lowered.weights)?;
        let mut resident = Vec::with_capacity(host.len());
        for (plan, values) in lowered.weights.iter().zip(&host) {
            // The values were checked against the manifest's digest of the checkpoint tensor; the
            // store keys what it holds, the kernel layout.
            resident.push(store.load_f32(owner, &plan.name, values)?);
        }
        let plans: Vec<Arena> = (1..=max_batch)
            .map(|b| plan::arena(&lowered.program, b, plan::Precision::Fp32))
            .collect::<Result<_, _>>()?;
        let arena_bytes = plans.iter().map(|p| p.total_bytes).max().unwrap_or(0);
        let arena = runner.alloc_arena(arena_bytes)?;
        let input = runner.alloc_input(max_batch * 3 * input_hw.0 * input_hw.1)?;
        let bound = plans
            .iter()
            .enumerate()
            .map(|(i, p)| Bound::new(&runner, &lowered.program, p, i + 1, &arena))
            .collect::<Result<Vec<_>, _>>()?;
        let weight_buffers: Vec<_> = resident.iter().map(|t| t.buffer()).collect();
        let captured = CapturedSession::capture(
            runner,
            bound,
            input,
            (&weight_buffers, Box::new(resident.clone())),
        )?;
        Ok(Self {
            captured,
            program: lowered.program,
            arena_bytes: arena.bytes(),
            input_hw,
            task: model.spec.task,
            classes: model.spec.class_names.len(),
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
        self.arena_bytes
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][h][w]`) and returns each image's
    /// answer by the model's task.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch or an input of the wrong size;
    /// [`DeviceError::Cuda`] when a launch, the copy or the replay fails.
    pub fn run(&mut self, batch: usize, input: &[u8]) -> Result<Vec<Answer>, DeviceError> {
        let (h, w) = self.input_hw;
        if batch == 0 || batch > self.captured.max_batch() {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.captured.max_batch()
            )));
        }
        if input.len() != batch * 3 * h * w {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of 3x{h}x{w}",
                input.len()
            )));
        }
        let rows = self.captured.run(batch, input)?;
        Ok(Answer::split(self.task, self.classes, &rows, batch))
    }
}

/// A runner with the launchers the program's steps need: cuBLASLt for the classifier's linear
/// layer, the `obb` area for the oriented-box steps; the others stay unloaded, so a detector needs
/// neither built.
fn runner_for(runtime: &Arc<NnRuntime>, program: &Program) -> Result<Runner, CudaRunError> {
    let linear = program.steps.iter().any(|s| matches!(s, Step::Linear(_)));
    let oriented = program.steps.iter().any(|s| {
        matches!(s, Step::ObbDecode(_) | Step::ObbNms(_))
            || matches!(s, Step::Decode(d) if d.form == RowForm::Oriented)
    });
    let mut runner = Runner::load(runtime)?;
    if linear {
        runner = runner.with_linear()?;
    }
    if oriented {
        runner = runner.with_obb()?;
    }
    Ok(runner)
}
