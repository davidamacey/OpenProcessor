//! [`DeviceSession`]: a lowered CLIP-family tower (the MobileCLIP image tower or a text tower) on a
//! card, run by `gpu_nn`'s device runner.
//!
//! The shape of PE's session (`crate::exec::DeviceSession`), for one program instead of two
//! buckets: the weights are the verified checkpoint's tensors re-laid for the program
//! ([`super::build`]) and uploaded through the card's [`WeightStore`], the activations of every
//! batch size share one arena allocation made when the session loads, and each batch size has its
//! own launches ([`Bound`]). The runner needs the `gelu`, `attn` and `clip` areas, the `conv`, `yolo`
//! and `norm` areas it always has, and cuBLASLt; a binary without them refuses before anything is
//! read or allocated, and there is no fallback to the host path.
//!
//! The model registry's scratch slot and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

use std::path::Path;
use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::cuda::{Bound, CudaRunError, DeviceArena, DeviceInput, Runner};
use gpu_nn::net::host::Arena;
use gpu_nn::net::{Program, ProgramInput};
use gpu_runtime::{CudaDevice, ModelId, ResidentTensor, WeightError, WeightStore};

use super::recipe::{Lowered, Recipe, build};
use crate::SpecError;
use crate::manifest::Manifest;
use crate::mobileclip::{MciSpec, Stop as ImageStop};
use crate::plan;
use crate::text::{Stop as TextStop, TextSpec};
use crate::weights::{self, Checkpoint, LoadError};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// The batch is empty or larger than the session was built for, or the input is the wrong
    /// kind or size.
    #[error("{0}")]
    Batch(String),
    /// The device runner refused (an area or cuBLASLt is missing, an id is outside the vocabulary)
    /// or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The weight store refused a tensor (budget, hash, card).
    #[error(transparent)]
    Store(#[from] WeightError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] gpu_runtime::PlanError),
    /// The weights were refused (missing, wrong shape or digest).
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The architecture could not be lowered.
    #[error(transparent)]
    Spec(#[from] SpecError),
}

/// What a tower is fed.
#[derive(Debug, Clone, Copy)]
pub enum ClipInput<'a> {
    /// Planar `uint8` `[batch][3][size][size]`: the image tower.
    Planes(&'a [u8]),
    /// Token ids `[batch][len]`: a text tower.
    Tokens(&'a [i32]),
}

/// A tower on a card.
pub struct DeviceSession {
    runner: Runner,
    program: Program,
    weights: Vec<Arc<ResidentTensor<CudaDevice>>>,
    // One per batch size, `bound[b - 1]`; they alias the session's arena, which they keep alive.
    bound: Vec<Bound>,
    input: DeviceInput,
    arena: DeviceArena,
    max_batch: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("input", &self.program.input)
            .field("max_batch", &self.max_batch)
            .field("arena_bytes", &self.arena.bytes())
            .finish_non_exhaustive()
    }
}

/// A label for a program weight in errors and metrics.
fn weight_name(source: &Recipe, label: &str) -> String {
    match source {
        Recipe::Plain(name) => name.clone(),
        other => format!("{other:?}@{label}"),
    }
}

impl DeviceSession {
    /// Loads `lowered` with weights made from `ckpt` on `runtime`'s card for batches of up to
    /// `max_batch`; `label` names the model's own tables in the store.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, or when cuBLASLt cannot be prepared,
    /// before anything is read or allocated; [`DeviceError::Load`] and [`DeviceError::Store`] for
    /// weights that are refused; [`DeviceError::Batch`] for `max_batch == 0`.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        (lowered, ckpt, label): (Lowered, &Checkpoint, &str),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let runner = Runner::load(runtime)?.with_transformer()?.with_clip()?;
        let host = build(&lowered.weights, ckpt)?;
        let mut resident = Vec::with_capacity(host.len());
        for (weight, values) in lowered.weights.iter().zip(&host) {
            resident.push(store.load_f32(owner, &weight_name(&weight.source, label), values)?);
        }
        let program = lowered.program;
        let plans: Vec<Arena> = (1..=max_batch)
            .map(|b| plan::arena(&program, b))
            .collect::<Result<_, _>>()?;
        let arena_bytes = plans.iter().map(|p| p.total_bytes).max().unwrap_or(0);
        let arena = runner.alloc_arena(arena_bytes)?;
        let input = runner.alloc_input(program.input.bytes(max_batch))?;
        let bound = plans
            .iter()
            .enumerate()
            .map(|(i, p)| Bound::new(&runner, &program, p, i + 1, &arena))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            runner,
            program,
            weights: resident,
            bound,
            input,
            arena,
            max_batch,
        })
    }

    /// Loads the MobileCLIP image tower of `folder`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also the weight file's refusals.
    pub fn image(
        runtime: &Arc<NnRuntime>,
        store: (&WeightStore<CudaDevice>, &ModelId),
        model: ImageFiles<'_>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        let plan = crate::mobileclip::expected_tensors(model.spec, model.manifest)?;
        let ckpt = weights::read(model.folder, model.manifest, &plan)?;
        let lowered = crate::mobileclip::lower(model.spec, model.manifest, &ImageStop::Embedding)?;
        Self::new(runtime, store, (lowered, &ckpt, "image"), max_batch)
    }

    /// Loads the text tower of `folder` for rows of `model.tokens` ids.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also the weight file's refusals and a token count the tower does not serve.
    pub fn text(
        runtime: &Arc<NnRuntime>,
        store: (&WeightStore<CudaDevice>, &ModelId),
        model: TextFiles<'_>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        let plan = crate::text::expected_tensors(model.spec);
        let ckpt = weights::read(model.folder, model.manifest, &plan)?;
        let lowered = crate::text::lower(model.spec, model.tokens, TextStop::Embedding)?;
        Self::new(runtime, store, (lowered, &ckpt, "text"), max_batch)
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

    /// Runs `batch` rows and returns the program's output buffer, `[batch][rows][c]`: for the
    /// towers' `Embedding` stop, the L2-normalised embeddings `[batch][output_dim]`.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch, an input of the wrong kind or size;
    /// [`DeviceError::Cuda`] for an id outside the vocabulary or when a launch or the copy fails.
    pub fn run(&mut self, batch: usize, input: ClipInput<'_>) -> Result<Vec<f32>, DeviceError> {
        if batch == 0 || batch > self.max_batch {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.max_batch
            )));
        }
        let bound = &mut self.bound[batch - 1];
        match (self.program.input, input) {
            (ProgramInput::Planes { .. }, ClipInput::Planes(bytes)) => {
                let want = self.program.input.bytes(batch);
                if bytes.len() != want {
                    return Err(DeviceError::Batch(format!(
                        "{} input bytes, {want} expected for {batch} images",
                        bytes.len()
                    )));
                }
                self.runner.upload_input(bytes, &mut self.input)?;
            }
            (ProgramInput::Tokens { .. }, ClipInput::Tokens(ids)) => {
                bound.upload_ids(&self.runner, ids, &mut self.input)?;
            }
            (ProgramInput::Planes { .. }, ClipInput::Tokens(_)) => {
                return Err(DeviceError::Batch(
                    "token ids given to the image tower".into(),
                ));
            }
            (ProgramInput::Tokens { .. }, ClipInput::Planes(_)) => {
                return Err(DeviceError::Batch("pixels given to a text tower".into()));
            }
        }
        let weights: Vec<_> = self.weights.iter().map(|t| t.buffer()).collect();
        bound.run(&self.runner, &self.input, &weights)?;
        Ok(bound.read_output(&self.runner)?)
    }
}

/// The image tower to load: its folder, manifest and architecture.
#[derive(Debug, Clone, Copy)]
pub struct ImageFiles<'a> {
    /// The folder holding the weight file the manifest names.
    pub folder: &'a Path,
    /// Its manifest.
    pub manifest: &'a Manifest,
    /// Its architecture.
    pub spec: &'a MciSpec,
}

/// The text tower to load: its folder, manifest, architecture and the tokens per row it serves.
#[derive(Debug, Clone, Copy)]
pub struct TextFiles<'a> {
    /// The folder holding the weight file the manifest names.
    pub folder: &'a Path,
    /// Its manifest.
    pub manifest: &'a Manifest,
    /// Its architecture.
    pub spec: &'a TextSpec,
    /// Ids per row: the full context for a fixed-length tower, up to it otherwise.
    pub tokens: usize,
}
