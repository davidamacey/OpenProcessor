//! [`DeviceSession`]: a lowered CLIP-family tower (the MobileCLIP image tower or a text tower) on a
//! card, run by `gpu_nn`'s device runner.
//!
//! The weights are the verified checkpoint's tensors re-laid for the program ([`super::build`])
//! and uploaded through the card's weight store; the activations live in one arena allocation made
//! when the session loads, with the launches of every batch size bound ([`crate::exec::ProgramSet`],
//! shared with the PE and plate-reader sessions). The runner needs the `gelu`, `attn` and `clip`
//! areas besides the convolution areas it always has, and cuBLASLt; a binary without them refuses
//! before anything is read or allocated, and there is no fallback to the host path. The model
//! registry's scratch slot and governor lease come with the engine wiring (card P2.4).

mod from_device;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::cuda::Runner;
use gpu_nn::net::{Program, ProgramInput};
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

use super::recipe::{Lowered, Recipe, build};
use crate::exec::{DeviceError, Item, ModelFiles, Outcome, Precision, ProgramSet, check_batch};
use crate::mobileclip::{self, MciSpec, Stop as ImageStop};
use crate::text::{self, Stop as TextStop, TextSpec};
use crate::weights::{self, Checkpoint};

/// The key of the one program of a tower.
const KEY: usize = 0;

/// A label for a program weight in errors and metrics.
fn weight_name(source: &Recipe) -> String {
    match source {
        Recipe::Plain(name) => name.clone(),
        other => format!("{other:?}"),
    }
}

/// A tower on a card.
pub struct DeviceSession {
    set: ProgramSet,
    per_image: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("arena_bytes", &self.set.arena_bytes())
            .finish_non_exhaustive()
    }
}

impl DeviceSession {
    /// Loads `lowered` with weights made from `ckpt` on `runtime`'s card for batches of up to
    /// `max_batch`, in FP32.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, or when cuBLASLt cannot be prepared,
    /// before anything is read or allocated; [`DeviceError::Load`] and [`DeviceError::Store`] for
    /// weights that are refused; [`DeviceError::Batch`] for `max_batch == 0`.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        (lowered, ckpt): (Lowered, &Checkpoint),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        Self::with_precision(
            runtime,
            owner,
            (lowered, ckpt),
            (max_batch, Precision::Fp32),
        )
    }

    /// [`Self::new`] at `precision`: at FP16 the tower's graphs are captured at FP16 only and an
    /// image whose casts flagged a value FP16 cannot hold is rerun alone in FP32
    /// ([`Outcome::fell_back`]). Only a tower fed pixels has an FP16 session.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; at FP16 also [`DeviceError::Session`] for a program with no FP16 form, a
    /// weight FP16 cannot hold or a card below compute capability 8.0, and [`DeviceError::Batch`]
    /// for a tower fed token ids.
    pub fn with_precision(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        (lowered, ckpt): (Lowered, &Checkpoint),
        (max_batch, precision): (usize, Precision),
    ) -> Result<Self, DeviceError> {
        check_batch(max_batch)?;
        let host = build(&lowered.weights, ckpt)?;
        let per_image = lowered.program.input.bytes(1);
        let item = Item {
            key: KEY,
            program: lowered.program,
            weights: lowered
                .weights
                .iter()
                .zip(host)
                .map(|(plan, values)| (weight_name(&plan.source), values))
                .collect(),
        };
        let set = match precision {
            Precision::Fp32 => {
                let runner = Runner::load(runtime)?.with_transformer()?.with_clip()?;
                ProgramSet::load(runner, owner, vec![item], (max_batch, per_image))?
            }
            Precision::Fp16 => ProgramSet::load_half(runtime, owner, vec![item], max_batch)?,
        };
        Ok(Self { set, per_image })
    }

    /// Loads the MobileCLIP image tower of `model.folder`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also the weight file's refusals.
    pub fn image(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_, MciSpec>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        Self::image_with_precision(runtime, owner, model, (max_batch, Precision::Fp32))
    }

    /// [`Self::image`] at `precision` ([`Self::with_precision`]).
    ///
    /// # Errors
    ///
    /// As [`Self::with_precision`]; also the weight file's refusals.
    pub fn image_with_precision(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_, MciSpec>,
        sizes: (usize, Precision),
    ) -> Result<Self, DeviceError> {
        let plan = mobileclip::expected_tensors(model.spec, model.manifest)?;
        let ckpt = weights::read(model.folder, model.manifest, &plan)?;
        let lowered = mobileclip::lower(model.spec, model.manifest, &ImageStop::Embedding)?;
        Self::with_precision(runtime, owner, (lowered, &ckpt), sizes)
    }

    /// The precision [`Self::run_image`] serves.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.set.precision()
    }

    /// Loads the text tower of `model.folder` for rows of `tokens` ids: the full context for a
    /// fixed-length tower, up to it otherwise.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also the weight file's refusals and a token count the tower does not serve.
    pub fn text(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        (model, tokens): (ModelFiles<'_, TextSpec>, usize),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        let plan = text::expected_tensors(model.spec);
        let ckpt = weights::read(model.folder, model.manifest, &plan)?;
        let lowered = text::lower(model.spec, tokens, TextStop::Embedding)?;
        Self::new(runtime, owner, (lowered, &ckpt), max_batch)
    }

    /// The program.
    #[must_use]
    pub fn program(&self) -> Option<&Program> {
        self.set.program(KEY)
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.set.arena_bytes()
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][size][size]`) and returns the
    /// embeddings, `[batch][output_dim]`, L2-normalised.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch, an input of the wrong size or a
    /// text tower; [`DeviceError::Cuda`] when a launch or the copy fails.
    pub fn run_image(&mut self, batch: usize, input: &[u8]) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_image_at(batch, input)?.rows)
    }

    /// [`Self::run_image`] with what the precision came to ([`Outcome::fell_back`]).
    ///
    /// # Errors
    ///
    /// As [`Self::run_image`].
    pub fn run_image_at(&mut self, batch: usize, input: &[u8]) -> Result<Outcome, DeviceError> {
        if !matches!(
            self.set.program(KEY).map(|p| p.input),
            Some(ProgramInput::Planes { .. })
        ) {
            return Err(DeviceError::Batch("pixels given to a text tower".into()));
        }
        self.set.run(KEY, (batch, self.per_image), input)
    }

    /// Runs `batch` rows of token ids (`[batch][len]`) and returns the embeddings,
    /// `[batch][output_dim]`, L2-normalised.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch or the image tower;
    /// [`DeviceError::Cuda`] for ids of the wrong count or outside the vocabulary (named, with the
    /// position) or when a launch or the copy fails.
    pub fn run_text(&mut self, batch: usize, ids: &[i32]) -> Result<Vec<f32>, DeviceError> {
        if !matches!(
            self.set.program(KEY).map(|p| p.input),
            Some(ProgramInput::Tokens { .. })
        ) {
            return Err(DeviceError::Batch(
                "token ids given to the image tower".into(),
            ));
        }
        self.set.run_ids(KEY, batch, ids)
    }
}
