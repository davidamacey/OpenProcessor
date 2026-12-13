//! [`DeviceSession`]: a lowered CLIP-family tower (the MobileCLIP image tower or a text tower) on a
//! card, run by `gpu_nn`'s device runner.
//!
//! The weights are the verified checkpoint's tensors re-laid for the program ([`super::build`])
//! and uploaded through the card's weight store; the activations live in one arena allocation made
//! when the session loads, with the launches of every batch size bound. A tower fed pixels (the
//! image tower) is a [`CapturedSet`] at FP32 or FP16: one CUDA graph per batch size, replayed by
//! every run, so it needs a kernel runtime of its own (card F3 of plan 12, as the PE has). A tower
//! fed token ids (the text towers) is an [`EagerSet`], launched step by step and FP32 only: its
//! input is ids, which a captured session does not take. The runner needs the `gelu`, `attn` and
//! `clip` areas besides the convolution areas it always has, and cuBLASLt; a binary without them
//! refuses before anything is read or allocated, and there is no fallback to the host path. The
//! model registry's scratch slot and governor lease come with the engine wiring (card P2.4).

mod from_device;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::linear::Math;
use gpu_nn::net::cuda::{LoadCounts, Runner};
use gpu_nn::net::{Program, ProgramInput};
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

use super::recipe::{Lowered, Recipe, build};
use crate::exec::{
    CapturedSet, DeviceError, EagerSet, Item, ModelFiles, Outcome, Precision, check_batch,
};
use crate::mobileclip::{self, MciSpec, Stop as ImageStop};
use crate::text::{self, Stop as TextStop, TextSpec};
use crate::weights::{self, Checkpoint};

/// The key of the one program of a tower.
const KEY: usize = 0;

/// How a tower is held on the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// Launched step by step.
    Eager,
    /// Replayed as captured CUDA graphs.
    Captured,
}

/// The form of a tower fed `input` at `precision`.
///
/// # Errors
///
/// [`DeviceError::Batch`] for a tower fed token ids at FP16 (it has no FP16 session) and for any
/// input but pixels or token ids.
fn form(input: ProgramInput, precision: Precision) -> Result<Form, DeviceError> {
    match (input, precision) {
        (ProgramInput::Planes { .. }, _) => Ok(Form::Captured),
        (ProgramInput::Tokens { .. }, Precision::Fp32) => Ok(Form::Eager),
        (ProgramInput::Tokens { .. }, Precision::Fp16) => Err(DeviceError::Batch(
            "a tower fed token ids has no FP16 session".into(),
        )),
        (ProgramInput::Maps(_) | ProgramInput::Values { .. }, _) => Err(DeviceError::Batch(
            "only a tower fed pixels or token ids is served".into(),
        )),
    }
}

/// A label for a program weight in errors and metrics.
fn weight_name(source: &Recipe) -> String {
    match source {
        Recipe::Plain(name) => name.clone(),
        other => format!("{other:?}"),
    }
}

/// The programs of a tower on the card, in the form its input decides ([`form`]).
enum Tower {
    /// The image tower: a captured graph per batch size.
    Image(CapturedSet),
    /// A text tower: eager launches.
    Text(Box<EagerSet>),
}

/// A tower on a card.
pub struct DeviceSession {
    tower: Tower,
    per_image: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("arena_bytes", &self.arena_bytes())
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

    /// [`Self::new`] at `precision`. A tower fed pixels captures a graph per batch size at either
    /// precision; at FP16 an image whose casts flagged a value FP16 cannot hold is rerun alone in
    /// FP32 ([`Outcome::fell_back`]). Its products are FP32 (no TF32: the MobileCLIP image tower has
    /// no setting that names it, and its FP32 forward is the exact one). Only a tower fed pixels has
    /// an FP16 session.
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
        let form = form(lowered.program.input, precision)?;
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
        let tower = match form {
            Form::Captured => Tower::Image(CapturedSet::load(
                runtime,
                owner,
                vec![item],
                max_batch,
                (precision, Math::Fp32),
            )?),
            Form::Eager => {
                let runner = Runner::load(runtime)?.with_transformer()?.with_clip()?;
                Tower::Text(Box::new(EagerSet::load(
                    runner,
                    owner,
                    vec![item],
                    (max_batch, per_image),
                )?))
            }
        };
        Ok(Self { tower, per_image })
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
        match &self.tower {
            Tower::Image(set) => set.precision(),
            Tower::Text(_) => Precision::Fp32,
        }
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
        match &self.tower {
            Tower::Image(set) => set.program(KEY),
            Tower::Text(set) => set.program(KEY),
        }
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        match &self.tower {
            Tower::Image(set) => set.arena_bytes(),
            Tower::Text(set) => set.arena_bytes(),
        }
    }

    /// What loading did: one eager pass and one captured graph per batch size for the image tower,
    /// at either precision, and none for a text tower. Traffic never changes it.
    #[must_use]
    pub fn load_counts(&self) -> LoadCounts {
        match &self.tower {
            Tower::Image(set) => set.load_counts(),
            Tower::Text(_) => LoadCounts {
                eager_passes: 0,
                graphs: 0,
            },
        }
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
        match &mut self.tower {
            Tower::Image(set) => set.run(KEY, (batch, self.per_image), input),
            Tower::Text(_) => Err(DeviceError::Batch("pixels given to a text tower".into())),
        }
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
        match &mut self.tower {
            Tower::Text(set) => set.run_ids(KEY, batch, ids),
            Tower::Image(_) => Err(DeviceError::Batch(
                "token ids given to the image tower".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIXELS: ProgramInput = ProgramInput::Planes { hw: (256, 256) };
    const IDS: ProgramInput = ProgramInput::Tokens {
        len: 77,
        vocab: 49_408,
    };

    #[test]
    fn a_tower_fed_pixels_is_captured_at_either_precision() {
        assert_eq!(form(PIXELS, Precision::Fp32).unwrap(), Form::Captured);
        assert_eq!(form(PIXELS, Precision::Fp16).unwrap(), Form::Captured);
    }

    #[test]
    fn a_tower_fed_token_ids_launches_eagerly_and_has_no_fp16_session() {
        assert_eq!(form(IDS, Precision::Fp32).unwrap(), Form::Eager);
        assert!(matches!(
            form(IDS, Precision::Fp16),
            Err(DeviceError::Batch(_))
        ));
    }
}
