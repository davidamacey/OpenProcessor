//! [`DeviceSession`]: the plate reader on a card, run by `gpu_nn`'s device runner.
//!
//! The weights are the verified checkpoint's tensors re-laid for the program
//! ([`crate::cct::weights::build`]) and uploaded through the card's weight store; the activations
//! live in one arena allocation made when the session loads, with the launches of every batch size
//! bound and captured as a CUDA graph at either precision ([`crate::exec::CapturedSet`], shared with
//! the PE session). The runner needs the `attn` and `gelu` areas and cuBLASLt besides the
//! convolution areas; a binary without them refuses before anything is read or allocated, and
//! there is no fallback to the host path. The model registry's scratch slot and governor lease come with the engine wiring
//! (card P2.4).

mod from_device;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::linear::Math;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::LoadCounts;
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

use crate::cct::decode::{Read, read};
use crate::cct::graph::{CctWeight, Stop, lower};
use crate::cct::spec::CctSpec;
use crate::cct::tensors::expected_tensors;
use crate::cct::weights::build;
use crate::exec::{CapturedSet, DeviceError, Item, Outcome, Precision, check_batch};
use crate::weights;

/// The key of the one program of a reader.
const KEY: usize = 0;

/// The model to load: its folder, manifest and architecture.
pub type ModelFiles<'a> = crate::exec::ModelFiles<'a, CctSpec>;

/// The reader on a card.
pub struct DeviceSession {
    set: CapturedSet,
    classes: usize,
    per_image: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("arena_bytes", &self.set.arena_bytes())
            .finish_non_exhaustive()
    }
}

/// A label for a program weight in errors and metrics.
fn weight_name(source: &CctWeight) -> String {
    match source {
        CctWeight::Plain(name) => name.clone(),
        other => format!("{other:?}"),
    }
}

impl DeviceSession {
    /// Loads `model` on `runtime`'s card for batches of up to `max_batch` crops, in FP32.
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
        model: ModelFiles<'_>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        Self::with_precision(runtime, owner, model, (max_batch, Precision::Fp32))
    }

    /// [`Self::new`] at `precision`: at FP16 the graphs are captured at FP16 only and a crop whose
    /// casts flagged a value FP16 cannot hold fails its batch naming it (`fp16_non_finite`).
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; at FP16 also [`DeviceError::Session`] for a program with no FP16 form, a
    /// weight FP16 cannot hold or a card below compute capability 8.0.
    pub fn with_precision(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        model: ModelFiles<'_>,
        (max_batch, precision): (usize, Precision),
    ) -> Result<Self, DeviceError> {
        check_batch(max_batch)?;
        let ckpt = weights::read(model.folder, model.manifest, &expected_tensors(model.spec))?;
        let lowered = lower(model.spec, Stop::Logits)?;
        let host = build(&lowered.weights, &ckpt, model.spec)?;
        let per_image = 3 * model.spec.input_height * model.spec.input_width;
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
        let set = CapturedSet::load(
            runtime,
            owner,
            vec![item],
            max_batch,
            (precision, Math::Fp32),
        )?;
        Ok(Self {
            set,
            classes: model.spec.classes,
            per_image,
        })
    }

    /// The precision [`Self::run`] serves.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.set.precision()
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

    /// What loading did: one eager pass and one captured graph per batch size, at either
    /// precision. Traffic never changes it.
    #[must_use]
    pub fn load_counts(&self) -> LoadCounts {
        self.set.load_counts()
    }

    /// Runs `batch` crops of planar `uint8` RGB (`[batch][3][height][width]`) and returns the
    /// logits, `[batch][slots][classes]`.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for an empty or too large batch or an input of the wrong size;
    /// [`DeviceError::Cuda`] when a launch or the copy fails.
    pub fn run(&mut self, batch: usize, input: &[u8]) -> Result<Vec<f32>, DeviceError> {
        Ok(self.run_at(batch, input)?.rows)
    }

    /// [`Self::run`] with the precision the rows were computed in ([`Outcome::precision`]).
    ///
    /// # Errors
    ///
    /// As [`Self::run`].
    pub fn run_at(&mut self, batch: usize, input: &[u8]) -> Result<Outcome, DeviceError> {
        self.set.run(KEY, (batch, self.per_image), input)
    }

    /// [`Self::run`] and each crop's slots read.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; [`DeviceError::Decode`] for logits that are not finite.
    pub fn read(&mut self, batch: usize, input: &[u8]) -> Result<Vec<Read>, DeviceError> {
        let logits = self.run(batch, input)?;
        logits
            .chunks(logits.len() / batch)
            .map(|one| read(one, self.classes).map_err(DeviceError::from))
            .collect()
    }
}
