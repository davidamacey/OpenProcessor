//! [`ProgramSet`]: the programs of one model on a card, launched eagerly ([`EagerSet`]) or replayed
//! as captured graphs at FP16 with the FP32 rerun of an image that overflowed ([`CapturedSet`],
//! `gpu_nn`'s `PrecisionSessions`). The CLIP towers hold one: the image tower is captured at FP16
//! only (its FP32 forward is eager, like the text towers', which are fed token ids and have no
//! captured form). The PE and the plate reader hold a [`CapturedSet`] themselves, at either
//! precision.

use gpu_nn::kernels::linear::Math;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{DeviceSource, Outcome, Runner};
use gpu_nn::net::fp16::Precision;

use super::captured::CapturedSet;
use super::{DeviceError, EagerSet, Item};
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

/// Programs on a card at one precision.
pub(crate) enum ProgramSet {
    /// FP32 (or TF32 products): the reference forward, launched eagerly.
    Eager(Box<EagerSet>),
    /// A captured graph per batch size, at FP32 or at FP16 with the FP32 rerun of an overflowed
    /// image.
    Captured(CapturedSet),
}

impl ProgramSet {
    /// The FP32 set: see [`EagerSet::load`].
    pub(crate) fn load(
        runner: Runner,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        items: Vec<Item>,
        sizes: (usize, usize),
    ) -> Result<Self, DeviceError> {
        Ok(Self::Eager(Box::new(EagerSet::load(
            runner, owner, items, sizes,
        )?)))
    }

    /// The FP16 captured set: see [`CapturedSet::load`].
    pub(crate) fn load_half(
        runtime: &std::sync::Arc<gpu_nn::kernels::NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        items: Vec<Item>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        Ok(Self::Captured(CapturedSet::load(
            runtime,
            owner,
            items,
            max_batch,
            (Precision::Fp16, Math::Fp32),
        )?))
    }

    /// The precision [`Self::run`] serves.
    pub(crate) fn precision(&self) -> Precision {
        match self {
            Self::Eager(_) => Precision::Fp32,
            Self::Captured(set) => set.precision(),
        }
    }

    /// The program of `key`.
    pub(crate) fn program(&self, key: usize) -> Option<&Program> {
        match self {
            Self::Eager(set) => set.program(key),
            Self::Captured(set) => set.program(key),
        }
    }

    /// The bytes of the one arena allocation.
    pub(crate) fn arena_bytes(&self) -> usize {
        match self {
            Self::Eager(set) => set.arena_bytes(),
            Self::Captured(set) => set.arena_bytes(),
        }
    }

    /// Runs `batch` inputs of `per_image` bytes each through the program of `key`: the output
    /// buffer, `[batch][rows][c]`, and what the precision came to.
    pub(crate) fn run(
        &mut self,
        key: usize,
        (batch, per_image): (usize, usize),
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        match self {
            Self::Eager(set) => Ok(fp32(set.run(key, (batch, per_image), input)?)),
            Self::Captured(set) => set.run(key, (batch, per_image), input),
        }
    }

    /// [`Self::run`] on input already on the card.
    pub(crate) fn run_from_device(
        &mut self,
        key: usize,
        (batch, per_image): (usize, usize),
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        match self {
            Self::Eager(set) => Ok(fp32(set.run_from_device(key, (batch, per_image), parts)?)),
            Self::Captured(set) => set.run_from_device(key, (batch, per_image), parts),
        }
    }

    /// Runs `batch` rows of token ids through the program of `key`. Token programs (the text
    /// towers) have no captured form: a captured set refuses.
    pub(crate) fn run_ids(
        &mut self,
        key: usize,
        batch: usize,
        ids: &[i32],
    ) -> Result<Vec<f32>, DeviceError> {
        match self {
            Self::Eager(set) => set.run_ids(key, batch, ids),
            Self::Captured(_) => Err(DeviceError::Batch(
                "a token program has no captured session".into(),
            )),
        }
    }
}

fn fp32(rows: Vec<f32>) -> Outcome {
    Outcome {
        rows,
        precision: Precision::Fp32,
        fell_back: false,
        reran: 0,
    }
}
