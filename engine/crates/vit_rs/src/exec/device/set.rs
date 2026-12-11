//! [`ProgramSet`]: the programs of one model on a card, at FP32 ([`EagerSet`]) or at FP16 with the
//! FP32 rerun of an image that overflowed ([`HalfSet`], `gpu_nn`'s `PrecisionSessions`). The three
//! session types of the crate (PE, the CLIP towers, the plate reader) hold one and are built the
//! same way at either precision.

use gpu_nn::net::Program;
use gpu_nn::net::cuda::{DeviceSource, Outcome, Runner};
use gpu_nn::net::fp16::Precision;

use super::half::HalfSet;
use super::{DeviceError, EagerSet, Item};
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

/// Programs on a card at one precision.
pub(crate) enum ProgramSet {
    /// FP32 (or TF32 products): the reference forward, launched eagerly.
    Eager(Box<EagerSet>),
    /// FP16 graphs with the FP32 rerun of an overflowed image.
    Half(HalfSet),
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

    /// The FP16 set: see [`HalfSet::load`].
    pub(crate) fn load_half(
        runtime: &std::sync::Arc<gpu_nn::kernels::NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        items: Vec<Item>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        Ok(Self::Half(HalfSet::load(runtime, owner, items, max_batch)?))
    }

    /// The precision [`Self::run`] serves.
    pub(crate) fn precision(&self) -> Precision {
        match self {
            Self::Eager(_) => Precision::Fp32,
            Self::Half(_) => Precision::Fp16,
        }
    }

    /// The keys the set serves.
    pub(crate) fn keys(&self) -> Vec<usize> {
        match self {
            Self::Eager(set) => set.keys(),
            Self::Half(set) => set.keys(),
        }
    }

    /// The program of `key`.
    pub(crate) fn program(&self, key: usize) -> Option<&Program> {
        match self {
            Self::Eager(set) => set.program(key),
            Self::Half(set) => set.program(key),
        }
    }

    /// The bytes of the one arena allocation.
    pub(crate) fn arena_bytes(&self) -> usize {
        match self {
            Self::Eager(set) => set.arena_bytes(),
            Self::Half(set) => set.arena_bytes(),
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
            Self::Half(set) => set.run(key, (batch, per_image), input),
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
            Self::Half(set) => set.run_from_device(key, (batch, per_image), parts),
        }
    }

    /// Runs `batch` rows of token ids through the program of `key`. Token programs (the text
    /// towers) have no FP16 form: a half set refuses.
    pub(crate) fn run_ids(
        &mut self,
        key: usize,
        batch: usize,
        ids: &[i32],
    ) -> Result<Vec<f32>, DeviceError> {
        match self {
            Self::Eager(set) => set.run_ids(key, batch, ids),
            Self::Half(_) => Err(DeviceError::Batch(
                "a token program has no FP16 session".into(),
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
