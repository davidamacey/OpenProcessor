//! [`HalfSet`]: the programs of a model at FP16 on a card, one `PrecisionSessions` per program in
//! one shared arena.
//!
//! The sessions share the runtime's stream and the arena of the largest plan of the set
//! ([`PrecisionSessions::shared_arena`], [`PrecisionSessions::load_in`]); they run one at a time. The
//! weights are uploaded once through the store (a tensor two programs share is resident once). An
//! image whose casts flagged a value FP16 cannot hold is rerun alone in FP32, eagerly, by the
//! session; the set reports it in the [`Outcome`] and counts nothing itself: the counters
//! (`op_frame_engine_model_fp16_fallbacks`, `_reruns`) are the engine's, read from the outcome.

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::ProgramInput;
use gpu_nn::net::cuda::{
    DeviceArena, DeviceSource, Model, Outcome, PrecisionError, PrecisionSessions,
};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

use super::{DeviceError, Item};

struct Resident {
    key: usize,
    program: Program,
    sessions: PrecisionSessions,
}

/// FP16 sessions of the programs of one model.
pub(crate) struct HalfSet {
    residents: Vec<Resident>,
    arena: DeviceArena,
}

impl HalfSet {
    /// Loads every item as an FP16 session for batches of up to `max_batch` images, all in one
    /// arena. The convolution tiles are the heuristic's: the products of a transformer are
    /// cuBLASLt's, and the few convolutions left (squeeze-excite, the plate reader's stem) are
    /// small.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for `max_batch == 0` or a program fed token ids;
    /// [`DeviceError::Session`] for a program with no FP16 form, a weight FP16 cannot hold, a
    /// kernel area that is not built or a refused tensor.
    pub(crate) fn load(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        items: Vec<Item>,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        super::check_batch(max_batch)?;
        if items
            .iter()
            .any(|i| !matches!(i.program.input, ProgramInput::Planes { .. }))
        {
            return Err(DeviceError::Batch(
                "only a program fed pixels has an FP16 session".into(),
            ));
        }
        let programs: Vec<&Program> = items.iter().map(|i| &i.program).collect();
        let arena = PrecisionSessions::shared_arena(runtime, &programs, (max_batch, true))?;
        let tiles = TuneTable::new();
        let mut residents = Vec::with_capacity(items.len());
        for item in items {
            let Item {
                key,
                program,
                weights,
            } = item;
            let (labels, values): (Vec<String>, Vec<Vec<f32>>) = weights.into_iter().unzip();
            let sessions = PrecisionSessions::load_in(
                runtime,
                owner,
                Model {
                    program: &program,
                    labels: labels.iter().map(String::as_str).collect(),
                    weights: values,
                },
                (max_batch, true, &Tiles(&tiles)),
                Some(&arena),
            )?;
            residents.push(Resident {
                key,
                program,
                sessions,
            });
        }
        Ok(Self { residents, arena })
    }

    pub(crate) fn keys(&self) -> Vec<usize> {
        self.residents.iter().map(|r| r.key).collect()
    }

    pub(crate) fn program(&self, key: usize) -> Option<&Program> {
        self.residents
            .iter()
            .find(|r| r.key == key)
            .map(|r| &r.program)
    }

    pub(crate) fn arena_bytes(&self) -> usize {
        self.arena.bytes()
    }

    fn resident(&mut self, key: usize) -> Result<&mut Resident, DeviceError> {
        self.residents
            .iter_mut()
            .find(|r| r.key == key)
            .ok_or_else(|| DeviceError::Batch(format!("no program of key {key}")))
    }

    pub(crate) fn run(
        &mut self,
        key: usize,
        (batch, per_image): (usize, usize),
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        if input.len() != batch * per_image {
            return Err(PrecisionError::Batch(format!(
                "{} input bytes for {batch} images of {per_image} bytes",
                input.len()
            ))
            .into());
        }
        Ok(self
            .resident(key)?
            .sessions
            .run_at(Precision::Fp16, batch, input)?)
    }

    pub(crate) fn run_from_device(
        &mut self,
        key: usize,
        (batch, _per_image): (usize, usize),
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        Ok(self
            .resident(key)?
            .sessions
            .run_from_device_at(Precision::Fp16, batch, parts)?)
    }
}
