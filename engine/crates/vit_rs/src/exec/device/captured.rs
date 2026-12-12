//! [`CapturedSet`]: the programs of a model on a card at FP16 or FP32, one `PrecisionSessions` per
//! program in one shared arena, every batch size a captured CUDA graph.
//!
//! The sessions share the runtime's stream and the arena of the largest plan of the set
//! ([`PrecisionSessions::shared_arena`], [`PrecisionSessions::load_in_with`]); they run one at a
//! time. The weights are uploaded once through the store (a tensor two programs share is resident
//! once). At FP16 an image whose casts flagged a value FP16 cannot hold is rerun alone in FP32,
//! eagerly, by the session; the set reports it in the [`Outcome`] and counts nothing itself: the
//! counters (`op_frame_engine_model_fp16_fallbacks`, `_reruns`) are the engine's, read from the
//! outcome. At FP32 the graphs hold the forward of the eager runner step for step (the same plans,
//! launches and products, TF32 where [`Math::Tf32`] names it), so a replay answers the bytes an
//! eager run did.

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::linear::Math;
use gpu_nn::net::Program;
use gpu_nn::net::ProgramInput;
use gpu_nn::net::cuda::{
    DeviceArena, DeviceSource, LoadCounts, Model, Outcome, PrecisionError, PrecisionSessions,
    SessionOptions,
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

/// Captured sessions of the programs of one model at one precision.
pub(crate) struct CapturedSet {
    residents: Vec<Resident>,
    arena: DeviceArena,
    precision: Precision,
}

/// Refuses what a captured set cannot take, before a card is touched: no images, or a program fed
/// token ids (a text tower, whose input is not planes and is read by the eager runner).
///
/// # Errors
///
/// [`DeviceError::Batch`] for `max_batch == 0` or a program fed token ids.
fn check_items(max_batch: usize, items: &[Item]) -> Result<(), DeviceError> {
    super::check_batch(max_batch)?;
    if items
        .iter()
        .any(|i| !matches!(i.program.input, ProgramInput::Planes { .. }))
    {
        return Err(DeviceError::Batch(
            "only a program fed pixels has a captured session".into(),
        ));
    }
    Ok(())
}

impl CapturedSet {
    /// Loads every item as a captured session at `precision` for batches of up to `max_batch`
    /// images, all in one arena. At FP32 the linear layers multiply at `math`; at FP16 `math` names
    /// nothing (the rerun is the exact FP32 forward) and must be [`Math::Fp32`]. The convolution
    /// tiles are the heuristic's: the products of a transformer are cuBLASLt's, and the few
    /// convolutions left (squeeze-excite, the plate reader's stem) are small.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Batch`] for `max_batch == 0` or a program fed token ids;
    /// [`DeviceError::Session`] for a program with no FP16 form, a weight FP16 cannot hold, a
    /// kernel area that is not built, a refused tensor or TF32 asked of an FP16 set.
    pub(crate) fn load(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        items: Vec<Item>,
        max_batch: usize,
        products: (Precision, Math),
    ) -> Result<Self, DeviceError> {
        Self::load_with(runtime, owner, items, max_batch, (products, false))
    }

    /// [`Self::load`] with `gelu_epilogue`: at FP16 each product followed by a GELU runs as one
    /// cuBLASLt product with the GELU in its epilogue ([`SessionOptions::gelu_epilogue`]).
    ///
    /// # Errors
    ///
    /// As [`Self::load`]; [`DeviceError::Session`] for `gelu_epilogue` at FP32.
    pub(crate) fn load_with(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        items: Vec<Item>,
        max_batch: usize,
        ((precision, math), gelu_epilogue): ((Precision, Math), bool),
    ) -> Result<Self, DeviceError> {
        check_items(max_batch, &items)?;
        let fp16 = precision == Precision::Fp16;
        let options = SessionOptions {
            math,
            gelu_epilogue,
            ..SessionOptions::default()
        };
        options.check(fp16)?;
        let programs: Vec<&Program> = items.iter().map(|i| &i.program).collect();
        let arena = PrecisionSessions::shared_arena(runtime, &programs, (max_batch, fp16))?;
        let tiles = TuneTable::new();
        let mut residents = Vec::with_capacity(items.len());
        for item in items {
            let Item {
                key,
                program,
                weights,
            } = item;
            let (labels, values): (Vec<String>, Vec<Vec<f32>>) = weights.into_iter().unzip();
            let sessions = PrecisionSessions::load_in_with(
                runtime,
                owner,
                Model {
                    program: &program,
                    labels: labels.iter().map(String::as_str).collect(),
                    weights: values,
                },
                (max_batch, fp16, &Tiles(&tiles)),
                Some(&arena),
                options,
            )?;
            residents.push(Resident {
                key,
                program,
                sessions,
            });
        }
        Ok(Self {
            residents,
            arena,
            precision,
        })
    }

    pub(crate) fn precision(&self) -> Precision {
        self.precision
    }

    /// What loading did, summed over the programs: every (program, batch size) pair is one eager
    /// pass and one captured graph.
    pub(crate) fn load_counts(&self) -> LoadCounts {
        self.residents
            .iter()
            .map(|r| r.sessions.load_report().counts)
            .fold(
                LoadCounts {
                    eager_passes: 0,
                    graphs: 0,
                },
                |sum, one| LoadCounts {
                    eager_passes: sum.eager_passes + one.eager_passes,
                    graphs: sum.graphs + one.graphs,
                },
            )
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
        let precision = self.precision;
        Ok(self
            .resident(key)?
            .sessions
            .run_at(precision, batch, input)?)
    }

    pub(crate) fn run_from_device(
        &mut self,
        key: usize,
        (batch, _per_image): (usize, usize),
        parts: &[DeviceSource],
    ) -> Result<Outcome, DeviceError> {
        let precision = self.precision;
        Ok(self
            .resident(key)?
            .sessions
            .run_from_device_at(precision, batch, parts)?)
    }
}
