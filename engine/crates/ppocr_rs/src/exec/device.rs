//! [`DeviceSession`]: a network on a card, one program per input shape, run by `gpu_nn`'s device
//! runner.
//!
//! The weights are the verified checkpoint's tensors re-laid for the programs ([`crate::weights::build`])
//! and uploaded through the card's [`WeightStore`], which keys a tensor by the digest and shape of
//! the bytes it holds: a weight two shapes' programs share (every block's, the same bytes at every
//! size) is resident once. The activations of every (shape, batch) pair share one arena allocation
//! made when the session loads, sized for the largest plan, and each pair has its own launches
//! ([`Bound`]). The runner needs the `conv`, `yolo`, `clip`, `gelu`, `norm` and `attn` kernel areas
//! and cuBLASLt; a binary without them refuses before anything is read or allocated, and there is
//! no fallback to the host path. The shapes are chosen when the session loads (the registry's
//! shape list, `crate::buckets`); a call at another shape is refused, never run at a near one.
//!
//! The model registry's scratch slot and the governor lease for the arena come with the engine
//! wiring (card P2.4); until then the arena is allocated here and not counted by the governor.

mod from_device;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{Bound, CudaRunError, DeviceArena, DeviceInput, Runner};
use gpu_nn::net::host::Arena;
use gpu_runtime::{CudaDevice, ModelId, ResidentTensor, WeightError, WeightStore};

use crate::SpecError;
use crate::buckets::Shape;
use crate::graph::{Lowered, lower_det, lower_rec};
use crate::plan;
use crate::spec::{DetSpec, RecSpec};
use crate::weights::{self, Checkpoint, LoadError, Recipe};

/// Why a device session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// The batch is empty or larger than the session was built for, or the input is the wrong size.
    #[error("{0}")]
    Batch(String),
    /// The device runner refused (an area or cuBLASLt is missing) or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The weight store refused a tensor (budget, hash, card).
    #[error(transparent)]
    Store(#[from] WeightError),
    /// The memory plan of a shape overflowed.
    #[error(transparent)]
    Plan(#[from] gpu_runtime::PlanError),
    /// The weights were refused (missing, wrong shape or digest).
    #[error(transparent)]
    Load(#[from] LoadError),
    /// A shape that is not a bucket of the model, or one the session was not built for.
    #[error(transparent)]
    Spec(#[from] SpecError),
}

/// One program on the card: its weights resident and one bound launch list per batch size.
struct Resident {
    shape: Shape,
    program: Program,
    weights: Vec<Arc<ResidentTensor<CudaDevice>>>,
    // One per batch size, `bound[b - 1]`; they alias the session's arena, which they keep alive.
    bound: Vec<Bound>,
}

/// A network on a card.
pub struct DeviceSession {
    runner: Runner,
    residents: Vec<Resident>,
    input: DeviceInput,
    arena: DeviceArena,
    max_batch: usize,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("shapes", &self.shapes())
            .field("max_batch", &self.max_batch)
            .field("arena_bytes", &self.arena.bytes())
            .finish_non_exhaustive()
    }
}

/// A label for a program weight in errors and metrics.
fn weight_name(source: &Recipe) -> String {
    match source {
        Recipe::Plain(name) => name.clone(),
        other => format!("{other:?}"),
    }
}

impl DeviceSession {
    /// Loads `lowered` (one program per shape) with weights made from `ckpt` on `runtime`'s card
    /// for batches of up to `max_batch`.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, or when cuBLASLt cannot be prepared,
    /// before anything is read or allocated; [`DeviceError::Load`] and [`DeviceError::Store`] for
    /// weights that are refused; [`DeviceError::Batch`] for `max_batch == 0` or no shape.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        (lowered, ckpt): (Vec<(Shape, Lowered)>, &Checkpoint),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 || lowered.is_empty() {
            return Err(DeviceError::Batch(
                "a session serves at least one image at one shape".into(),
            ));
        }
        let runner = Runner::load(runtime)?.with_transformer()?.with_clip()?;
        let mut loaded = Vec::with_capacity(lowered.len());
        for (shape, one) in lowered {
            let host = weights::build(&one.weights, ckpt)?;
            let mut resident = Vec::with_capacity(host.len());
            for (plan, values) in one.weights.iter().zip(&host) {
                resident.push(store.load_f32(owner, &weight_name(&plan.source), values)?);
            }
            loaded.push((shape, one.program, resident));
        }
        let mut plans: Vec<Vec<Arena>> = Vec::with_capacity(loaded.len());
        for (_, program, _) in &loaded {
            plans.push(
                (1..=max_batch)
                    .map(|b| plan::arena(program, b))
                    .collect::<Result<_, _>>()?,
            );
        }
        let arena_bytes = plans
            .iter()
            .flatten()
            .map(|p| p.total_bytes)
            .max()
            .unwrap_or(0);
        let arena = runner.alloc_arena(arena_bytes)?;
        let widest = loaded
            .iter()
            .map(|(s, ..)| s.input_bytes())
            .max()
            .unwrap_or(0);
        let input = runner.alloc_input(max_batch * widest)?;
        let mut residents = Vec::with_capacity(loaded.len());
        for ((shape, program, weights), plans) in loaded.into_iter().zip(&plans) {
            let bound = plans
                .iter()
                .enumerate()
                .map(|(i, p)| Bound::new(&runner, &program, p, i + 1, &arena))
                .collect::<Result<Vec<_>, _>>()?;
            residents.push(Resident {
                shape,
                program,
                weights,
                bound,
            });
        }
        Ok(Self {
            runner,
            residents,
            input,
            arena,
            max_batch,
        })
    }

    /// The detector at each of `shapes` (`(height, width)`), from the verified `ckpt`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also [`DeviceError::Spec`] for a size that is not a bucket.
    pub fn det(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        (spec, ckpt, shapes): (&DetSpec, &Checkpoint, &[(usize, usize)]),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        let lowered = shapes
            .iter()
            .map(|&(h, w)| Ok((Shape::det(h, w)?, lower_det(spec, (h, w))?)))
            .collect::<Result<Vec<_>, SpecError>>()?;
        Self::new(runtime, owner, (lowered, ckpt), max_batch)
    }

    /// The recogniser at each of `widths`, from the verified `ckpt`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also [`DeviceError::Spec`] for a width that is not a bucket.
    pub fn rec(
        runtime: &Arc<NnRuntime>,
        owner: (&WeightStore<CudaDevice>, &ModelId),
        (spec, ckpt, widths): (&RecSpec, &Checkpoint, &[usize]),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        let lowered = widths
            .iter()
            .map(|&w| Ok((Shape::rec(w)?, lower_rec(spec, w)?)))
            .collect::<Result<Vec<_>, SpecError>>()?;
        Self::new(runtime, owner, (lowered, ckpt), max_batch)
    }

    /// The shapes this session serves.
    #[must_use]
    pub fn shapes(&self) -> Vec<Shape> {
        self.residents.iter().map(|r| r.shape).collect()
    }

    /// The program of `shape`.
    #[must_use]
    pub fn program(&self, shape: Shape) -> Option<&Program> {
        self.residents
            .iter()
            .find(|r| r.shape == shape)
            .map(|r| &r.program)
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena.bytes()
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][h][w]`) at `shape` and returns the
    /// output buffer, `[batch][rows][c]`.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Spec`] for a shape the session was not built for; [`DeviceError::Batch`] for
    /// an empty or too large batch or an input of the wrong size; [`DeviceError::Cuda`] when a
    /// launch or the copy fails.
    pub fn run(
        &mut self,
        shape: Shape,
        batch: usize,
        input: &[u8],
    ) -> Result<Vec<f32>, DeviceError> {
        let Self {
            runner,
            residents,
            input: staged,
            max_batch,
            ..
        } = self;
        if batch == 0 || batch > *max_batch {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {max_batch}"
            )));
        }
        let shapes: Vec<Shape> = residents.iter().map(|r| r.shape).collect();
        let resident = residents
            .iter_mut()
            .find(|r| r.shape == shape)
            .ok_or_else(|| SpecError::Shape(format!("{shape:?} is not one of {shapes:?}")))?;
        let want = batch * shape.input_bytes();
        if input.len() != want {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of {} bytes",
                input.len(),
                shape.input_bytes()
            )));
        }
        runner.upload_input(input, staged)?;
        let weights: Vec<_> = resident.weights.iter().map(|t| t.buffer()).collect();
        let bound = &mut resident.bound[batch - 1];
        bound.run(runner, staged, &weights)?;
        Ok(bound.read_output(runner)?)
    }
}
