//! [`DeviceSession`]: a network on a card, one program per input shape, run by `gpu_nn`'s device
//! runner.
//!
//! The weights are the verified checkpoint's tensors re-laid for the programs ([`crate::weights::build`])
//! and uploaded through the card's [`WeightStore`], which keys a tensor by the digest and shape of
//! the bytes it holds: a weight two shapes' programs share (every block's, the same bytes at every
//! size) is resident once. The activations of every (shape, batch) pair share one arena allocation
//! made when the session loads, sized for the largest shape the network takes (a detector input of
//! 1920 x 1920, a recogniser line 2048 wide), and each pair has its own launches ([`Bound`]). The runner needs the `conv`, `yolo`, `clip`, `gelu`, `norm` and `attn` kernel areas
//! and cuBLASLt; a binary without them refuses before anything is read or allocated, and there is
//! no fallback to the host path. The registry's shape list ([`crate::buckets`]) is what the
//! session lowers when it loads; a call at another shape of the network lowers that shape on
//! its first use ([`ShapeSlots`]) and is never run at a near one.
//!
//! The governor's lease for the arena is taken by the engine's builder before the session opens
//! (`frame_engine::models::wired`); the session allocates the arena itself.

mod from_device;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{Bound, CudaRunError, DeviceArena, DeviceInput, Runner};
use gpu_runtime::{CudaDevice, ModelId, ResidentTensor, WeightError, WeightStore};

use crate::SpecError;
use crate::buckets::{Shape, ShapeSlots};
use crate::graph::{Lowered, MAX_SIDE, MAX_WIDTH, lower_det, lower_rec};
use crate::plan;
use crate::spec::{DetSpec, RecSpec};
use crate::weights::{self, Checkpoint, LoadError, Recipe, WeightPlan};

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

/// Which network a session runs, and the specification any shape of it is lowered from.
#[derive(Debug, Clone)]
pub enum Network {
    /// The text detector.
    Det(DetSpec),
    /// The text recogniser.
    Rec(RecSpec),
}

impl Network {
    /// The largest shape the network takes.
    fn ceiling(&self) -> Result<Shape, SpecError> {
        match self {
            Self::Det(_) => Shape::det(MAX_SIDE, MAX_SIDE),
            Self::Rec(_) => Shape::rec(MAX_WIDTH),
        }
    }

    fn lower(&self, shape: Shape) -> Result<Lowered, SpecError> {
        match (self, shape) {
            (Self::Det(spec), Shape::Det { h, w }) => lower_det(spec, (h, w)),
            (Self::Rec(spec), Shape::Rec { w }) => lower_rec(spec, w),
            _ => Err(SpecError::Shape(format!(
                "{shape:?} is a shape of the other network"
            ))),
        }
    }
}

/// One program on the card: its launches, one bound launch list per batch size.
struct Resident {
    program: Program,
    // One per batch size, `bound[b - 1]`; they alias the session's arena, which they keep alive.
    bound: Vec<Bound>,
}

/// The weights every shape's program reads: the same bytes at every size, resident once.
struct Weights {
    plan: Vec<WeightPlan>,
    tensors: Vec<Arc<ResidentTensor<CudaDevice>>>,
}

/// A network on a card.
pub struct DeviceSession {
    runner: Runner,
    network: Network,
    weights: Weights,
    residents: ShapeSlots<Resident>,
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

impl Resident {
    fn new(
        runner: &Runner,
        arena: &DeviceArena,
        program: Program,
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        let bound = (1..=max_batch)
            .map(|b| {
                let plan = plan::arena(&program, b)?;
                if plan.total_bytes > arena.bytes() as u64 {
                    return Err(DeviceError::Batch(format!(
                        "a batch of {b} needs {} bytes, the session's arena holds {}",
                        plan.total_bytes,
                        arena.bytes()
                    )));
                }
                Ok(Bound::new(runner, &program, &plan, b, arena)?)
            })
            .collect::<Result<Vec<_>, DeviceError>>()?;
        Ok(Self { program, bound })
    }
}

impl DeviceSession {
    /// Loads `network` for batches of up to `max_batch`, with the programs of `shapes` ready and
    /// weights made from `ckpt` on `runtime`'s card; any other shape is lowered when first asked.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Cuda`] naming an area that is not built, or when cuBLASLt cannot be prepared,
    /// before anything is read or allocated; [`DeviceError::Load`] and [`DeviceError::Store`] for
    /// weights that are refused; [`DeviceError::Batch`] for `max_batch == 0`;
    /// [`DeviceError::Spec`] for a shape that is not one of the network's or whose weights differ
    /// from the others'.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        (network, ckpt, shapes): (Network, &Checkpoint, &[Shape]),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let runner = Runner::load(runtime)?.with_transformer()?.with_clip()?;
        let ceiling = network.ceiling()?;
        let largest = network.lower(ceiling)?;
        let mut arena_bytes = 0;
        for b in 1..=max_batch {
            arena_bytes = arena_bytes.max(plan::arena(&largest.program, b)?.total_bytes);
        }
        let host = weights::build(&largest.weights, ckpt)?;
        let mut tensors = Vec::with_capacity(host.len());
        for (plan, values) in largest.weights.iter().zip(&host) {
            tensors.push(store.load_f32(owner, &weight_name(&plan.source), values)?);
        }
        let weights = Weights {
            plan: largest.weights,
            tensors,
        };
        let arena = runner.alloc_arena(arena_bytes)?;
        let input = runner.alloc_input(max_batch * ceiling.input_bytes())?;
        let warm = shapes
            .iter()
            .map(|&shape| {
                let one = make_resident(&runner, &arena, (&network, &weights), shape, max_batch)?;
                Ok((shape, one))
            })
            .collect::<Result<Vec<_>, DeviceError>>()?;
        Ok(Self {
            runner,
            network,
            weights,
            residents: ShapeSlots::new(warm),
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
        let shapes = shapes
            .iter()
            .map(|&(h, w)| Shape::det(h, w))
            .collect::<Result<Vec<_>, SpecError>>()?;
        Self::new(
            runtime,
            owner,
            (Network::Det(spec.clone()), ckpt, &shapes),
            max_batch,
        )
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
        let shapes = widths
            .iter()
            .map(|&w| Shape::rec(w))
            .collect::<Result<Vec<_>, SpecError>>()?;
        Self::new(
            runtime,
            owner,
            (Network::Rec(spec.clone()), ckpt, &shapes),
            max_batch,
        )
    }

    /// The shapes this session holds: the ones it was loaded with, then those lowered since.
    #[must_use]
    pub fn shapes(&self) -> Vec<Shape> {
        self.residents.shapes()
    }

    /// The program of `shape`, if the session holds it.
    #[must_use]
    pub fn program(&self, shape: Shape) -> Option<&Program> {
        self.residents.get(shape).map(|r| &r.program)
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
    /// [`DeviceError::Spec`] for a shape the network does not take; [`DeviceError::Batch`] for an
    /// empty or too large batch or an input of the wrong size; [`DeviceError::Cuda`] when a
    /// launch or the copy fails.
    pub fn run(
        &mut self,
        shape: Shape,
        batch: usize,
        input: &[u8],
    ) -> Result<Vec<f32>, DeviceError> {
        let want = batch * shape.input_bytes();
        if input.len() != want {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of {} bytes",
                input.len(),
                shape.input_bytes()
            )));
        }
        self.run_with(
            shape,
            batch,
            |runner, staged| Ok(runner.upload_input(input, staged)?),
            Bound::read_output,
        )
    }

    /// Runs the program of `shape`, lowered and bound on its first call, on the input `stage`
    /// writes, and returns what `read` copies back.
    fn run_with<T>(
        &mut self,
        shape: Shape,
        batch: usize,
        stage: impl FnOnce(&Runner, &mut DeviceInput) -> Result<(), DeviceError>,
        read: impl FnOnce(&Bound, &Runner) -> Result<T, CudaRunError>,
    ) -> Result<T, DeviceError> {
        if !(1..=self.max_batch).contains(&batch) {
            return Err(DeviceError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.max_batch
            )));
        }
        let Self {
            runner,
            network,
            weights,
            residents,
            input,
            arena,
            max_batch,
        } = self;
        let resident = residents.get_or_make(shape, || {
            make_resident(runner, arena, (network, weights), shape, *max_batch)
        })?;
        stage(runner, input)?;
        let tensors: Vec<_> = weights.tensors.iter().map(|t| t.buffer()).collect();
        let bound = &mut resident.bound[batch - 1];
        bound.run(runner, input, &tensors)?;
        Ok(read(bound, runner)?)
    }

    /// The width of the recogniser's output rows: its classes padded to a multiple of four.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Spec`] for a detector session, whose output is a map, not rows of classes.
    fn class_columns(&self) -> Result<usize, DeviceError> {
        match &self.network {
            Network::Rec(spec) => Ok(spec.padded_classes()),
            Network::Det(_) => Err(SpecError::Shape(
                "the best class of a row is a recogniser's read".to_owned(),
            )
            .into()),
        }
    }
}

/// The program of `shape` lowered and bound in `arena`; it must read the weights the session holds.
fn make_resident(
    runner: &Runner,
    arena: &DeviceArena,
    (network, weights): (&Network, &Weights),
    shape: Shape,
    max_batch: usize,
) -> Result<Resident, DeviceError> {
    let lowered = network.lower(shape)?;
    if lowered.weights != weights.plan {
        return Err(SpecError::Shape(format!(
            "{shape:?} reads other weights than the session holds"
        ))
        .into());
    }
    Resident::new(runner, arena, lowered.program, max_batch)
}
