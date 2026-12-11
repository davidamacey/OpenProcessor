//! [`DeviceSession`]: a network on a card, one program per input shape, run by `gpu_nn` at FP32
//! (the reference) or FP16 (the tensor-core form with a per-image FP32 rerun).
//!
//! The FP32 path ([`fp32`]) runs the programs on `gpu_nn`'s device runner on one arena. The FP16
//! path ([`fp16`], chosen by the `precision` of [`DeviceSession::with_precision`], as `yolors` and
//! `faces_rs` do) lowers each shape to its FP16 form, captures one CUDA graph per batch size in
//! that precision only, and reruns in FP32 the images whose casts flagged a value FP16 cannot hold
//! ([`gpu_nn::net::cuda::PrecisionSessions`]). Both take the registry's shape list when they load,
//! and a call at another shape of the network lowers that shape on its first use
//! ([`crate::buckets::ShapeSlots`]); a call is never run at a near shape. A binary without the
//! kernel areas the path needs refuses before anything is read or allocated; there is no fallback
//! to the host path or to the other precision.
//!
//! The governor's lease for the arena is taken by the engine's builder before the session opens
//! (`frame_engine::models::wired`); the session allocates the arena itself.

mod fp16;
mod fp32;
mod from_device;

pub use from_device::BestOutcome;

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{CudaRunError, Outcome, PrecisionError};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{CudaDevice, ModelId, WeightError, WeightStore};

use crate::SpecError;
use crate::buckets::Shape;
use crate::graph::{Lowered, MAX_SIDE, MAX_WIDTH, lower_det_at, lower_rec_at};
use crate::spec::{DetSpec, RecSpec};
use crate::weights::{Checkpoint, LoadError};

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
    /// The FP16 session refused or failed: a refused tensor, a plan that overflows, a program with
    /// no FP16 form, a weight FP16 cannot hold, a kernel area that is not built, a batch or an input
    /// of the wrong size.
    #[error(transparent)]
    Session(#[from] PrecisionError),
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

    /// The program of `shape` for `precision`.
    fn lower(&self, shape: Shape, precision: Precision) -> Result<Lowered, SpecError> {
        match (self, shape) {
            (Self::Det(spec), Shape::Det { h, w }) => lower_det_at(spec, (h, w), precision),
            (Self::Rec(spec), Shape::Rec { w }) => lower_rec_at(spec, w, precision),
            _ => Err(SpecError::Shape(format!(
                "{shape:?} is a shape of the other network"
            ))),
        }
    }
}

enum Path {
    Fp32(Box<fp32::Fp32Session>),
    Fp16(Box<fp16::Fp16Session>),
}

/// A network on a card.
pub struct DeviceSession {
    path: Path,
}

impl std::fmt::Debug for DeviceSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.path {
            Path::Fp32(s) => s.fmt(f),
            Path::Fp16(s) => s.fmt(f),
        }
    }
}

impl DeviceSession {
    /// Loads `network` for batches of up to `max_batch`, with the programs of `shapes` ready and
    /// weights made from `ckpt` on `runtime`'s card, in FP32; any other shape is lowered when first
    /// asked.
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
        owner: (&WeightStore<CudaDevice>, &ModelId),
        model: (Network, &Checkpoint, &[Shape]),
        max_batch: usize,
    ) -> Result<Self, DeviceError> {
        Ok(Self {
            path: Path::Fp32(Box::new(fp32::Fp32Session::new(
                runtime, owner, model, max_batch,
            )?)),
        })
    }

    /// [`Self::new`] at `precision`. FP16 lowers every shape to its FP16 form (the normalised input
    /// is padded to eight channels so the first convolution can run on the tensor cores), uploads
    /// the dense weights as FP16 and captures the FP16 graphs only; an image that overflows is rerun
    /// in FP32 eagerly ([`Self::run_at`]). `tiles` holds the measured tensor-core tiles (the
    /// heuristic where it has none). The session keeps the store, because a shape lowered after the
    /// load takes its weights through it.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also [`DeviceError::Session`] for a program with no FP16 form, naming a
    /// weight FP16 cannot hold, and when the `convmma` or `ocr16` area is not built or the card is
    /// below compute capability 8.0 (there is no fallback to another path).
    pub fn with_precision(
        runtime: &Arc<NnRuntime>,
        owner: (&Arc<WeightStore<CudaDevice>>, &ModelId),
        model: (Network, &Checkpoint, &[Shape]),
        max_batch: usize,
        (precision, tiles): (Precision, &TuneTable),
    ) -> Result<Self, DeviceError> {
        let path = match precision {
            Precision::Fp32 => Path::Fp32(Box::new(fp32::Fp32Session::new(
                runtime,
                (&**owner.0, owner.1),
                model,
                max_batch,
            )?)),
            Precision::Fp16 => Path::Fp16(Box::new(fp16::Fp16Session::new(
                runtime,
                owner,
                model,
                max_batch,
                tiles.clone(),
            )?)),
        };
        Ok(Self { path })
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
        let shapes = det_shapes(shapes)?;
        Self::new(
            runtime,
            owner,
            (Network::Det(spec.clone()), ckpt, &shapes),
            max_batch,
        )
    }

    /// [`Self::det`] at `precision` ([`Self::with_precision`]).
    ///
    /// # Errors
    ///
    /// As [`Self::with_precision`]; also [`DeviceError::Spec`] for a size that is not a bucket.
    pub fn det_with_precision(
        runtime: &Arc<NnRuntime>,
        owner: (&Arc<WeightStore<CudaDevice>>, &ModelId),
        (spec, ckpt, shapes): (&DetSpec, &Checkpoint, &[(usize, usize)]),
        max_batch: usize,
        precision: (Precision, &TuneTable),
    ) -> Result<Self, DeviceError> {
        let shapes = det_shapes(shapes)?;
        Self::with_precision(
            runtime,
            owner,
            (Network::Det(spec.clone()), ckpt, &shapes),
            max_batch,
            precision,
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
        let shapes = rec_shapes(widths)?;
        Self::new(
            runtime,
            owner,
            (Network::Rec(spec.clone()), ckpt, &shapes),
            max_batch,
        )
    }

    /// [`Self::rec`] at `precision` ([`Self::with_precision`]).
    ///
    /// # Errors
    ///
    /// As [`Self::with_precision`]; also [`DeviceError::Spec`] for a width that is not a bucket.
    pub fn rec_with_precision(
        runtime: &Arc<NnRuntime>,
        owner: (&Arc<WeightStore<CudaDevice>>, &ModelId),
        (spec, ckpt, widths): (&RecSpec, &Checkpoint, &[usize]),
        max_batch: usize,
        precision: (Precision, &TuneTable),
    ) -> Result<Self, DeviceError> {
        let shapes = rec_shapes(widths)?;
        Self::with_precision(
            runtime,
            owner,
            (Network::Rec(spec.clone()), ckpt, &shapes),
            max_batch,
            precision,
        )
    }

    /// The precision [`Self::run`] serves.
    #[must_use]
    pub fn precision(&self) -> Precision {
        match &self.path {
            Path::Fp32(_) => Precision::Fp32,
            Path::Fp16(_) => Precision::Fp16,
        }
    }

    /// The shapes this session holds: the ones it was loaded with, then those lowered since.
    #[must_use]
    pub fn shapes(&self) -> Vec<Shape> {
        match &self.path {
            Path::Fp32(s) => s.shapes(),
            Path::Fp16(s) => s.shapes(),
        }
    }

    /// The program of `shape`, if the session holds it (at FP16 the program with the padded input
    /// map).
    #[must_use]
    pub fn program(&self, shape: Shape) -> Option<&Program> {
        match &self.path {
            Path::Fp32(s) => s.program(shape),
            Path::Fp16(s) => s.program(shape),
        }
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        match &self.path {
            Path::Fp32(s) => s.arena_bytes(),
            Path::Fp16(s) => s.arena_bytes(),
        }
    }

    /// Runs `batch` images of planar `uint8` input (`[batch][3][h][w]`) at `shape` and returns the
    /// output buffer, `[batch][rows][c]`, in the session's precision.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Spec`] for a shape the network does not take; [`DeviceError::Batch`] for an
    /// empty or too large batch or an input of the wrong size; [`DeviceError::Cuda`] and
    /// [`DeviceError::Session`] when a launch or the copy fails.
    pub fn run(
        &mut self,
        shape: Shape,
        batch: usize,
        input: &[u8],
    ) -> Result<Vec<f32>, DeviceError> {
        match &mut self.path {
            Path::Fp32(s) => s.run(shape, batch, input),
            Path::Fp16(s) => Ok(s.run_at(shape, Precision::Fp16, batch, input)?.rows),
        }
    }

    /// [`Self::run`] with what the pass came to: the precision the rows were computed in, whether an
    /// FP16 pass overflowed and how many images were rerun in FP32, as a typed result and never an
    /// FP16 answer computed from infinities. An FP32 request on an FP16 session runs every image in
    /// FP32; FP16 asked of an FP32 session is refused.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; also [`DeviceError::Batch`] for FP16 asked of an FP32 session.
    pub fn run_at(
        &mut self,
        shape: Shape,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        match &mut self.path {
            Path::Fp32(s) => {
                if precision == Precision::Fp16 {
                    return Err(DeviceError::Batch(
                        "the session was not built for FP16".into(),
                    ));
                }
                Ok(Outcome {
                    rows: s.run(shape, batch, input)?,
                    precision: Precision::Fp32,
                    fell_back: false,
                    reran: 0,
                })
            }
            Path::Fp16(s) => s.run_at(shape, precision, batch, input),
        }
    }
}

fn det_shapes(shapes: &[(usize, usize)]) -> Result<Vec<Shape>, SpecError> {
    shapes.iter().map(|&(h, w)| Shape::det(h, w)).collect()
}

fn rec_shapes(widths: &[usize]) -> Result<Vec<Shape>, SpecError> {
    widths.iter().map(|&w| Shape::rec(w)).collect()
}
