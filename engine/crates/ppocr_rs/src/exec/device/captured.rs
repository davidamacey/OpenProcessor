//! The sessions of [`super::DeviceSession`]: one [`PrecisionSessions`] per input shape, in one arena,
//! at FP32 or at FP16, every batch size a captured CUDA graph (card F3 of plan 12).
//!
//! Each shape is lowered at the session's precision ([`Network::lower`]) and loaded as the faces and
//! detection families load theirs. At FP16 the dense weights are uploaded as FP16 beside the FP32
//! tensors the rerun reads, the graphs are FP16 only, and an image whose casts flagged a value FP16
//! cannot hold is rerun in FP32 eagerly. At FP32 the graphs hold the forward the eager runner
//! launched, step for step (the reference precision of the OCR networks, no TF32), so a replay
//! answers the bytes an eager run did. Every shape's session runs on the one arena of the session,
//! sized for the largest shape the network takes, so they run one at a time. The weights are the
//! same bytes at every shape (a program that reads others is refused), made from the checkpoint
//! once and uploaded through the store, which keeps one resident copy; the host copy stays for a
//! shape lowered after the load, and that shape's graphs are captured on its first call.
//!
//! The recogniser's class head and softmax are the FP32 island of the program (a pad logit of
//! minus `1e30` is no FP16 value), so its output rows are FP32 probabilities at either precision.
//! An FP32 recogniser reads its answer by a pageable copy ([`ReadMode::Pageable`]) and, when the
//! host wants each step's best class only, on the card ([`ShapeSessions::best_classes_from_device`]):
//! a pinned block for the probabilities of every shape (18,712 classes per step) would be held for
//! nothing.

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{
    DeviceArena, LoadCounts, Model, Outcome, PrecisionSessions, ReadMode, SessionOptions,
};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_runtime::{CudaDevice, ModelId, WeightStore};

use super::{DeviceError, Network};
use crate::SpecError;
use crate::buckets::{Shape, ShapeSlots};
use crate::spec::RecSpec;
use crate::weights::{self, Checkpoint, Recipe, WeightPlan};

/// One shape on the card.
struct Resident {
    program: Program,
    sessions: PrecisionSessions,
}

/// What loading a shape needs, besides the shapes already loaded.
struct Loading {
    runtime: Arc<NnRuntime>,
    store: Arc<WeightStore<CudaDevice>>,
    owner: ModelId,
    network: Network,
    plan: Vec<WeightPlan>,
    labels: Vec<String>,
    host: Vec<Vec<f32>>,
    tiles: TuneTable,
    arena: DeviceArena,
    max_batch: usize,
    precision: Precision,
}

/// A session of a network at one precision.
pub(super) struct ShapeSessions {
    loading: Loading,
    residents: ShapeSlots<Resident>,
}

impl std::fmt::Debug for ShapeSessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("precision", &self.loading.precision)
            .field("shapes", &self.shapes())
            .field("max_batch", &self.loading.max_batch)
            .field("arena_bytes", &self.loading.arena.bytes())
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

impl ShapeSessions {
    pub(super) fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&Arc<WeightStore<CudaDevice>>, &ModelId),
        (network, ckpt, shapes): (Network, &Checkpoint, &[Shape]),
        max_batch: usize,
        (precision, tiles): (Precision, TuneTable),
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let fp16 = precision == Precision::Fp16;
        let largest = network.lower(network.ceiling()?, precision)?;
        let arena =
            PrecisionSessions::shared_arena(runtime, &[&largest.program], (max_batch, fp16))?;
        let loading = Loading {
            runtime: Arc::clone(runtime),
            store: Arc::clone(store),
            owner: owner.clone(),
            host: weights::build(&largest.weights, ckpt)?,
            labels: largest
                .weights
                .iter()
                .map(|w| weight_name(&w.source))
                .collect(),
            plan: largest.weights,
            network,
            tiles,
            arena,
            max_batch,
            precision,
        };
        let warm = shapes
            .iter()
            .map(|&shape| Ok((shape, loading.make(shape)?)))
            .collect::<Result<Vec<_>, DeviceError>>()?;
        Ok(Self {
            loading,
            residents: ShapeSlots::new(warm),
        })
    }

    pub(super) fn shapes(&self) -> Vec<Shape> {
        self.residents.shapes()
    }

    pub(super) fn program(&self, shape: Shape) -> Option<&Program> {
        self.residents.get(shape).map(|r| &r.program)
    }

    pub(super) fn arena_bytes(&self) -> usize {
        self.loading.arena.bytes()
    }

    pub(super) fn precision(&self) -> Precision {
        self.loading.precision
    }

    /// What loading did, summed over the shapes held: every (shape, batch size) pair is one eager
    /// pass and one captured graph, and a shape lowered since the load adds its own.
    pub(super) fn load_counts(&self) -> LoadCounts {
        self.residents
            .shapes()
            .into_iter()
            .filter_map(|shape| self.residents.get(shape))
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

    /// The recogniser's spec: the best class of a row is its read.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Spec`] for a detector session, whose output is a map, not rows of classes.
    pub(super) fn recogniser(&self) -> Result<&RecSpec, DeviceError> {
        match &self.loading.network {
            Network::Rec(spec) => Ok(spec),
            Network::Det(_) => Err(SpecError::Shape(
                "the best class of a row is a recogniser's read".to_owned(),
            )
            .into()),
        }
    }

    /// The session of `shape`, lowered and loaded on its first call.
    pub(super) fn sessions(&mut self, shape: Shape) -> Result<&mut PrecisionSessions, DeviceError> {
        let Self {
            loading, residents, ..
        } = self;
        Ok(&mut residents
            .get_or_make(shape, || loading.make(shape))?
            .sessions)
    }

    pub(super) fn run_at(
        &mut self,
        shape: Shape,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, DeviceError> {
        let want = batch * shape.input_bytes();
        if input.len() != want {
            return Err(DeviceError::Batch(format!(
                "{} input bytes for {batch} images of {} bytes",
                input.len(),
                shape.input_bytes()
            )));
        }
        Ok(self.sessions(shape)?.run_at(precision, batch, input)?)
    }
}

impl Loading {
    /// The program of `shape` lowered at the session's precision and loaded in its arena; it must
    /// read the weights the session holds.
    fn make(&self, shape: Shape) -> Result<Resident, DeviceError> {
        let fp16 = self.precision == Precision::Fp16;
        let lowered = self.network.lower(shape, self.precision)?;
        if lowered.weights != self.plan {
            return Err(SpecError::Shape(format!(
                "{shape:?} reads other weights than the session holds"
            ))
            .into());
        }
        // The probabilities of an FP32 recogniser are the one answer too large to pin per shape.
        let read = match (&self.network, fp16) {
            (Network::Rec(_), false) => ReadMode::Pageable,
            _ => ReadMode::Pinned,
        };
        let sessions = PrecisionSessions::load_in_with(
            &self.runtime,
            (&self.store, &self.owner),
            Model {
                program: &lowered.program,
                labels: self.labels.iter().map(String::as_str).collect(),
                weights: self.host.clone(),
            },
            (self.max_batch, fp16, &Tiles(&self.tiles)),
            Some(&self.arena),
            SessionOptions {
                read,
                // The detector's pw1 and GELU run as one product at FP16 (plan 12, card F6).
                gelu_epilogue: fp16 && matches!(self.network, Network::Det(_)),
                ..SessionOptions::default()
            },
        )?;
        Ok(Resident {
            program: lowered.program,
            sessions,
        })
    }
}
