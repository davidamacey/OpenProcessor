//! The FP16 path of [`super::DeviceSession`]: one [`PrecisionSessions`] per input shape, in one arena.
//!
//! Each shape is lowered to its FP16 form ([`Network::lower`] at [`Precision::Fp16`]) and loaded as
//! the faces and detection families load theirs: the dense weights uploaded as FP16 beside the FP32
//! tensors the rerun reads, one CUDA graph per batch size in FP16 only, and an eager FP32 rerun of
//! each image whose casts flagged a value FP16 cannot hold. Every shape's session runs on the one
//! arena of the session, sized for the largest shape the network takes, so they run one at a time.
//! The weights are the same bytes at every shape (a program that reads others is refused), made
//! from the checkpoint once and uploaded through the store, which keeps one resident copy; the host
//! copy stays for a shape lowered after the load.
//!
//! The recogniser's class head and softmax are the FP32 island of the program (a pad logit of
//! minus `1e30` is no FP16 value), so its output rows are FP32 probabilities as at FP32.

use std::sync::Arc;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{DeviceArena, Model, Outcome, PrecisionSessions};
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
}

/// An FP16 session of a network.
pub(super) struct Fp16Session {
    loading: Loading,
    residents: ShapeSlots<Resident>,
}

impl std::fmt::Debug for Fp16Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSession")
            .field("precision", &Precision::Fp16)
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

impl Fp16Session {
    pub(super) fn new(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&Arc<WeightStore<CudaDevice>>, &ModelId),
        (network, ckpt, shapes): (Network, &Checkpoint, &[Shape]),
        max_batch: usize,
        tiles: TuneTable,
    ) -> Result<Self, DeviceError> {
        if max_batch == 0 {
            return Err(DeviceError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let largest = network.lower(network.ceiling()?, Precision::Fp16)?;
        let arena =
            PrecisionSessions::shared_arena(runtime, &[&largest.program], (max_batch, true))?;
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
    /// The program of `shape` lowered for FP16 and loaded in the session's arena; it must read the
    /// weights the session holds.
    fn make(&self, shape: Shape) -> Result<Resident, DeviceError> {
        let lowered = self.network.lower(shape, Precision::Fp16)?;
        if lowered.weights != self.plan {
            return Err(SpecError::Shape(format!(
                "{shape:?} reads other weights than the session holds"
            ))
            .into());
        }
        let sessions = PrecisionSessions::load_in(
            &self.runtime,
            (&self.store, &self.owner),
            Model {
                program: &lowered.program,
                labels: self.labels.iter().map(String::as_str).collect(),
                weights: self.host.clone(),
            },
            (self.max_batch, true, &Tiles(&self.tiles)),
            Some(&self.arena),
        )?;
        Ok(Resident {
            program: lowered.program,
            sessions,
        })
    }
}
