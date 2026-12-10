//! The device side of a trunk session: binds the engine's contexts, runs each once eagerly and
//! captures `[trunk enqueue] + [tail launches]` as one CUDA graph per
//! `(shape, batch)`, then replays them.
//!
//! The capture follows `TensorRT` 11.5 "Optimizing `TensorRT` Performance", "CUDA Graphs": the engine's
//! enqueue is called once eagerly for a context before its capture (`TensorRT` does its deferred
//! shape and resource updates on the first call), a graph is bound to its context's addresses
//! (fixed by [`bind_contexts`] before any pass), and a capture that fails is an error of the load:
//! the session never falls back to eager launches, which is the executor's decision.
//! [`Gpu::capture_nonempty`](cudakit::Gpu::capture_nonempty) is the one `unsafe` call, with the
//! contract `graph.rs` documents, kept here by ownership: the arena, the input, the
//! weight aliases and the engine are fields declared after the graphs, so they outlive them, and
//! `Drop` waits for the stream.

use std::any::Any;
use std::sync::Arc;

use cudakit::Graph;
use cudakit::cudarc::driver::CudaSlice;
use gpu_runtime::TransferSink;

use super::{ContextKey, LayoutError, ShapeSpec, Trunk, TrunkError, TrunkLayout, bind_contexts};
use crate::kernels::NnRuntime;
use crate::net::Program;
use crate::net::cuda::dual::runner_for;
use crate::net::cuda::graph::{BatchOutOfRange, PerBatch};
use crate::net::cuda::run::{
    Bound, CudaRunError, DeviceArena, DeviceInput, DeviceSource, Readback, Runner, expect_total,
};
use crate::net::cuda::views::{Alias, alias_buffers};

/// Why a trunk session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TrunkSessionError {
    /// The layout was refused.
    #[error(transparent)]
    Layout(#[from] LayoutError),
    /// The device runner refused or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The engine refused or failed.
    #[error(transparent)]
    Trunk(#[from] TrunkError),
    /// A graph could not be captured or launched (including a capture the engine invalidated).
    #[error("CUDA graph: {0}")]
    Graph(#[from] cudakit::Error),
    /// A context the session was not built for, or an input of the wrong size.
    #[error("{0}")]
    Operands(String),
}

impl From<BatchOutOfRange> for TrunkSessionError {
    fn from(error: BatchOutOfRange) -> Self {
        Self::Operands(error.to_string())
    }
}

/// The weights of the tail programs, uploaded by the caller (the weight store): one device buffer
/// per weight of the programs, a zero-length one for a weight no tail step reads, and whatever owns
/// them, kept alive as long as the graphs.
pub struct TrunkWeights<'a> {
    /// The buffers, in the programs' weight order.
    pub buffers: &'a [&'a CudaSlice<u8>],
    /// The owner of `buffers`.
    pub keep: Box<dyn Any + Send>,
}

/// What a trunk session is built from.
pub struct TrunkLoad<'a> {
    /// The tail of each input shape of the engine, in the engine's order.
    pub shapes: Vec<ShapeSpec<'a>>,
    /// The largest batch served; every size `1..=max_batch` gets a graph.
    pub max_batch: usize,
    /// The tails' weights.
    pub weights: TrunkWeights<'a>,
    /// Where the pinned read-back reports its copies.
    pub sink: Arc<dyn TransferSink>,
}

/// What a replay answered.
#[derive(Debug, Clone, PartialEq)]
pub struct TrunkRead {
    /// The tail's output buffer, `[batch][rows][c]`.
    pub rows: Vec<f32>,
}
/// A session whose forward pass of every `(shape, batch)` is a captured graph that runs the
/// engine's trunk and the tail on the session's stream.
pub struct TrunkSession {
    // Field order is drop order: the graphs go first, then what they replay on, the engine's
    // contexts after every graph that enqueues them, the runner (and its stream) last.
    graphs: Vec<PerBatch<(Graph, Bound)>>,
    input: DeviceInput,
    readback: Readback,
    layout: TrunkLayout,
    input_per_image: Vec<usize>,
    _aliases: Vec<Alias<u8>>,
    _weights: Box<dyn Any + Send>,
    _trunk: Box<dyn Trunk>,
    arena: DeviceArena,
    runner: Runner,
}

impl std::fmt::Debug for TrunkSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrunkSession")
            .field("shapes", &self.layout.shapes())
            .field("max_batch", &self.layout.max_batch())
            .finish_non_exhaustive()
    }
}

/// Everything one pass of a context queues besides the engine.
struct Pass<'a> {
    runner: &'a Runner,
    empty: &'a DeviceInput,
    weights: &'a [&'a CudaSlice<u8>],
    key: ContextKey,
}

impl Pass<'_> {
    /// Queues the pass on the session's stream: the engine's trunk, then the tail.
    fn queue(&self, trunk: &mut dyn Trunk, bound: &mut Bound) -> Result<(), TrunkSessionError> {
        let stream = self.runner.stream();
        let raw = u64::try_from(stream.cu_stream().addr()).map_err(|_| {
            TrunkSessionError::Operands("a stream handle outside 64 bits".to_owned())
        })?;
        if let Err(error) = trunk.enqueue(self.key, raw) {
            // The slot-release rule: nothing queued on the stream may outlive the failed call.
            let _ = stream.synchronize();
            return Err(error.into());
        }
        bound.run(self.runner, self.empty, self.weights)?;
        Ok(())
    }
}

impl TrunkSession {
    /// Lays out, binds, runs and captures every context of `trunk` on `runtime`'s card.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::Layout`] for tails that do not match the engine's outputs or a profile
    /// shorter than `max_batch`; [`TrunkSessionError::Trunk`] for a refused binding or a failed
    /// enqueue; [`TrunkSessionError::Cuda`] for a missing kernel area, a failed allocation or eager
    /// pass; [`TrunkSessionError::Graph`] for a capture that fails or comes back empty.
    #[expect(
        unsafe_code,
        reason = "stream capture is cudakit's unsafe call; the buffer contract is kept by ownership"
    )]
    pub fn load(
        runtime: &Arc<NnRuntime>,
        mut trunk: Box<dyn Trunk>,
        params: TrunkLoad<'_>,
    ) -> Result<Self, TrunkSessionError> {
        let TrunkLoad {
            shapes,
            max_batch,
            weights,
            sink,
        } = params;
        let layout = TrunkLayout::plan(&shapes, trunk.as_ref(), max_batch)?;
        let tails: Vec<&Program> = shapes.iter().map(|s| s.tail).collect();
        let runner = runner_for(runtime, &tails, false)?;
        let stream = Arc::clone(runner.stream());
        let arena = runner.alloc_arena(layout.arena_bytes())?;
        let input = runner.alloc_input(layout.input_bytes())?;
        let empty = runner.alloc_input(1)?;
        bind_contexts(
            &layout,
            trunk.as_mut(),
            (arena.base_address(&stream), input.base_address(&stream)),
        )?;
        let aliases = alias_buffers(&stream, weights.buffers);
        // The stream is idle before the first capture, whatever the store's uploads were.
        stream.synchronize().map_err(CudaRunError::from)?;
        let views: Vec<&CudaSlice<u8>> = aliases.iter().map(Alias::slice).collect();
        let mut graphs = Vec::with_capacity(shapes.len());
        let mut reads = 0;
        for (shape, spec) in shapes.iter().enumerate() {
            let captured = PerBatch::capture(max_batch, |batch| {
                let key = ContextKey { shape, batch };
                let context = layout.context(key)?;
                let mut bound = Bound::new(&runner, spec.tail, &context.plan, batch, &arena)?;
                reads = reads.max(bound.read_bytes());
                let pass = Pass {
                    runner: &runner,
                    empty: &empty,
                    weights: &views,
                    key,
                };
                // The eager pass the engine's documentation asks for before a capture; it also
                // loads the kernels.
                pass.queue(trunk.as_mut(), &mut bound)?;
                stream.synchronize().map_err(CudaRunError::from)?;
                // SAFETY: cudakit's contract is (1) buffers stay allocated at their captured
                // addresses for every replay, (2) no other thread uses the stream during the
                // capture, (3) a queued replay finishes before the buffers go. (1): the arena, the
                // input, the weight aliases and the engine (whose contexts hold the
                // bound addresses) are fields of the session, none ever replaced, and the bound
                // addresses never change after `bind_contexts`. (2): the session is built on one
                // thread and its stream is its own (one runtime per session). (3): `Drop`
                // synchronizes the stream, and the graphs drop before everything else (field
                // order).
                let graph = unsafe {
                    runner
                        .runtime()
                        .gpu()
                        .capture_nonempty::<TrunkSessionError>(|| {
                            pass.queue(trunk.as_mut(), &mut bound)
                        })
                }?;
                Ok::<_, TrunkSessionError>((graph, bound))
            })?;
            graphs.push(captured);
        }
        drop(views);
        let readback = Readback::new(&stream, reads, sink)?;
        let input_per_image = shapes.iter().map(|s| s.input_bytes).collect();
        Ok(Self {
            graphs,
            input,
            readback,
            layout,
            input_per_image,
            _aliases: aliases,
            _weights: weights.keep,
            _trunk: trunk,
            arena,
            runner,
        })
    }

    /// The bytes of the input of `key`: `batch` images of the shape's planar `uint8`.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::Layout`] for a context the session was not built for.
    pub fn input_bytes(&self, key: ContextKey) -> Result<usize, TrunkSessionError> {
        self.layout.context(key)?;
        Ok(self.input_per_image[key.shape] * key.batch)
    }

    /// The layout the session was built on.
    #[must_use]
    pub fn layout(&self) -> &TrunkLayout {
        &self.layout
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena.bytes()
    }

    /// The stream every replay is queued on.
    #[must_use]
    pub fn stream(&self) -> &Arc<cudakit::cudarc::driver::CudaStream> {
        self.runner.stream()
    }

    /// Uploads `input` (`key.batch` images of the shape's planar `uint8`), replays the graph of
    /// `key` and reads the tail's output.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::Layout`] for a context the session was not built for;
    /// [`TrunkSessionError::Operands`] for an input of the wrong size; the driver's error for a
    /// failed copy, replay or read.
    pub fn run(&mut self, key: ContextKey, input: &[u8]) -> Result<TrunkRead, TrunkSessionError> {
        let expected = self.input_bytes(key)?;
        if input.len() != expected {
            return Err(TrunkSessionError::Operands(format!(
                "{} input bytes for {key}, {expected} expected",
                input.len()
            )));
        }
        self.runner.upload_input(input, &mut self.input)?;
        self.replay(key)
    }

    /// [`Self::run`] with the images copied from `parts` on the card, as
    /// [`CapturedSession::run_from_device`](crate::net::cuda::CapturedSession::run_from_device).
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; parts of another total size are [`CudaRunError::Operands`].
    pub fn run_from_device(
        &mut self,
        key: ContextKey,
        parts: &[DeviceSource],
    ) -> Result<TrunkRead, TrunkSessionError> {
        expect_total(parts, self.input_bytes(key)?)?;
        self.runner.copy_input_from_device(parts, &mut self.input)?;
        self.replay(key)
    }

    fn replay(&mut self, key: ContextKey) -> Result<TrunkRead, TrunkSessionError> {
        let per_shape = self
            .graphs
            .get(key.shape)
            .ok_or_else(|| TrunkSessionError::Operands(format!("no shape {}", key.shape)))?;
        let (graph, bound) = per_shape.get(key.batch)?;
        graph.launch()?;
        let read = bound.read(&self.runner, &mut self.readback)?;
        Ok(TrunkRead { rows: read.rows })
    }
}

impl Drop for TrunkSession {
    fn drop(&mut self) {
        // A queued replay would write buffers freed next. A failure here leaves nothing to do.
        let _ = self.runner.stream().synchronize();
    }
}
