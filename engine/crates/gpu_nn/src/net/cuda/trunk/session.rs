//! The device side of a trunk session: binds the engine's contexts, runs each once eagerly and
//! captures `[trunk enqueue] + [non-finite guard] + [tail launches]` as one CUDA graph per
//! `(shape, batch)`, then replays them.
//!
//! The capture follows `TensorRT` 11.5 "Inference with CUDA Graphs": the engine's
//! enqueue is called once eagerly for a context before its capture (`TensorRT` does its deferred
//! shape and resource updates on the first call), a graph is bound to its context's addresses
//! (fixed by [`bind_batches`] before any pass), and a capture that fails is an error of the load:
//! the session never falls back to eager launches, which is the executor's decision.
//! [`Gpu::capture_nonempty`](cudakit::Gpu::capture_nonempty) is the one `unsafe` call, with the
//! contract `graph.rs` documents, kept here by ownership: the arena, the input, the
//! weight aliases and the engine are fields declared after the graphs, so they outlive them, and
//! `Drop` waits for the stream.

use std::any::Any;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cudakit::Graph;
use cudakit::cudarc::driver::sys::CUdevice_attribute;
use cudakit::cudarc::driver::{CudaSlice, CudaStream};
use gpu_runtime::TransferSink;
use gpu_runtime::gated;
use gpu_runtime::planner::CONTEXT_MEMORY_ALIGNMENT;

use super::{
    ContextKey, LayoutError, ShapeSpec, SharedSizes, Trunk, TrunkError, TrunkLayout, bind_batches,
};
use crate::kernels::NnRuntime;
use crate::kernels::linear::Math;
use crate::net::cuda::dual::runner_for;
use crate::net::cuda::graph::{BatchOutOfRange, PerBatch, ReadMode};
use crate::net::cuda::run::{
    BestRead, Bound, CompactRead, CudaRunError, DeviceArena, DeviceInput, DeviceSource, Readback,
    RowsRead, RowsReadSpec, Runner, expect_total,
};
use crate::net::cuda::suppression::SuppressionSlot;
use crate::net::cuda::views::{Alias, alias_buffers};
use crate::net::{Program, ProgramInput};
use crate::shape::SuppressParams;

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
    /// The card's CUDA memory alignment is not one the layout's scratch offsets satisfy.
    #[error(
        "the card's CUDA memory alignment is {card} bytes; an engine's scratch range is placed at a multiple of {CONTEXT_MEMORY_ALIGNMENT}, which only an alignment that divides it satisfies"
    )]
    ScratchAlignment {
        /// `CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT` of the card.
        card: i64,
    },
}

/// Whether a scratch range at a multiple of [`CONTEXT_MEMORY_ALIGNMENT`] meets the card's CUDA
/// memory alignment property (`cudaDeviceProp::textureAlignment`), which `setDeviceMemoryV2` asks
/// the range to be aligned to ("using `cudaGetDeviceProperties()`", `TensorRT` 11.5): the card's value
/// must be positive and divide ours.
///
/// # Errors
///
/// [`TrunkSessionError::ScratchAlignment`] for any other value.
pub fn check_scratch_alignment(card: i64) -> Result<(), TrunkSessionError> {
    let wanted = CONTEXT_MEMORY_ALIGNMENT as i64;
    if card > 0 && wanted % card == 0 {
        Ok(())
    } else {
        Err(TrunkSessionError::ScratchAlignment { card })
    }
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
    /// The largest batch served; every size `1..=max_batch` gets a graph unless `only_batch`
    /// names one.
    pub max_batch: usize,
    /// The one batch size the session binds and captures, every other refused at run: a range
    /// engine's shape made on its first call binds the engine's context of the size asked and no
    /// other (an execution context costs a creation and device memory of its own). `None` binds
    /// and captures every size `1..=max_batch`. The layout is planned for `max_batch` either way,
    /// so a one-size session fits the buffers of a session of every size.
    pub only_batch: Option<usize>,
    /// Whether each replay flags the images whose trunk outputs hold a NaN or an infinity
    /// ([`TrunkRead::flagged`]): the guard of an FP16 engine.
    pub guard: bool,
    /// The tails' weights.
    pub weights: TrunkWeights<'a>,
    /// How [`TrunkSession::run`] and [`TrunkSession::run_from_device`] copy the rows back:
    /// through the pinned block, or by a pageable copy for an unguarded session whose rows are
    /// large and whose host mostly reads each row's best class
    /// ([`TrunkSession::run_best_from_device`]); the block then holds nothing of the rows.
    pub read: ReadMode,
    /// Where the pinned read-back reports its copies; unused when the session loads into
    /// [`TrunkBuffers`], whose block reports to the sink it was made with.
    pub sink: Arc<dyn TransferSink>,
}

/// The arena, the input buffer and the pinned read-back block of several sessions of one engine
/// (a range engine's `(shape, batch)` groups), allocated once for the largest of them. Clones
/// share the allocations. The sessions run one after another on the runtime's one stream, so they
/// never use the buffers at the same time; each run takes the input and the block for its
/// own duration.
#[derive(Clone)]
pub struct TrunkBuffers {
    stream: Arc<CudaStream>,
    arena: DeviceArena,
    input: Arc<Mutex<DeviceInput>>,
    readback: Arc<Mutex<Readback>>,
}

impl std::fmt::Debug for TrunkBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrunkBuffers")
            .field("sizes", &self.sizes())
            .finish_non_exhaustive()
    }
}

/// The lock of a buffer a session holds; a run that panicked left it usable.
fn held<T>(buffer: &Mutex<T>) -> MutexGuard<'_, T> {
    buffer.lock().unwrap_or_else(PoisonError::into_inner)
}

impl TrunkBuffers {
    /// Allocates the buffers of `sizes` on `runtime`'s stream (the arena and the input zeroed, the
    /// block pinned), reporting the block's copies to `sink`. Size them for the largest session
    /// loaded into them: [`SharedSizes::of`] its layout.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::Cuda`] for a missing kernel area or a failed allocation.
    pub fn new(
        runtime: &Arc<NnRuntime>,
        sizes: SharedSizes,
        sink: Arc<dyn TransferSink>,
    ) -> Result<Self, TrunkSessionError> {
        let runner = Runner::load(runtime)?;
        let arena = runner.alloc_arena(sizes.arena)?;
        let input = runner.alloc_input(sizes.input)?;
        let readback = Readback::new(runner.stream(), sizes.read, sink)?;
        Ok(Self {
            stream: Arc::clone(runner.stream()),
            arena,
            input: Arc::new(Mutex::new(input)),
            readback: Arc::new(Mutex::new(readback)),
        })
    }

    /// The raw `CUstream` every session loaded into these buffers runs on: where an engine's
    /// context switches its optimisation profile before a session binds it.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::Operands`] for a handle outside 64 bits.
    pub fn raw_stream(&self) -> Result<u64, TrunkSessionError> {
        raw_stream(&self.stream)
    }

    /// The bytes the buffers hold (the read-back block rounded up to its allocation granule, zero
    /// when the buffers were made for pageable sessions alone).
    #[must_use]
    pub fn sizes(&self) -> SharedSizes {
        SharedSizes {
            arena: self.arena.bytes() as u64,
            input: held(&self.input).bytes(),
            read: held(&self.readback).bytes(),
        }
    }
}

/// What a replay answered.
#[derive(Debug, Clone, PartialEq)]
pub struct TrunkRead {
    /// The tail's output buffer, `[batch][rows][c]`.
    pub rows: Vec<f32>,
    /// The images (by position) whose trunk outputs held a non-finite value: their rows are not an
    /// answer. Always empty without the guard.
    pub flagged: Vec<usize>,
}

/// The per-image non-finite flags and the launch that sets them.
struct Guard {
    flags: CudaSlice<u32>,
}

/// A session whose forward pass of every `(shape, batch)` is a captured graph that runs the
/// engine's trunk and the tail on the session's stream.
pub struct TrunkSession {
    // Field order is drop order: the graphs go first, then what they replay on, the engine's
    // contexts after every graph that enqueues them, the runner (and its stream) last.
    graphs: Vec<PerBatch<(Graph, Bound)>>,
    guard: Option<Guard>,
    input: Arc<Mutex<DeviceInput>>,
    readback: Arc<Mutex<Readback>>,
    read: ReadMode,
    rows: Option<RowsRead>,
    layout: TrunkLayout,
    input_per_image: Vec<usize>,
    _aliases: Vec<Alias<u8>>,
    _weights: Box<dyn Any + Send>,
    _trunk: Box<dyn Trunk>,
    arena: DeviceArena,
    suppression: SuppressionSlot,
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

/// Everything one pass of a context queues besides the engine and the flags.
struct Pass<'a> {
    runner: &'a Runner,
    arena: &'a DeviceArena,
    empty: &'a DeviceInput,
    weights: &'a [&'a CudaSlice<u8>],
    key: ContextKey,
    outputs: Vec<(u64, usize)>,
}

impl Pass<'_> {
    /// Queues the pass on the session's stream: zero the flags, the engine's trunk, the guard
    /// over every output, the tail.
    fn queue(
        &self,
        trunk: &mut dyn Trunk,
        bound: &mut Bound,
        (guard, capturing): (Option<&mut Guard>, bool),
    ) -> Result<(), TrunkSessionError> {
        let stream = self.runner.stream();
        let mut guard = guard;
        if let Some(g) = guard.as_deref_mut() {
            stream
                .memset_zeros(&mut g.flags)
                .map_err(CudaRunError::from)?;
        }
        let raw = raw_stream(stream)?;
        if let Err(error) = trunk.enqueue(self.key, raw) {
            // The slot-release rule: nothing queued on the stream may outlive the failed call. Not
            // inside a capture, where nothing runs and a synchronise would only break it.
            if !capturing {
                let _ = stream.synchronize();
            }
            return Err(error.into());
        }
        if let Some(g) = guard {
            let batch = self.key.batch;
            let mut flags = g.flags.slice_mut(..batch);
            for &(at, per_image) in &self.outputs {
                let view = self.arena.f32_view(at, batch * per_image).ok_or_else(|| {
                    TrunkSessionError::Operands(format!(
                        "{} floats at byte {at} are outside the arena of {} bytes",
                        batch * per_image,
                        self.arena.bytes()
                    ))
                })?;
                self.runner
                    .norm()
                    .finite_flags(stream, &view, per_image, &mut flags)
                    .map_err(CudaRunError::from)?;
            }
        }
        bound.run(self.runner, self.empty, self.weights)?;
        Ok(())
    }
}

impl TrunkSession {
    /// Lays out, binds, runs and captures every context of `trunk` (those of
    /// [`TrunkLoad::only_batch`] when it names one) on `runtime`'s card, in an arena, an input
    /// buffer and a read-back block of the session's own.
    ///
    /// # Errors
    ///
    /// As [`Self::load_in`], less the shared buffers'.
    pub fn load(
        runtime: &Arc<NnRuntime>,
        trunk: Box<dyn Trunk>,
        params: TrunkLoad<'_>,
    ) -> Result<Self, TrunkSessionError> {
        Self::load_in(runtime, trunk, params, None)
    }

    /// [`Self::load`] into `shared`, when given, instead of buffers of the session's own: the
    /// buffers of [`TrunkBuffers::new`], on the same `runtime`, at least as large as this
    /// session's layout and read need. The contexts are bound at the shared arena's and input's
    /// addresses.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::ScratchAlignment`] for a card whose CUDA memory alignment the layout does
    /// not satisfy; [`TrunkSessionError::Layout`] for tails that do not match the engine's outputs or a profile
    /// shorter than `max_batch`; [`TrunkSessionError::Trunk`] for a refused binding or a failed
    /// enqueue; [`TrunkSessionError::Cuda`] for a missing kernel area, a failed allocation or eager
    /// pass; [`TrunkSessionError::Graph`] for a capture that fails or comes back empty;
    /// [`LayoutError::SharedTooSmall`] (as [`TrunkSessionError::Layout`]) naming the arena, the input or the
    /// read-back block of `shared` when it is smaller than the session needs, and
    /// [`TrunkSessionError::Operands`] for buffers made on another stream.
    #[expect(
        unsafe_code,
        reason = "stream capture is cudakit's unsafe call; the buffer contract is kept by ownership"
    )]
    pub fn load_in(
        runtime: &Arc<NnRuntime>,
        mut trunk: Box<dyn Trunk>,
        params: TrunkLoad<'_>,
        shared: Option<&TrunkBuffers>,
    ) -> Result<Self, TrunkSessionError> {
        let TrunkLoad {
            shapes,
            max_batch,
            only_batch,
            guard,
            weights,
            read: read_mode,
            sink,
        } = params;
        check_read(guard, read_mode)?;
        let sizes = batch_sizes(only_batch, max_batch)?;
        check_card_alignment(runtime)?;
        let layout = TrunkLayout::plan(&shapes, trunk.as_ref(), max_batch)?;
        if let Some(shared) = shared {
            shared.sizes().check_holds(SharedSizes::of(&layout, 0))?;
        }
        let tails: Vec<&Program> = shapes.iter().map(|s| s.tail).collect();
        let suppression = suppression_of(&tails)?;
        let runner = runner_for(runtime, &tails, None, Math::Fp32)?;
        suppression.prime(&runner)?;
        let stream = Arc::clone(runner.stream());
        let (arena, input) = device_buffers(shared, &runner, &layout)?;
        let empty = runner.alloc_input(1)?;
        // Declared after the allocations, so it runs before they are freed: any error from here
        // (a refused binding, a failed capture) leaves nothing queued on the stream.
        let _settle = Settle(&stream);
        bind_batches(
            &layout,
            trunk.as_mut(),
            (
                arena.base_address(&stream),
                held(&input).base_address(&stream),
            ),
            raw_stream(&stream)?,
            sizes.clone(),
        )?;
        let mut guard = guard
            .then(|| stream.alloc_zeros::<u32>(max_batch))
            .transpose()
            .map_err(CudaRunError::from)?
            .map(|flags| Guard { flags });
        let aliases = alias_buffers(&stream, weights.buffers);
        // The stream is idle before the first capture, whatever the store's uploads were.
        stream.synchronize().map_err(CudaRunError::from)?;
        let views: Vec<&CudaSlice<u8>> = aliases.iter().map(Alias::slice).collect();
        let mut graphs = Vec::with_capacity(shapes.len());
        let mut reads = 0;
        for (shape, spec) in shapes.iter().enumerate() {
            let per_image = output_floats(spec.tail, shape)?;
            let captured = PerBatch::capture_sizes(sizes.clone(), |batch| {
                let key = ContextKey { shape, batch };
                let context = layout.context(key)?;
                let mut bound = Bound::new(&runner, spec.tail, &context.plan, batch, &arena)?;
                reads = reads.max(bound.read_bytes());
                let pass = Pass {
                    runner: &runner,
                    arena: &arena,
                    empty: &empty,
                    weights: &views,
                    key,
                    outputs: context
                        .outputs
                        .iter()
                        .copied()
                        .zip(per_image.iter().copied())
                        .collect(),
                };
                // The eager pass the engine's documentation asks for before a capture; it also
                // loads the kernels.
                pass.queue(trunk.as_mut(), &mut bound, (guard.as_mut(), false))?;
                stream.synchronize().map_err(CudaRunError::from)?;
                // SAFETY: cudakit's contract is (1) buffers stay allocated at their captured
                // addresses for every replay, (2) no other thread uses the stream during the
                // capture, (3) a queued replay finishes before the buffers go. (1): the arena, the
                // input, the flags, the weight aliases and the engine (whose contexts hold the
                // bound addresses) are fields of the session, none ever replaced, and the bound
                // addresses never change after `bind_batches`. (2): the session is built on one
                // thread and its stream is its own (one runtime per session). (3): `Drop`
                // synchronizes the stream, and the graphs drop before everything else (field
                // order).
                let graph = unsafe {
                    gated::capture_nonempty::<TrunkSessionError>(runner.runtime().gpu(), || {
                        pass.queue(trunk.as_mut(), &mut bound, (guard.as_mut(), true))
                    })
                }?;
                Ok::<_, TrunkSessionError>((graph, bound))
            })?;
            graphs.push(captured);
        }
        drop(views);
        let flag_bytes = if guard.is_some() { 4 * max_batch } else { 0 };
        let read = pinned_bytes(read_mode, reads + flag_bytes);
        let readback = readback_for(shared, &runner, &layout, (read, sink))?;
        let input_per_image = shapes.iter().map(|s| s.input_bytes).collect();
        Ok(Self {
            graphs,
            guard,
            input,
            readback,
            read: read_mode,
            rows: None,
            layout,
            input_per_image,
            _aliases: aliases,
            _weights: weights.keep,
            _trunk: trunk,
            arena,
            suppression,
            runner,
        })
    }

    /// The suppression settings of the next run, one row per image of its batch; the run after it is
    /// back on the model's own. The tails' kernel reads them from a buffer the run writes first, so
    /// the captured graphs are not touched.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::Cuda`] for a model with no axis-aligned suppression, no rows, or a row
    /// with a value out of bounds.
    pub fn set_suppression(&mut self, rows: Vec<SuppressParams>) -> Result<(), TrunkSessionError> {
        Ok(self.suppression.set(rows)?)
    }

    /// The model's own suppression settings: `None` for a model with no axis-aligned suppression.
    #[must_use]
    pub fn suppression_defaults(&self) -> Option<SuppressParams> {
        self.suppression.defaults()
    }

    /// Writes the settings of a run of `batch` images, given or the defaults.
    fn write_suppression(&mut self, batch: usize) -> Result<(), TrunkSessionError> {
        if let Some(rows) = self.suppression.take(batch)? {
            self.runner.set_suppression(&rows)?;
        }
        Ok(())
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

    /// Makes the compact read of `spec` available ([`Self::run_compact_from_device`]): its device
    /// buffers are sized for the session's largest batch, and its reads go through the session's
    /// pinned block together with the guard's flags. The tail's output must be whole rows of the
    /// spec's width at every context.
    ///
    /// # Errors
    ///
    /// [`TrunkSessionError::Cuda`] for a spec [`RowsRead::new`] refuses, an output that is not
    /// whole rows of its width, a pinned block smaller than a compact read and the flags, or a
    /// failed allocation.
    pub fn with_rows_read(&mut self, spec: RowsReadSpec) -> Result<(), TrunkSessionError> {
        let max_batch = self.layout.max_batch();
        let rows = RowsRead::new(&self.runner, spec, max_batch)?;
        let flag_bytes = if self.guard.is_some() {
            4 * max_batch
        } else {
            0
        };
        let mut need = 0;
        for per_shape in &self.graphs {
            for batch in per_shape.sizes() {
                let (_, bound) = per_shape.get(batch)?;
                if !bound.compact_fits(&rows) {
                    return Err(CudaRunError::Operands(format!(
                        "a compact read of rows of {} floats, and the tail's output is not whole rows of that width",
                        rows.spec().width
                    ))
                    .into());
                }
                need = need.max(bound.compact_bytes(&rows) + flag_bytes);
            }
        }
        let have = held(&self.readback).bytes();
        if need > have {
            return Err(CudaRunError::Operands(format!(
                "a pinned block of {have} bytes for compact reads of {need}"
            ))
            .into());
        }
        self.rows = Some(rows);
        Ok(())
    }

    /// Whether [`Self::with_rows_read`] was called.
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_rows_read(&self) -> bool {
        self.rows.is_some()
    }

    /// [`Self::run_from_device`] reading, for each image, the rows the compact read gathers
    /// instead of every row. An image whose trunk outputs held a non-finite value is `None` in the
    /// answer and listed in [`CompactRead::flagged`]; an image with more rows than the cap is read
    /// whole.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device`]; [`TrunkSessionError::Operands`] when
    /// [`Self::with_rows_read`] was not called.
    pub fn run_compact_from_device(
        &mut self,
        key: ContextKey,
        parts: &[DeviceSource],
    ) -> Result<CompactRead, TrunkSessionError> {
        let outcome = self.run_compact_unsettled(key, parts);
        self.settle_on_error(&outcome);
        outcome
    }

    fn run_compact_unsettled(
        &mut self,
        key: ContextKey,
        parts: &[DeviceSource],
    ) -> Result<CompactRead, TrunkSessionError> {
        if self.rows.is_none() {
            return Err(TrunkSessionError::Operands(
                "a compact read asked of a session built without one".to_owned(),
            ));
        }
        expect_total(parts, self.input_bytes(key)?)?;
        self.runner
            .copy_input_from_device(parts, &mut held(&self.input))?;
        self.write_suppression(key.batch)?;
        let (graph, bound) = context_of(&self.graphs, key)?;
        graph.launch()?;
        let Some(rows) = self.rows.as_mut() else {
            unreachable!("checked above")
        };
        Ok(match &self.guard {
            Some(g) => bound.read_compact_flagged(
                &self.runner,
                &mut held(&self.readback),
                rows,
                &g.flags,
            )?,
            None => bound.read_compact(&self.runner, &mut held(&self.readback), rows)?,
        })
    }

    /// [`Self::run_from_device`] reading, for every row of `columns` values of the tail's output,
    /// its maximum and the lowest index of it instead of the rows: the arg-max runs on the card
    /// after the replay (`norm_argmax_f32`, [`Bound::read_best`]) and two words per row are copied
    /// back. The read of a classifier whose host wants each row's best class only (the OCR
    /// recogniser's rows on the TensorRT executor, 18,712 classes per time step); a row with
    /// nothing comparable answers `(u32::MAX, -inf)`. With the guard the images whose trunk
    /// outputs held a non-finite value are listed in [`BestRead::flagged`], read with the same
    /// wait: their rows are not an answer. [`Self::run_from_device`] stays the read of every row,
    /// the parity tools'.
    ///
    /// # Errors
    ///
    /// As [`Self::run_from_device`]; [`TrunkSessionError::Operands`] for an output that is not
    /// whole rows of `columns`.
    pub fn run_best_from_device(
        &mut self,
        key: ContextKey,
        parts: &[DeviceSource],
        columns: usize,
    ) -> Result<BestRead, TrunkSessionError> {
        let outcome = self.run_best_unsettled(key, parts, columns);
        self.settle_on_error(&outcome);
        outcome
    }

    fn run_best_unsettled(
        &self,
        key: ContextKey,
        parts: &[DeviceSource],
        columns: usize,
    ) -> Result<BestRead, TrunkSessionError> {
        expect_total(parts, self.input_bytes(key)?)?;
        self.runner
            .copy_input_from_device(parts, &mut held(&self.input))?;
        let (graph, bound) = context_of(&self.graphs, key)?;
        graph.launch()?;
        if let Some(g) = &self.guard {
            return Ok(bound.read_best_flagged(&self.runner, columns, &g.flags)?);
        }
        let (index, value) = bound.read_best(&self.runner, columns)?;
        Ok(BestRead {
            index,
            value,
            flagged: Vec::new(),
        })
    }

    /// The layout the session was built on.
    #[must_use]
    pub fn layout(&self) -> &TrunkLayout {
        &self.layout
    }

    /// The bytes of the arena the session runs in: its own allocation, or the shared one.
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
        let outcome = self.run_unsettled(key, input);
        self.settle_on_error(&outcome);
        outcome
    }

    fn run_unsettled(
        &mut self,
        key: ContextKey,
        input: &[u8],
    ) -> Result<TrunkRead, TrunkSessionError> {
        let expected = self.input_bytes(key)?;
        if input.len() != expected {
            return Err(TrunkSessionError::Operands(format!(
                "{} input bytes for {key}, {expected} expected",
                input.len()
            )));
        }
        self.runner.upload_input(input, &mut held(&self.input))?;
        self.replay(key)
    }

    /// After an error the call does not return before the session's stream is idle: a copy or a
    /// replay queued before the failure may still be in flight, and the caller reuses the slot of
    /// its input once the call has ended (the slot-release rule of `run_from_device_at`).
    fn settle_on_error<T>(&self, outcome: &Result<T, TrunkSessionError>) {
        if outcome.is_err() {
            // A failed wait leaves nothing more to do than return the first error.
            let _ = self.runner.stream().synchronize();
        }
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
        let outcome = self.run_from_device_unsettled(key, parts);
        self.settle_on_error(&outcome);
        outcome
    }

    fn run_from_device_unsettled(
        &mut self,
        key: ContextKey,
        parts: &[DeviceSource],
    ) -> Result<TrunkRead, TrunkSessionError> {
        expect_total(parts, self.input_bytes(key)?)?;
        self.runner
            .copy_input_from_device(parts, &mut held(&self.input))?;
        self.replay(key)
    }

    fn replay(&mut self, key: ContextKey) -> Result<TrunkRead, TrunkSessionError> {
        self.write_suppression(key.batch)?;
        let (graph, bound) = context_of(&self.graphs, key)?;
        graph.launch()?;
        if self.read == ReadMode::Pageable {
            return Ok(TrunkRead {
                rows: bound.read_output(&self.runner)?,
                flagged: Vec::new(),
            });
        }
        // The guard's flags come down with the rows in one pinned copy and one wait.
        let read = match &self.guard {
            Some(g) => bound.read_flagged(&self.runner, &mut held(&self.readback), &g.flags)?,
            None => bound.read(&self.runner, &mut held(&self.readback))?,
        };
        Ok(TrunkRead {
            rows: read.rows,
            flagged: read.flagged,
        })
    }
}

/// [`check_scratch_alignment`] of the CUDA memory alignment of `runtime`'s card.
fn check_card_alignment(runtime: &NnRuntime) -> Result<(), TrunkSessionError> {
    let card = runtime
        .gpu()
        .context()
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT)
        .map_err(CudaRunError::from)?;
    check_scratch_alignment(i64::from(card))
}

/// The batch sizes a session binds and captures: `only` alone, or every size `1..=max_batch`.
fn batch_sizes(
    only: Option<usize>,
    max_batch: usize,
) -> Result<RangeInclusive<usize>, TrunkSessionError> {
    match only {
        None => Ok(1..=max_batch),
        Some(batch) if (1..=max_batch).contains(&batch) => Ok(batch..=batch),
        Some(batch) => Err(TrunkSessionError::Operands(format!(
            "a session of the one batch {batch}, of a layout of batches 1 to {max_batch}"
        ))),
    }
}

/// A pageable read copies the rows alone: the guard's flags come down with the rows through the
/// pinned block, so a guarded session reads pinned.
fn check_read(guard: bool, read: ReadMode) -> Result<(), TrunkSessionError> {
    if guard && read == ReadMode::Pageable {
        return Err(TrunkSessionError::Operands(
            "a guarded session reads its flags with its rows through the pinned block: a pageable read has no guard".to_owned(),
        ));
    }
    Ok(())
}

/// The bytes of the pinned block a session of `read` needs for rows and flags of `pinned` bytes.
fn pinned_bytes(read: ReadMode, pinned: usize) -> usize {
    match read {
        ReadMode::Pinned => pinned,
        ReadMode::Pageable => 0,
    }
}

/// The arena and the input of a session: the shared ones, when they are on the session's stream,
/// else new ones of the layout's size.
fn device_buffers(
    shared: Option<&TrunkBuffers>,
    runner: &Runner,
    layout: &TrunkLayout,
) -> Result<(DeviceArena, Arc<Mutex<DeviceInput>>), TrunkSessionError> {
    match shared {
        Some(shared) if !Arc::ptr_eq(&shared.stream, runner.stream()) => {
            Err(TrunkSessionError::Operands(
                "shared buffers made on another stream than this session's runtime".to_owned(),
            ))
        }
        Some(shared) => Ok((shared.arena.clone(), Arc::clone(&shared.input))),
        None => Ok((
            runner.alloc_arena(layout.arena_bytes())?,
            Arc::new(Mutex::new(runner.alloc_input(layout.input_bytes())?)),
        )),
    }
}

/// The read-back block of a session that reads `read` bytes at most: the shared one when it holds
/// them, else a new one reporting to the load's sink.
fn readback_for(
    shared: Option<&TrunkBuffers>,
    runner: &Runner,
    layout: &TrunkLayout,
    (read, sink): (usize, Arc<dyn TransferSink>),
) -> Result<Arc<Mutex<Readback>>, TrunkSessionError> {
    match shared {
        Some(shared) => {
            shared.sizes().check_holds(SharedSizes::of(layout, read))?;
            Ok(Arc::clone(&shared.readback))
        }
        None => Ok(Arc::new(Mutex::new(Readback::new(
            runner.stream(),
            read,
            sink,
        )?))),
    }
}

/// The graph and bindings of `key`.
fn context_of(
    graphs: &[PerBatch<(Graph, Bound)>],
    key: ContextKey,
) -> Result<&(Graph, Bound), TrunkSessionError> {
    let per_shape = graphs.get(key.shape).ok_or_else(|| {
        TrunkSessionError::Operands(format!(
            "no shape {} in a session of {}",
            key.shape,
            graphs.len()
        ))
    })?;
    Ok(per_shape.get(key.batch)?)
}

/// Waits for the stream when it goes out of scope: the load's error paths leave nothing in flight.
struct Settle<'a>(&'a cudakit::cudarc::driver::CudaStream);

impl Drop for Settle<'_> {
    fn drop(&mut self) {
        // A failure here leaves nothing to do.
        let _ = self.0.synchronize();
    }
}

/// The raw `CUstream` of `stream`, as the engine takes it.
fn raw_stream(stream: &cudakit::cudarc::driver::CudaStream) -> Result<u64, TrunkSessionError> {
    u64::try_from(stream.cu_stream().addr())
        .map_err(|_| TrunkSessionError::Operands("a stream handle outside 64 bits".to_owned()))
}

impl Drop for TrunkSession {
    fn drop(&mut self) {
        // A queued replay would write buffers freed next. A failure here leaves nothing to do.
        let _ = self.runner.stream().synchronize();
    }
}

/// The suppression slot of a session over `tails`: every tail of one model has the same settings.
fn suppression_of(tails: &[&Program]) -> Result<SuppressionSlot, TrunkSessionError> {
    let first = tails.first().map(|t| SuppressionSlot::of(t));
    let Some(slot) = first else {
        return Err(TrunkSessionError::Operands(
            "a session of no tail".to_owned(),
        ));
    };
    if tails.iter().any(|t| t.suppression() != slot.defaults()) {
        return Err(TrunkSessionError::Operands(
            "the tails of one model disagree on their suppression settings".to_owned(),
        ));
    }
    Ok(slot)
}

/// The floats of one image of each of the tail's maps, in map order.
fn output_floats(tail: &Program, shape: usize) -> Result<Vec<usize>, TrunkSessionError> {
    let ProgramInput::Maps(maps) = tail.input else {
        return Err(LayoutError::NotMaps { shape }.into());
    };
    Ok(maps
        .ids()
        .map(|id| usize::try_from(tail.buffer_bytes(id, 1) / 4).unwrap_or(usize::MAX))
        .collect())
}
