//! The TensorRT executor on the card (plan 09 section 3.3): [`TrtSessions`] opens a model's current
//! engine inside the frame engine's process and runs it as the trunk of a
//! [`gpu_nn::net::cuda::TrunkSession`] on the session's own stream and arena.
//!
//! - **Weights.** TensorRT allocates the engine's weights through the runtime's allocator: each
//!   allocation is a lease of the governor plus device memory of the card (`CardMemory`), held for
//!   the engine's life; a refused lease fails the deserialization and the load is refused as over
//!   budget (`LoadError::Vram`).
//! - **Trust.** Deserializing a plan runs native code from it ("How TensorRT Works", Engine
//!   Deserialization and the Trust Boundary): the bytes deserialized are hashed again and must be the
//!   `plan_sha256` the checks of section 4.4 accepted moments before.
//! - **One precision per model.** An FP16 engine runs with the guard: an image whose outputs are
//!   not finite fails its call with `fp16_non_finite` and is counted; no FP32 engine is opened or
//!   kept for it.
//!
//! Nothing here runs without a card; the device legs (an engine built on the card, enqueue captured
//! and replayed, rows equal to ONNX Runtime and to the `rust` executor) are the wave's (plan 09
//! section 9.2).

use std::path::Path;
use std::sync::Arc;

use gpu_nn::net::cuda::{ReadMode, ShapeSpec, TrunkBuffers, TrunkLoad, TrunkSession, TrunkWeights};
use gpu_runtime::{
    CudaDevice, DeviceBackend, EvictingGovernor, GpuError, LoadContext, LoadError, ModelId,
};

use crate::models::executor::{PlacedTails, TrtPlacement};
use gpu_trt::{Allocator, DeviceBlock, DeviceMemory, Engine, Library, Runtime, TrtVersion};
use sha2::{Digest, Sha256};

use super::detect::{DetectorTails, TrtDetect, TrunkRun};
use super::embed::{RowsShapes, TrtRows, TrtRowsPlacement, tail_of};
use super::engine_dir::CurrentEngine;
use super::faces::{FaceTails, TrtFaces};
use super::range::{ContextPool, MakeShape, RangePlan, RangeProbe, RangeRows, RangeTrunk};
use super::trunk::{CHANNELS, LeasedTails, TrtTrunk, TrunkTails, check_engine, load_error};
use super::{TRT_CUDA, TrtHost, TrtSide};
use crate::models::device::CudaSessions;
use crate::models::families::Folder;
use crate::models::metrics::{ModelMetrics, ShapeLoads};
use crate::models::non_finite::NonFinite;
use crate::models::rows::RowsRun;
use crate::models::yolo::DetectRun;

/// Device memory of the card for TensorRT's weights: an allocation of the card's stream, its address
/// taken from the slice (`CudaSlice::leak`) and given back to a slice when TensorRT frees it.
struct CardMemory(Arc<CudaDevice>);

/// Frees a leaked allocation when TensorRT gives it back.
struct OnDrop(Option<Box<dyn FnOnce() + Send>>);

impl Drop for OnDrop {
    fn drop(&mut self) {
        if let Some(free) = self.0.take() {
            free();
        }
    }
}

impl DeviceMemory for CardMemory {
    #[expect(
        unsafe_code,
        reason = "a leaked device allocation is given back to cudarc to be freed"
    )]
    fn allocate(&self, bytes: u64) -> Result<DeviceBlock, GpuError> {
        let len =
            usize::try_from(bytes).map_err(|_| GpuError::OutOfMemory { bytes: usize::MAX })?;
        let slice = self.0.alloc(len)?;
        let stream = Arc::clone(slice.stream());
        // The allocation and its zero fill are queued on the card's stream; TensorRT writes the
        // weights on its own, so the fill must be done before the address is handed over.
        stream.synchronize().map_err(|e| GpuError::Driver {
            call: "cuStreamSynchronize",
            message: e.to_string(),
        })?;
        let address = slice.leak();
        let free = move || {
            // SAFETY: `address` is the start of an allocation of `len` bytes on `stream`'s context
            // that `leak` released from its slice; this closure runs once, when TensorRT frees the
            // block, and the slice made here is dropped at once, which frees it.
            drop(unsafe { stream.upgrade_device_ptr::<u8>(address, len) });
        };
        Ok(DeviceBlock::new(address, OnDrop(Some(Box::new(free)))))
    }
}

/// The TensorRT side of the engine on its card (module docs).
pub struct TrtSessions {
    library: Result<Library, String>,
    host: Result<TrtHost, String>,
    cuda: Arc<CudaSessions>,
    metrics: ModelMetrics,
}

impl TrtSessions {
    /// The TensorRT side over `libnvinfer.so.11` of `lib_dir` (opened only when some family may
    /// run on TensorRT, `wanted`), on the card of compute capability `capability` named
    /// `card_name`. A library that does not open is kept as the reason no engine can run: under
    /// `auto` the families then run on `rust`, loudly; a family set to `tensorrt` refuses with it.
    pub fn open(
        (lib_dir, wanted): (&Path, bool),
        (capability, card_name): ((u32, u32), &str),
        cuda: Arc<CudaSessions>,
        metrics: ModelMetrics,
    ) -> Self {
        let library = if wanted {
            Library::open(lib_dir).map_err(|e| e.to_string())
        } else {
            Err("every family runs on rust (OP_FRAME_ENGINE_EXECUTOR)".to_owned())
        };
        let host = library.as_ref().map_err(Clone::clone).map(|lib| {
            host_of(
                gpu_trt::TrtApi::version(lib),
                capability,
                card_name.to_owned(),
            )
        });
        Self {
            library,
            host,
            cuda,
            metrics,
        }
    }

    /// The engine of `engine`'s plan, deserialized once its bytes are shown to be the ones the
    /// checks of section 4.4 accepted; its weights are leased from `governor` for `id`.
    fn open_engine(
        &self,
        (id, device): (&ModelId, &Arc<CudaDevice>),
        governor: &Arc<EvictingGovernor>,
        engine: &CurrentEngine,
    ) -> Result<Engine, LoadError> {
        let library = self
            .library
            .as_ref()
            .map_err(|e| LoadError::Failed(e.clone()))?;
        let plan = std::fs::read(engine.plan_path())
            .map_err(|e| LoadError::Failed(format!("{}: {e}", engine.plan_path().display())))?;
        let digest: String = Sha256::digest(&plan)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if digest != engine.record.plan_sha256 {
            return Err(LoadError::Failed(format!(
                "{}: the plan's SHA-256 is {digest}, engine.json says {}",
                engine.plan_path().display(),
                engine.record.plan_sha256
            )));
        }
        let allocator = Allocator::new(
            Arc::clone(governor),
            id.clone(),
            Arc::new(CardMemory(Arc::clone(device))),
        );
        let runtime = Runtime::new(library, allocator)?;
        Ok(Engine::deserialize(&runtime, &plan)?)
    }

    /// A session of `engine` serving `tails` at batches up to `max_batch`.
    fn session(
        &self,
        (id, device, sink): (
            &ModelId,
            &Arc<CudaDevice>,
            Arc<dyn gpu_runtime::TransferSink>,
        ),
        governor: &Arc<EvictingGovernor>,
        engine: &CurrentEngine,
        tails: &impl TrunkTails,
        (max_batch, guard): (usize, bool),
    ) -> Result<TrunkSession, LoadError> {
        let deserialized = self.open_engine((id, device), governor, engine)?;
        let trunk = TrtTrunk::new(deserialized, &engine.record, tails.hw(), tails.roles())
            .map_err(|e| LoadError::Failed(e.to_string()))?;
        let session_runtime = self.cuda.session_runtime()?;
        TrunkSession::load(
            &session_runtime,
            Box::new(trunk),
            TrunkLoad {
                shapes: tails.specs(),
                max_batch,
                only_batch: None,
                guard,
                weights: TrunkWeights {
                    buffers: &[],
                    keep: Box::new(()),
                },
                read: ReadMode::Pinned,
                sink,
            },
        )
        .map_err(load_error)
    }

    /// The sessions of a range engine (plan 29 section 3.5): the engine checked against its record,
    /// one arena, input and read-back block sized for the range's largest shape and batch, one pool
    /// of execution contexts, the warm shapes' sessions made now and every other `(shape, batch)`'s
    /// on its first call.
    fn range_rows(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        placement: &TrtRowsPlacement,
        plan: &Arc<RangePlan>,
    ) -> Result<RangeRows, LoadError> {
        let failed = |e: &dyn std::fmt::Display| LoadError::Failed(e.to_string());
        let engine =
            self.open_engine((ctx.id, ctx.device), &placement.governor, &placement.engine)?;
        check_engine(&engine, &placement.engine.record).map_err(|e| failed(&e))?;
        let runtime = self.cuda.session_runtime()?;
        let sink = Arc::clone(ctx.weights.sink());
        let sizes = plan.ceiling(placement.guard).map_err(|e| failed(&e))?;
        let buffers =
            TrunkBuffers::new(&runtime, sizes, Arc::clone(&sink)).map_err(|e| failed(&e))?;
        let stream = buffers.raw_stream().map_err(|e| failed(&e))?;
        let probe = RangeProbe::new(&engine, plan, stream)?;
        let shapes = RangeShapes {
            probe,
            pool: ContextPool::default(),
            engine,
            plan: Arc::clone(plan),
            buffers,
            guard: placement.guard,
            sink,
            runtime,
        };
        RangeRows::new(
            Box::new(shapes),
            Arc::clone(plan),
            (
                NonFinite::of(&self.metrics, ctx.id),
                ShapeLoads::of(&self.metrics, ctx.id),
            ),
        )
    }
}

/// Makes a range engine's session of one shape on the card, in the engine's shared buffers, its
/// contexts from the engine's pool.
struct RangeShapes {
    // Field order is drop order: the contexts go before the engine they were made from, and the
    // runtime last: once nobody holds it, `CudaSessions::session_runtime` lends it to another load,
    // whose capture on its stream must not record the free of these buffers.
    probe: RangeProbe,
    pool: ContextPool,
    engine: Engine,
    plan: Arc<RangePlan>,
    buffers: TrunkBuffers,
    guard: bool,
    sink: Arc<dyn gpu_runtime::TransferSink>,
    runtime: Arc<gpu_nn::kernels::NnRuntime>,
}

impl MakeShape for RangeShapes {
    fn make(
        &mut self,
        hw: (usize, usize),
        only_batch: Option<usize>,
    ) -> Result<Box<dyn TrunkRun>, LoadError> {
        let plan = &self.plan;
        let rows = self.probe.rows(plan, hw).map_err(LoadError::Failed)?;
        let tail = tail_of(plan.kind, (rows, plan.channels)).map_err(LoadError::Failed)?;
        let trunk = RangeTrunk::at((self.engine.clone(), &self.pool), plan, hw, rows);
        let session = TrunkSession::load_in(
            &self.runtime,
            Box::new(trunk),
            TrunkLoad {
                shapes: vec![ShapeSpec {
                    tail: &tail,
                    input_bytes: CHANNELS * hw.0 * hw.1,
                }],
                max_batch: plan.max_batch,
                only_batch,
                guard: self.guard,
                weights: TrunkWeights {
                    buffers: &[],
                    keep: Box::new(()),
                },
                read: plan.read_mode(self.guard),
                sink: Arc::clone(&self.sink),
            },
            Some(&self.buffers),
        )
        .map_err(load_error)?;
        Ok(Box::new(session))
    }
}

/// The library and card an engine must match.
pub fn host_of(version: TrtVersion, capability: (u32, u32), card_name: String) -> TrtHost {
    TrtHost {
        version: version.to_string(),
        lib_version: i64::from(version.major * 10_000 + version.minor * 100 + version.patch),
        cuda: TRT_CUDA.to_owned(),
        compute_capability: format!("{}.{}", capability.0, capability.1),
        card_name,
    }
}

impl TrtSide<CudaDevice> for Arc<TrtSessions> {
    fn host(&self) -> Result<&TrtHost, String> {
        self.host.as_ref().map_err(Clone::clone)
    }

    fn yolo(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        placement: &TrtPlacement,
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        let PlacedTails::Detector(tails) = &placement.tails else {
            return Err(LoadError::Failed(
                "a detector was placed on another family's tails".to_owned(),
            ));
        };
        let primary = TrtSessions::primary(self, ctx, at, placement.parts(&placement.tails))?;
        Ok(Box::new(TrtDetect::new(
            Box::new(primary),
            NonFinite::of(&self.metrics, ctx.id),
            DetectorTails::clone(tails),
        )))
    }

    fn faces(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        placement: &TrtPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let PlacedTails::Faces(tails) = &placement.tails else {
            return Err(LoadError::Failed(
                "a face network was placed on another family's tails".to_owned(),
            ));
        };
        let primary = TrtSessions::primary(self, ctx, at, placement.parts(&placement.tails))?;
        let faces = TrtFaces::new(
            Box::new(primary),
            NonFinite::of(&self.metrics, ctx.id),
            FaceTails::clone(tails),
        )
        .map_err(|e| LoadError::Failed(format!("the compact read of the detector: {e}")))?;
        Ok(Box::new(faces))
    }

    fn rows(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        placement: &TrtRowsPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let tails = match &placement.tails {
            RowsShapes::Range(plan) => {
                return Ok(Box::new(self.range_rows(ctx, placement, plan)?));
            }
            RowsShapes::Fixed(tails) => tails,
        };
        let parts = SessionParts {
            engine: &placement.engine,
            tails,
            governor: &placement.governor,
            guard: placement.guard,
        };
        let primary = TrtSessions::primary(self, ctx, at, parts)?;
        Ok(Box::new(TrtRows::new(
            Box::new(primary),
            NonFinite::of(&self.metrics, ctx.id),
            tails,
        )))
    }
}

/// What a model's session is made from: the engine, the tails, the card's ledger and whether it
/// runs with the guard (an FP16 engine).
struct SessionParts<'a, T> {
    engine: &'a CurrentEngine,
    tails: &'a T,
    governor: &'a Arc<EvictingGovernor>,
    guard: bool,
}

impl TrtPlacement {
    fn parts<'a, T>(&'a self, tails: &'a T) -> SessionParts<'a, T> {
        SessionParts {
            engine: &self.engine,
            tails,
            governor: &self.governor,
            guard: self.guard,
        }
    }
}

impl TrtSessions {
    /// The session of `parts`' engine, with the guard for an FP16 engine.
    fn primary<T: LeasedTails>(
        this: &Arc<Self>,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        parts: SessionParts<'_, T>,
    ) -> Result<TrunkSession, LoadError> {
        let SessionParts {
            engine,
            tails,
            governor,
            guard,
        } = parts;
        let sink = Arc::clone(ctx.weights.sink());
        this.session(
            (ctx.id, ctx.device, sink),
            governor,
            engine,
            tails,
            (at.max_batch, guard),
        )
    }
}
