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
//! - **The FP32 rerun.** An FP16 detector's FP32 engine is found and opened on the first flagged
//!   image, at a batch of one, with a lease of its own; a refused lease fails that batch with
//!   `Fault::OutOfMemory`, never an answer from infinities.
//!
//! Nothing here runs without a card; the device legs (an engine built on the card, enqueue captured
//! and replayed, rows equal to ONNX Runtime and to the `rust` executor) are the wave's (plan 09
//! section 9.2).

use std::path::Path;
use std::sync::Arc;

use gpu_nn::net::cuda::{TrunkLoad, TrunkSession, TrunkWeights};
use gpu_nn::shape::SuppressParams;
use gpu_runtime::{
    CudaDevice, DeviceBackend, EvictingGovernor, Fault, GpuError, Lease, LoadContext, LoadError,
    ModelId,
};

use crate::models::executor::{PlacedTails, TrtPlacement};
use gpu_trt::{Allocator, DeviceBlock, DeviceMemory, Engine, Library, Logger, Runtime, TrtVersion};
use sha2::{Digest, Sha256};

use super::detect::{DetectorTails, OpenRerun, Rerun, RerunCounts, Reruns, TrtDetect, TrunkRun};
use super::embed::{TrtRows, TrtRowsPlacement};
use super::engine_dir::{CurrentEngine, Expected, verdict};
use super::faces::{FaceTails, TrtFaces};
use super::trunk::{LeasedTails, TrtTrunk, TrunkTails};
use super::{TRT_CUDA, TrtHost, TrtSide};
use crate::models::device::CudaSessions;
use crate::models::families::Folder;
use crate::models::metrics::{ByModel, ModelMetrics};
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
        let runtime = Runtime::new(library, allocator, Logger::tracing(id.clone()))?;
        let deserialized = Engine::deserialize(&runtime, &plan)?;
        let trunk = TrtTrunk::new(deserialized, &engine.record, tails.hw(), tails.roles())
            .map_err(|e| LoadError::Failed(e.to_string()))?;
        let session_runtime = self.cuda.session_runtime()?;
        TrunkSession::load(
            &session_runtime,
            Box::new(trunk),
            TrunkLoad {
                shapes: tails.specs(),
                max_batch,
                guard,
                weights: TrunkWeights {
                    buffers: &[],
                    keep: Box::new(()),
                },
                sink,
            },
        )
        .map_err(|e| LoadError::Failed(e.to_string()))
    }
}

/// A rerun session and the lease of its arena, released with it.
struct Leased {
    session: TrunkSession,
    _lease: Lease,
}

impl TrunkRun for Leased {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
    ) -> Result<gpu_nn::net::cuda::TrunkRead, Fault> {
        TrunkRun::run(&mut self.session, shape, batch, parts)
    }

    fn run_best(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
        columns: usize,
    ) -> Result<gpu_nn::net::cuda::BestRead, Fault> {
        TrunkRun::run_best(&mut self.session, shape, batch, parts, columns)
    }

    fn set_suppression(&mut self, rows: Vec<SuppressParams>) -> Result<(), Fault> {
        TrunkRun::set_suppression(&mut self.session, rows)
    }

    fn suppression_defaults(&self) -> Option<SuppressParams> {
        TrunkRun::suppression_defaults(&self.session)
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

/// A refused lease or allocation of the rerun is the batch's out-of-memory; anything else fails it.
fn rerun_fault(error: LoadError) -> Fault {
    match error {
        LoadError::Vram(_) | LoadError::Weights(_) => Fault::OutOfMemory,
        other => Fault::Failed(format!("the FP32 rerun engine: {other}")),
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
        let (primary, reruns) =
            TrtSessions::primary_and_reruns(self, ctx, at, placement.parts(&placement.tails))?;
        Ok(Box::new(TrtDetect::new(
            Box::new(primary),
            reruns,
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
        let (primary, reruns) =
            TrtSessions::primary_and_reruns(self, ctx, at, placement.parts(&placement.tails))?;
        Ok(Box::new(TrtFaces::new(
            Box::new(primary),
            reruns,
            FaceTails::clone(tails),
        )))
    }

    fn rows(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        placement: &TrtRowsPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let parts = SessionParts {
            engine: &placement.engine,
            tails: &placement.tails,
            governor: &placement.governor,
            rerun: &placement.rerun,
        };
        let (primary, reruns) = TrtSessions::primary_and_reruns(self, ctx, at, parts)?;
        Ok(Box::new(TrtRows::new(
            Box::new(primary),
            reruns,
            &placement.tails,
        )))
    }
}

/// What a model's primary session and its rerun path are made from: the engine, the tails, the
/// card's ledger and, for an FP16 engine, what its FP32 engine must be.
struct SessionParts<'a, T> {
    engine: &'a CurrentEngine,
    tails: &'a T,
    governor: &'a Arc<EvictingGovernor>,
    rerun: &'a Option<Expected>,
}

impl TrtPlacement {
    fn parts<'a, T>(&'a self, tails: &'a T) -> SessionParts<'a, T> {
        SessionParts {
            engine: &self.engine,
            tails,
            governor: &self.governor,
            rerun: &self.rerun,
        }
    }
}

impl TrtSessions {
    /// The session of `parts`' engine and, for an FP16 engine, the path to its FP32 engine
    /// (opened on the first flagged image, at a batch of one, with a lease of its own).
    fn primary_and_reruns<T: LeasedTails>(
        this: &Arc<Self>,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        parts: SessionParts<'_, T>,
    ) -> Result<(TrunkSession, Reruns), LoadError> {
        let SessionParts {
            engine,
            tails,
            governor,
            rerun,
        } = parts;
        let sink = Arc::clone(ctx.weights.sink());
        let parts = (ctx.id, ctx.device, Arc::clone(&sink));
        let guard = rerun.is_some();
        let primary = this.session(parts, governor, engine, tails, (at.max_batch, guard))?;
        let by = ByModel {
            model: ctx.id.as_str().to_owned(),
        };
        let counts = RerunCounts {
            batches: this.metrics.fp16_fallbacks.get_or_create(&by).clone(),
            images: this.metrics.fp16_reruns.get_or_create(&by).clone(),
        };
        let rerun = rerun.clone().map(|expected| {
            let (me, id, device) = (Arc::clone(this), ctx.id.clone(), Arc::clone(ctx.device));
            let governor = Arc::clone(governor);
            let (dir, tails) = (at.dir.clone(), tails.clone());
            let open: OpenRerun = Box::new(move || {
                let fp32 = verdict(&dir.join(super::engine_dir::TRT_DIR), &expected)
                    .map_err(|r| Fault::Failed(format!("no FP32 engine to rerun on: {r}")))?;
                let bytes = tails.lease(&fp32.record, 1, false).map_err(Fault::Failed)?;
                let lease = governor
                    .lease_workspace(&id, bytes)
                    .map_err(|_| Fault::OutOfMemory)?;
                let session = me
                    .session(
                        (&id, &device, Arc::clone(&sink)),
                        &governor,
                        &fp32,
                        &tails,
                        (1, false),
                    )
                    .map_err(rerun_fault)?;
                tracing::warn!(model = %id, "an FP16 image overflowed: its FP32 engine is loaded");
                Ok(Box::new(Leased {
                    session,
                    _lease: lease,
                }) as Box<dyn TrunkRun>)
            });
            Rerun::new(open)
        });
        Ok((primary, Reruns::new(rerun, counts)))
    }
}
