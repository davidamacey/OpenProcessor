//! The card side of the in-process runtime: open the card, the kernel runtime and the device
//! sessions, and start [`Native`] on them (card P2.4). Nothing here runs without a card; the
//! order and the refusals of the start are tested on a fake one in [`super::native`].

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{Options, open_runtime};
use gpu_nn::net::tune::{TableCard, TuneTable};
use gpu_runtime::{CudaDevice, DeviceSelection, GpuError, GpuIdentity, MemoryProbe};

use super::native::{Native, NativeConfig, Probes, default_ocr_shapes};
use super::sidecar_lease::SideCar;
use crate::metrics::Metrics;
use crate::models::device::CudaSessions;
use crate::models::executor::ExecutorSessions;
use crate::models::trt::TrtSide;
use crate::models::trt::device::TrtSessions;
use crate::settings::Settings;

const MIB: u64 = 1 << 20;

/// What the frame pool holds is not read back from the card yet: the NVML per-process check of
/// the ledger is the GPU tier's (card P5.1), so the declared lease is the figure.
struct Declared;

impl MemoryProbe for Declared {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(0)
    }
}

/// Start the in-process runtime on device 0: every family on the executor its settings choose
/// (plan 09 section 3.1), the frame pool of `s.pool_mib` leased from the card's ledger.
/// `libnvinfer.so.11` is opened only when some family may run on TensorRT. `beside` holds card memory
/// next to the engine ([`Native::start_beside`]).
///
/// # Errors
///
/// The text naming what could not start: the card, the kernel runtime, a family set to `tensorrt`
/// with no TensorRT library, a pool that does not fit the ledger, the repository.
pub fn open(
    s: &Settings,
    metrics: &Metrics,
    beside: Option<Arc<dyn SideCar>>,
) -> Result<Native<CudaDevice>, String> {
    let model_dir = s
        .native
        .model_dir
        .clone()
        .ok_or("OP_FRAME_ENGINE_MODEL_DIR is not set")?;
    let selected = DeviceSelection::new(0)
        .resolve_system()
        .map_err(|e| format!("card 0: {e}"))?;
    match GpuIdentity::of_system(&selected.card().uuid) {
        Ok(card) => metrics.set_card(&card),
        Err(why) => tracing::warn!("the card is not reported on /metrics: {why}"),
    }
    // The first runtime: the weight store shares its context (`CudaDevice::open_on`), and the
    // sessions open a runtime of their own each (`CudaSessions::session_runtime`), so a graph
    // capture pauses cudarc's event tracking on that session's context only.
    let runtime = Arc::new(
        open_runtime(0, Options::default()).map_err(|e| format!("the kernel runtime: {e}"))?,
    );
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone())
            .map_err(|e| format!("card 0: {e}"))?,
    );
    let capability = runtime.gpu().compute_capability();
    let precision = s
        .native
        .yolo_precision
        .resolve((capability.major, capability.minor), "the YOLO detectors");
    let card_name = selected.card().name.clone();
    let tiles = match &s.native.tile_table {
        Some(file) => file.for_card(&TableCard::of(&runtime))?,
        None => TuneTable::new(),
    };
    let rust = Arc::new(
        CudaSessions::new(runtime, precision, metrics.models.clone())
            .with_tiles(tiles)
            .with_faces_precision(s.native.faces_precision)
            .with_pe_precision(s.native.pe_precision)
            .with_rows_precisions(s.native.rows_precisions()),
    );
    let choices = s.native.executor.clone();
    let trt = Arc::new(TrtSessions::open(
        (&s.native.trt_lib_dir, choices.may_use_tensorrt()),
        ((capability.major, capability.minor), &card_name),
        Arc::clone(&rust),
        metrics.models.clone(),
    ));
    if let (Some(family), Err(why)) = (choices.requires_tensorrt(), trt.host()) {
        return Err(format!(
            "the {} family is set to tensorrt, but TensorRT cannot run: {why}",
            family.name()
        ));
    }
    let sessions = Arc::new(
        ExecutorSessions::new(rust, Arc::new(trt), choices, metrics.models.clone())
            .with_rows_precisions(s.native.rows_precisions())
            .with_card((capability.major, capability.minor)),
    );
    let cfg = NativeConfig {
        pool_bytes: u64::from(s.pool_mib) * MIB,
        reserve_bytes: u64::from(s.native.vram_reserve_mib) * MIB,
        model_dir,
        call_timeout: Duration::from_secs_f64(s.call_timeout_seconds),
        ocr_shapes: default_ocr_shapes(),
        preload: s.native.preload.clone(),
        rect_shapes: s.video.inputs.rect_shapes(),
    };
    let probes = Probes {
        vram: dev.clone(),
        pool: Arc::new(Declared),
    };
    let beside = beside.map(|holder| (holder, selected.card().uuid.as_str()));
    Native::start_beside(dev, probes, &cfg, sessions, &metrics.models, beside)
        .map_err(|e| e.to_string())
}
