//! The card side of the in-process runtime: open the card, the kernel runtime and the device
//! sessions, and start [`Native`] on them (card P2.4). Nothing here runs without a card; the
//! order and the refusals of the start are tested on a fake one in [`super::native`].

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{CudaDevice, DeviceSelection, GpuError, MemoryProbe};

use super::native::{Native, NativeConfig, Probes, default_ocr_shapes};
use crate::metrics::Metrics;
use crate::models::device::CudaSessions;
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

/// Start the in-process runtime on device 0: every family, the frame pool of `s.pool_mib` leased
/// from the card's ledger.
///
/// # Errors
///
/// The text naming what could not start: the card, the kernel runtime, a pool that does not fit
/// the ledger, the repository.
pub fn open(s: &Settings, metrics: &Metrics) -> Result<Native<CudaDevice>, String> {
    let model_dir = s
        .native
        .model_dir
        .clone()
        .ok_or("OP_FRAME_ENGINE_MODEL_DIR is not set")?;
    let selected = DeviceSelection::new(0)
        .resolve_system()
        .map_err(|e| format!("card 0: {e}"))?;
    // The first runtime: the weight store shares its context (`CudaDevice::open_on`), and the
    // sessions open a runtime of their own each (`CudaSessions::session_runtime`), so a graph
    // capture pauses cudarc's event tracking on that session's context only.
    let runtime = Arc::new(
        NnRuntime::open(0, Options::default()).map_err(|e| format!("the kernel runtime: {e}"))?,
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
    let sessions = Arc::new(
        CudaSessions::new(runtime, precision, metrics.models.clone())
            .with_faces_precision(s.native.faces_precision),
    );
    let cfg = NativeConfig {
        pool_bytes: u64::from(s.pool_mib) * MIB,
        reserve_bytes: u64::from(s.native.vram_reserve_mib) * MIB,
        model_dir,
        call_timeout: Duration::from_secs_f64(s.call_timeout_seconds),
        ocr_shapes: default_ocr_shapes(),
        preload: s.native.preload.clone(),
    };
    let probes = Probes {
        vram: dev.clone(),
        pool: Arc::new(Declared),
    };
    Native::start(dev, probes, &cfg, sessions, &metrics.models).map_err(|e| e.to_string())
}
