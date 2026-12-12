//! A model set to `tensorrt` preloads on the card through the engine's own start (`Native::start`):
//! the contexts' scratch is placed where `IExecutionContext::setDeviceMemoryV2` accepts it. Every
//! test is `#[ignore]`d: it needs a card, `libnvinfer.so.11` and a repository whose model has its
//! engine built (the installer's `engines_build` step).
//!
//! The first bring-up on the card (the `op-cmp` stack) crash-looped here: the arena lease put each
//! context's scratch on a multiple of 256, which `setTensorAddress` asks, and TensorRT 11.5 refused
//! it ("memory % requiredAlignment == 0": `setDeviceMemoryV2` asks for the card's CUDA memory
//! alignment property, 512 bytes). A fresh allocation is always aligned, so no test that gave a
//! context its own allocation could see it; this one places contexts at the offsets the layout
//! chooses, in one shared arena.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 \
//! OP_TRT_TEST_MODELS=<repository> OP_TRT_LIB_DIR=<folder of libnvinfer.so.11> \
//!   cargo test --release -p frame_engine --features gpu-tests --test trt_preload_device -- \
//!   --ignored --nocapture
//! ```
//!
//! `OP_TRT_TEST_DETECTOR` names another detector (default `yolov11_small_trt_end2end`).
#![cfg(feature = "gpu-tests")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use frame_engine::engine::native::{Native, NativeConfig, Probes, default_ocr_shapes};
use frame_engine::metrics::Metrics;
use frame_engine::models::device::CudaSessions;
use frame_engine::models::executor::{ExecutorChoice, ExecutorChoices, ExecutorSessions};
use frame_engine::models::families::Sessions;
use frame_engine::models::trt::device::TrtSessions;
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{CudaDevice, DeviceSelection, GpuError, MemoryProbe};

struct Declared;

impl MemoryProbe for Declared {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(0)
    }
}

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set")))
}

/// The engine's start on card 0 with every family on `tensorrt`, `model` preloaded: what
/// `engine::gpu_native::open` does, without the settings.
fn start(model: &str) -> Result<(), String> {
    let metrics = Metrics::new();
    let selected = DeviceSelection::new(0)
        .resolve_system()
        .map_err(|e| e.to_string())?;
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).map_err(|e| e.to_string())?);
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone())
            .map_err(|e| e.to_string())?,
    );
    let capability = runtime.gpu().compute_capability();
    let rust = Arc::new(CudaSessions::new(
        Arc::clone(&runtime),
        Precision::Fp32,
        metrics.models.clone(),
    ));
    let lib_dir = std::env::var("OP_TRT_LIB_DIR").unwrap_or_else(|_| "/opt/nvidia/lib".to_owned());
    let trt = Arc::new(TrtSessions::open(
        (Path::new(&lib_dir), true),
        (
            (capability.major, capability.minor),
            &selected.card().name.clone(),
        ),
        Arc::clone(&rust),
        metrics.models.clone(),
    ));
    let choices = ExecutorChoices {
        default: ExecutorChoice::TensorRt,
        families: Vec::new(),
    };
    let sessions: Arc<dyn Sessions<CudaDevice>> = Arc::new(ExecutorSessions::new(
        rust,
        Arc::new(trt),
        choices,
        metrics.models.clone(),
    ));
    let cfg = NativeConfig {
        pool_bytes: 256 << 20,
        reserve_bytes: 1 << 30,
        model_dir: env_path("OP_TRT_TEST_MODELS"),
        call_timeout: Duration::from_secs(30),
        ocr_shapes: default_ocr_shapes(),
        preload: vec![model.to_owned()],
        rect_shapes: false,
    };
    let probes = Probes {
        vram: dev.clone(),
        pool: Arc::new(Declared),
    };
    let native =
        Native::start(dev, probes, &cfg, sessions, &metrics.models).map_err(|e| e.to_string())?;
    // The engine's own close: every model's thread ends, and with it the TensorRT engine and
    // contexts it owns, before the process does. A repository dropped instead leaves those threads
    // destroying TensorRT objects while the process exits, which crashed in libnvinfer in about one
    // run in six (SIGSEGV after the test had passed).
    let failed = native.repository.unload_all();
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!("the models did not unload: {failed:?}"))
    }
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn a_detector_set_to_tensorrt_preloads_with_its_scratch_placed_where_tensorrt_accepts_it() {
    let model = std::env::var("OP_TRT_TEST_DETECTOR")
        .unwrap_or_else(|_| "yolov11_small_trt_end2end".to_owned());
    if let Err(why) = start(&model) {
        panic!("{model} did not preload on TensorRT: {why}");
    }
}
