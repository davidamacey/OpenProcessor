//! What the device tests of a converted YOLO model share (`yolo_tasks_device`,
//! `classify_crops_device`): the card's side over the native repository, and a repository that
//! holds a classifier.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use frame_engine::engine::native::{Native, NativeConfig, Probes, default_ocr_shapes};
use frame_engine::engine::{Gpu, GpuConfig};
use frame_engine::metrics::Metrics;
use frame_engine::models::device::CudaSessions;
use frame_engine::repository::NativeRepository;
use gpu_frame::{Context, FramePool, InputArena};
use gpu_nn::kernels::{Options, open_runtime};
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{CudaDevice, DeviceSelection, GpuError, MemoryProbe};
use yolors::manifest::Manifest;

const MIB: u64 = 1 << 20;

struct Declared;

impl MemoryProbe for Declared {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(0)
    }
}

/// The card's side of the engine over the repository at `root`.
pub struct Card {
    pub gpu: Gpu,
    pub repository: NativeRepository<CudaDevice>,
    pub metrics: Arc<Metrics>,
}

/// Card 0 with its sessions built at `precision`, as `GpuPipeline` starts them.
pub fn card(root: &Path, precision: Precision) -> Card {
    let metrics = Metrics::new();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = Arc::new(CudaDevice::open(&selected).expect("the card"));
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("kernel runtime"));
    let sessions = Arc::new(CudaSessions::new(
        runtime,
        precision,
        metrics.models.clone(),
    ));
    let cfg = NativeConfig {
        pool_bytes: 256 * MIB,
        reserve_bytes: 1024 * MIB,
        model_dir: root.to_path_buf(),
        call_timeout: Duration::from_secs(60),
        ocr_shapes: default_ocr_shapes(),
        preload: Vec::new(),
        // as with video served: a classifier still has its one shape
        rect_shapes: true,
    };
    let probes = Probes {
        vram: dev.clone(),
        pool: Arc::new(Declared),
    };
    let native = Native::start(dev, probes, &cfg, sessions, &metrics.models).expect("native start");
    let ctx = Context::new(0).expect("context");
    let frames = FramePool::new(&ctx, Arc::clone(&native.frame_pool.cap)).expect("pool");
    let arena = InputArena::new(&ctx, 16 << 20).expect("arena");
    let card = GpuConfig {
        lanes: 1,
        launch_threads: 1,
        finish_threads: 1,
        jpeg_quality: 90,
        crop_max_side: 0,
        stage_sync: false,
    };
    let calls = Arc::clone(&native.process);
    let gpu = Gpu::start(&ctx, frames, arena, &card, calls).expect("the card side");
    Card {
        gpu,
        repository: native.repository,
        metrics,
    }
}

/// A repository holding the model of `source` as `name`, with the serving config an upload of a
/// classifier of `classes` classes at `(h, w)` has.
pub fn classifier_repository(
    name: &str,
    source: &Path,
    manifest: &Manifest,
    ((h, w), classes): ((usize, usize), usize),
) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("a repository");
    let version = root.path().join(name).join("1");
    std::fs::create_dir_all(&version).expect("a version");
    for file in ["model.json", manifest.file.name.as_str()] {
        std::fs::copy(source.join(file), version.join(file)).expect("a model file");
    }
    let config = format!(
        "name: \"{name}\"\nplatform: \"op_native\"\nmax_batch_size: 4\n\
         input [ {{ name: \"images\" data_type: TYPE_UINT8 dims: [ 3, {h}, {w} ] }} ]\n\
         output [ {{ name: \"output0\" data_type: TYPE_FP32 dims: [ {classes} ] }} ]\n\
         dynamic_batching {{ preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }}\n\
         instance_group [ {{ count: 1 kind: KIND_GPU }} ]\n"
    );
    std::fs::write(root.path().join(name).join("config.pbtxt"), config).expect("the config");
    root
}
