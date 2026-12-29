//! What the device tests that put one model on both executors share: the card, the two executors'
//! sessions, the photo inputs and the placement of a one-network model on a TensorRT engine
//! (`trt_rows_fp16_device`, `permodel_timing_device`). Each test crate that includes this uses part of it.
#![expect(
    dead_code,
    reason = "each test crate that includes this module uses part of it"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use frame_engine::engine::native::{Native, NativeConfig, Probes};
use frame_engine::metrics::Metrics;
use frame_engine::models::config::{NativeSettings, PrecisionChoice, RowsPrecisions};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::executor::{ExecutorChoice, ExecutorChoices, ExecutorSessions};
use frame_engine::models::families::{Family, Folder, Sessions};
use frame_engine::models::rows::RowsRun;
use frame_engine::models::trt::device::TrtSessions;
use frame_engine::models::trt::embed::{Rows, Serving};
use frame_engine::models::trt::needed::needed_for;
use gpu_frame::{Context, DeviceBuf, DeviceCap, FramePool, Stream};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{
    CudaDevice, DeviceBackend, DeviceSelection, EvictingGovernor, GpuError, LoadContext,
    MemoryProbe, ModelId, NoSink, PinnedPool, VramBudget, VramProbe, WeightStore,
};

pub const MAX_PHOTOS: usize = 64;

/// Every family set to `tensorrt` by name: these tests hold the TensorRT engines, so a family whose
/// `auto` verdict is `rust` (the OCR networks) is still listed and placed on its engine.
pub fn on_tensorrt() -> ExecutorChoices {
    ExecutorChoices {
        default: ExecutorChoice::TensorRt,
        families: Vec::new(),
    }
}

/// The default settings with every family on TensorRT ([`on_tensorrt`]).
pub fn tensorrt_settings() -> NativeSettings {
    NativeSettings {
        executor: on_tensorrt(),
        ..NativeSettings::default()
    }
}

/// `count` planar `uint8` images in device memory, one after another.
pub struct Batch {
    pub buf: DeviceBuf,
    pub count: usize,
}

/// An input of the TensorRT device tests (`scripts/test/test_inputs.env.example` names each).
pub fn env_path(name: &str) -> PathBuf {
    gpu_parity::inputs::required_path(name, "a path the TensorRT device tests read")
}

pub fn model_name(variable: &str, default: &str) -> String {
    gpu_parity::inputs::optional(variable).unwrap_or_else(|| default.to_owned())
}

/// A planar `uint8` image of `h` x `w` cut from `photo` (RGB, `width` x `height`): the whole photo
/// resized by nearest neighbour, or with `band` a horizontal band of it (`index` of `of`).
pub fn planes(
    photo: &turbojpeg::Image<Vec<u8>>,
    (h, w): (usize, usize),
    band: (usize, usize),
) -> Vec<u8> {
    let (index, of) = band;
    let band_h = (photo.height / of).max(1);
    let top = (index * band_h).min(photo.height - band_h);
    let mut out = vec![0u8; 3 * h * w];
    for y in 0..h {
        let sy = top + y * band_h / h;
        for x in 0..w {
            let sx = x * photo.width / w;
            let at = sy * photo.pitch + sx * 3;
            for c in 0..3 {
                out[c * h * w + y * w + x] = photo.pixels[at + c];
            }
        }
    }
    out
}

pub fn photos() -> Vec<turbojpeg::Image<Vec<u8>>> {
    photos_of("OP_TRT_TEST_PHOTOS")
}

/// The `.jpg` photos of the folder `variable` names, sorted by name, at most [`MAX_PHOTOS`].
pub fn photos_of(variable: &str) -> Vec<turbojpeg::Image<Vec<u8>>> {
    let dir = env_path(variable);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        })
        .collect();
    files.sort();
    files.truncate(MAX_PHOTOS);
    assert!(!files.is_empty(), "{}: no .jpg photos", dir.display());
    files
        .iter()
        .map(|p| {
            let bytes = std::fs::read(p).expect("a photo");
            turbojpeg::decompress(&bytes, turbojpeg::PixelFormat::RGB).expect("a JPEG")
        })
        .collect()
}

/// The card, the two executors' sessions and what a placed model needs to load.
pub struct Rig {
    pub runtime: Arc<NnRuntime>,
    pub dev: Arc<CudaDevice>,
    pub governor: Arc<EvictingGovernor>,
    pub weights: Arc<WeightStore<CudaDevice>>,
    pub rust: Arc<CudaSessions>,
    pub trt: Arc<TrtSessions>,
    pub metrics: Arc<Metrics>,
    pub stream: Arc<Stream>,
    pub pool: FramePool,
    pub root: PathBuf,
}

pub fn rig() -> Rig {
    let metrics = Metrics::new();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the card"),
    );
    let (_, total) = DeviceBackend::mem_info(&*dev).expect("the card's memory");
    let governor = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total,
                headroom_bytes: 1 << 30,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a budget"),
    );
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 1 << 20, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&dev),
        Arc::clone(&governor),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(5),
    ));
    let capability = runtime.gpu().compute_capability();
    let rust = Arc::new(CudaSessions::new(
        Arc::clone(&runtime),
        Precision::Fp32,
        metrics.models.clone(),
    ));
    let lib_dir = gpu_parity::inputs::optional("OP_TRT_LIB_DIR")
        .unwrap_or_else(|| "/opt/nvidia/lib".to_owned());
    let trt = Arc::new(TrtSessions::open(
        (Path::new(&lib_dir), true),
        (
            (capability.major, capability.minor),
            &selected.card().name.clone(),
        ),
        Arc::clone(&rust),
        metrics.models.clone(),
    ));
    let ctx = Context::new(0).expect("a context");
    let stream = Stream::new(&ctx).expect("a stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(1 << 30)).expect("a pool");
    Rig {
        runtime,
        dev,
        governor,
        weights,
        rust,
        trt,
        metrics,
        stream,
        pool,
        root: env_path("OP_TRT_TEST_MODELS"),
    }
}

/// One model placed on TensorRT at the choice `choice`, loaded under the id `id`.
pub struct Placed {
    pub run: Box<dyn RowsRun>,
    pub shapes: Vec<(usize, usize)>,
    pub precision: String,
    pub guarded: bool,
    /// The values of one row of the answer: the class count of a classifier.
    pub channels: usize,
    /// The device bytes the placement leases for its sessions (arena, input, the sessions held).
    pub lease: u64,
}

pub fn place(rig: &Rig, family: Family, name: &str, kind: Rows, choice: PrecisionChoice) -> Placed {
    place_at(rig, family, name, kind, choice, None)
}

/// [`place`] with the sessions of `shapes` made at load instead of the shape each profile of the
/// needed engine is tuned for (the one shape of a fixed profile, the `opt` of a range).
pub fn place_at(
    rig: &Rig,
    family: Family,
    name: &str,
    kind: Rows,
    choice: PrecisionChoice,
    shapes: Option<&[(usize, usize)]>,
) -> Placed {
    let wanted =
        needed_for(&rig.root, name, &tensorrt_settings()).expect("the models' engines are listed");
    let first = wanted.first().expect("the model needs engines");
    let at = Folder {
        dir: first.dir.clone(),
        max_batch: first.max_batch,
    };
    let rows = RowsPrecisions {
        encoder: choice,
        ocr: choice,
    };
    let sessions = ExecutorSessions::new(
        Arc::clone(&rig.rust) as Arc<dyn Sessions<CudaDevice>>,
        Arc::new(Arc::clone(&rig.trt)),
        on_tensorrt(),
        rig.metrics.models.clone(),
    )
    .with_rows_precisions(rows);
    let serving = Serving {
        kind,
        profiles: first.profiles.clone(),
        warm: shapes.map_or_else(
            || first.profiles.iter().map(|p| p.opt).collect(),
            <[_]>::to_vec,
        ),
    };
    let placement = sessions
        .place_rows(family, name, &at, &serving, &rig.governor)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let on = placement
        .trt
        .as_ref()
        .unwrap_or_else(|| panic!("{name} did not land on TensorRT: {}", placement.resolution));
    let id_text = format!("{name}@{choice:?}");
    let id = ModelId::new(&id_text);
    let ctx = LoadContext {
        id: &id,
        weights: &rig.weights,
        device: &rig.dev,
    };
    let run = sessions
        .trt_rows(&ctx, &at, on)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    Placed {
        run,
        shapes: serving.warm,
        precision: on.engine.record.build.precision.clone(),
        guarded: on.guard,
        channels: on.tails.channels(),
        lease: on.lease,
    }
}

/// What the frame pool holds is not read back in these tests: the declared lease is the figure.
struct Declared;

impl MemoryProbe for Declared {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(0)
    }
}

/// The engine's start on card 0 with every family on `tensorrt` (what `engine::gpu_native::open`
/// does, without the settings), its ledger reading the card's free memory through `vram` (the card
/// itself when `None`). Returns the engine and the card.
pub fn native_on_tensorrt(
    cfg: &NativeConfig,
    vram: Option<Arc<dyn VramProbe>>,
) -> Result<(Native<CudaDevice>, Arc<CudaDevice>), String> {
    native_on_tensorrt_at(cfg, vram, Precision::Fp32)
}

/// [`native_on_tensorrt`] with the detector family's precision at `precision`: the engine it takes.
pub fn native_on_tensorrt_at(
    cfg: &NativeConfig,
    vram: Option<Arc<dyn VramProbe>>,
    precision: Precision,
) -> Result<(Native<CudaDevice>, Arc<CudaDevice>), String> {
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
        precision,
        metrics.models.clone(),
    ));
    let lib_dir = gpu_parity::inputs::optional("OP_TRT_LIB_DIR")
        .unwrap_or_else(|| "/opt/nvidia/lib".to_owned());
    let trt = Arc::new(TrtSessions::open(
        (Path::new(&lib_dir), true),
        (
            (capability.major, capability.minor),
            &selected.card().name.clone(),
        ),
        Arc::clone(&rust),
        metrics.models.clone(),
    ));
    let sessions: Arc<dyn Sessions<CudaDevice>> = Arc::new(ExecutorSessions::new(
        rust,
        Arc::new(trt),
        on_tensorrt(),
        metrics.models.clone(),
    ));
    let probes = Probes {
        vram: vram.unwrap_or_else(|| dev.clone()),
        pool: Arc::new(Declared),
    };
    let native = Native::start(Arc::clone(&dev), probes, cfg, sessions, &metrics.models)
        .map_err(|e| e.to_string())?;
    Ok((native, dev))
}
