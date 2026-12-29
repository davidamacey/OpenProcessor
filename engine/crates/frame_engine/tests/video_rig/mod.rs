//! The card side the video device tests share: the photo engine's in-process runtime on card 0, the
//! two resident detectors, and the clip list.
//!
//! Environment (read by the tests that use this module):
//! `OP_VIDEO_TEST_MODELS` (the model repository with `yolo26_small_trt` and `scrfd_10g_bnkps_uint8`),
//! `OP_VIDEO_TEST_CLIPS` (a TSV of path and rotation), `OP_VIDEO_TEST_FP16` (FP16 sessions),
//! `OP_VIDEO_DETECTOR_SHAPES` and `OP_VIDEO_FACE_INPUT` (the arm of plan 06a F1: the detectors'
//! input shapes, read as the service reads them, default the square arm R0),
//! `OP_GATE_SLOTS` (the videos at once the frame pool and the input arena are sized for),
//! `OP_VIDEO_TEST_ACTIVE` (the videos the look-ahead counts as running, default 1: W 4; 2 gives
//! W 2, 4 gives W 1), `OP_GATE_METRICS_OUT` (a file each service run's stage totals are appended
//! to, one JSON line per run).
#![cfg(feature = "gpu-tests")]
#![allow(
    dead_code,
    reason = "each test binary uses its own part of this module"
)]

pub mod coco;
pub mod detections;
pub mod drive;
pub mod gate;
pub mod shown;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use frame_engine::engine::native::{Native, NativeConfig, Probes, default_ocr_shapes};
use frame_engine::front::door::Door;
use frame_engine::front::door::metrics::DoorMetrics;
use frame_engine::metrics::Metrics;
use frame_engine::models::device::CudaSessions;
use frame_engine::repository::ModelRepository;
use frame_engine::video::analyser::AnalyserConfig;
use frame_engine::video::card::CardParts;
use frame_engine::video::metrics::{RunSink, RunTotals, log_sink};
use frame_engine::video::proto::AnalyseRequest;
use frame_engine::video::settings::{DetectorInputs, VideoSettings};
use gpu_frame::{ByteCount, Context, FramePool, InputArena, Lanes};
use gpu_nn::kernels::{Options, open_runtime};
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{CudaDevice, DeviceSelection, GpuError, MemoryProbe};
use gpu_track::profile::Profile;

pub const MIB: u64 = 1 << 20;

struct Declared;

impl MemoryProbe for Declared {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(0)
    }
}

/// The door of an engine on loopback: nobody is asked for a secret.
pub fn open_door() -> Door {
    Door::open(None, &DoorMetrics::default()).expect("no file to read")
}

/// Where the service's runs hand their stage totals: appended as JSON lines to
/// `OP_GATE_METRICS_OUT` when it is set, else the engine's debug log.
pub fn metrics_sink() -> RunSink {
    let Some(path) = gpu_parity::inputs::optional("OP_GATE_METRICS_OUT") else {
        return log_sink();
    };
    let file = std::sync::Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .expect("OP_GATE_METRICS_OUT"),
    );
    Arc::new(move |totals: &RunTotals| {
        let line = serde_json::to_string(totals).expect("totals as JSON");
        let mut file = file.lock().expect("the metrics file");
        writeln!(file, "{line}").expect("write the totals");
    })
}

/// The videos the look-ahead counts as running (`OP_VIDEO_TEST_ACTIVE`, default 1).
pub fn active_videos() -> u32 {
    gpu_parity::inputs::optional("OP_VIDEO_TEST_ACTIVE")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
}

pub fn models_dir() -> PathBuf {
    PathBuf::from(gpu_parity::inputs::required(
        "OP_VIDEO_TEST_MODELS",
        "the model repository with yolo26_small_trt and scrfd_10g_bnkps_uint8",
    ))
}

pub fn clips() -> Vec<(PathBuf, i32)> {
    let list = std::fs::read_to_string(gpu_parity::inputs::required(
        "OP_VIDEO_TEST_CLIPS",
        "a TSV of clip path and rotation",
    ))
    .expect("the clip list");
    list.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut f = l.split('\t');
            let path = PathBuf::from(f.next().expect("a path"));
            let rotation = f.next().and_then(|r| r.parse().ok()).unwrap_or(0);
            (path, rotation)
        })
        .collect()
}

/// The photo engine's in-process runtime on the card, and the resources the service borrows.
pub struct Rig {
    pub native: Native<CudaDevice>,
    pub parts: CardParts<frame_engine::models::InProcess<CudaDevice>>,
}

/// Input arena bytes per slot: one detector input in flight per video (a slot's model calls are
/// one at a time), `3 x 640 x 640` bytes, with room for a larger square input.
const ARENA_PER_SLOT: usize = 4 << 20;

/// Frame pool bytes per slot: the shown frame (25 MiB for 4K RGB), the resample scratch and the
/// weight sets of one video, with room to spare.
const POOL_PER_SLOT: u64 = 128 * MIB;

/// The rig of `OP_GATE_SLOTS` videos (one when unset): the input arena holds what that many
/// videos have in flight, not the photo engine's default.
pub fn rig(models: &Path) -> Rig {
    let slots = gpu_parity::inputs::optional("OP_GATE_SLOTS")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    rig_for(models, slots)
}

/// The rig for `slots` videos at once.
pub fn rig_for(models: &Path, slots: usize) -> Rig {
    let metrics = Metrics::new();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = Arc::new(CudaDevice::open(&selected).expect("the card"));
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("kernel runtime"));
    let precision = if gpu_parity::inputs::optional("OP_VIDEO_TEST_FP16").is_some() {
        Precision::Fp16
    } else {
        Precision::Fp32
    };
    let sessions = Arc::new(CudaSessions::new(
        runtime,
        precision,
        metrics.models.clone(),
    ));
    let cfg = NativeConfig {
        pool_bytes: (slots as u64 * POOL_PER_SLOT).max(512 * MIB),
        reserve_bytes: 1024 * MIB,
        model_dir: models.to_path_buf(),
        call_timeout: Duration::from_secs(30),
        ocr_shapes: default_ocr_shapes(),
        preload: Vec::new(),
        rect_shapes: inputs_from_env().rect_shapes(),
    };
    let probes = Probes {
        vram: dev.clone(),
        pool: Arc::new(Declared),
    };
    let native = Native::start(dev, probes, &cfg, sessions, &metrics.models).expect("native start");
    let ctx = Context::new(0).expect("context");
    let frames = FramePool::new(&ctx, Arc::clone(&native.frame_pool.cap)).expect("pool");
    let lanes = Lanes::new(
        &frames,
        &Arc::new(ByteCount::default()),
        &Arc::new(ByteCount::default()),
        1,
        None,
    )
    .expect("nvJPEG");
    let parts = CardParts {
        encoders: lanes.encoders(),
        region: InputArena::new(&ctx, slots * ARENA_PER_SLOT).expect("arena"),
        frames,
        ctx,
        calls: Arc::clone(&native.process),
    };
    // the lanes' nvJPEG state lives as long as the encoders it made
    std::mem::forget(lanes);
    Rig { native, parts }
}

/// A request that states the default tasks: the object detector `video` names, run on every
/// video, the way the Python client states them to an engine of `tasks_version` 2.
pub fn default_tasks(video: &VideoSettings) -> AnalyseRequest {
    AnalyseRequest {
        tasks_version: frame_engine::video::service::TASKS_VERSION,
        run_objects: true,
        object_model: video.object_model.clone(),
        ..AnalyseRequest::default()
    }
}

pub fn load_models(rt: &tokio::runtime::Runtime, rig: &Rig, settings: &VideoSettings) {
    for name in [&settings.object_model, &settings.face_model] {
        rt.block_on(rig.native.repository.load(name))
            .unwrap_or_else(|e| panic!("loading {name}: {e}"));
    }
}

/// The detectors' input shapes the run is for: `OP_VIDEO_DETECTOR_SHAPES` and `OP_VIDEO_FACE_INPUT`
/// as the service reads them, so one arm of plan 06a F1 sets the rig's models and the analyser alike.
pub fn inputs_from_env() -> DetectorInputs {
    VideoSettings::read(&|name| match name {
        "OP_VIDEO_DETECTOR_SHAPES" | "OP_VIDEO_FACE_INPUT" | "OP_VIDEO_TRACKER_PROFILE" => {
            gpu_parity::inputs::optional(name)
        }
        _ => None,
    })
    .expect("OP_VIDEO_DETECTOR_SHAPES and OP_VIDEO_FACE_INPUT")
    .inputs
}

pub fn settings(clips_root: &Path) -> VideoSettings {
    settings_with(clips_root, None)
}

/// The settings with `OP_VIDEO_ENGINE_SLOTS` set when `slots` is given, and no slot held for fresh videos
/// (the batch CLI of the C++ engine, the comparison, hands every slot to the backlog).
pub fn settings_with(clips_root: &Path, slots: Option<u32>) -> VideoSettings {
    let root = clips_root.to_string_lossy().into_owned();
    let slots = slots.map(|s| s.to_string());
    VideoSettings::read(&|name| match name {
        "OP_VIDEO_DETECTOR_SHAPES" | "OP_VIDEO_FACE_INPUT" | "OP_VIDEO_TRACKER_PROFILE" => {
            gpu_parity::inputs::optional(name)
        }
        "OP_VIDEO_MEDIA_ROOTS" => Some(root.clone()),
        "OP_VIDEO_ENGINE_SLOTS" => slots.clone(),
        "OP_VIDEO_ENGINE_FRESH_SLOTS" => slots.as_ref().map(|_| "0".to_owned()),
        _ => None,
    })
    .expect("settings")
}

/// The folder of the profiles the engine image ships, in the checkout.
pub fn shipped_profiles() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("configs/tracker")
}

/// `key: value` of a tracker file with the value replaced, the line's comment kept.
fn with_key(text: &str, key: &str, value: &str) -> String {
    let prefix = format!("  {key}:");
    let line = text
        .lines()
        .find(|l| l.starts_with(&prefix))
        .unwrap_or_else(|| panic!("OP_GATE_ARM: {key} is not a key of the shipped group file"));
    let comment = line
        .find('#')
        .map_or(String::new(), |at| format!("    {}", &line[at..]));
    text.replace(line, &format!("{prefix} {value}{comment}"))
}

/// `OP_GATE_ARM`, comma separated `key=value` settings applied over the product's, for one arm of a
/// face-recall run (plan 05 section 3.5): `early` and `probation` (`earlyTerminationAge`,
/// `probationAge`), `min_conf`, `new_iou`, `shadow` (`minTrackerConfidence`,
/// `minIouDiff4NewTarget`, `maxShadowTrackingAge`), `face_score` (the face detector's threshold),
/// `rules` (`adopted` or `previous`: the profile's tracking rules, which hold the skipped-frame age
/// and the recovery stage), `face_interval` (frames the face detector skips), `interval` (frames
/// both detectors skip, plan 05 VS8), `tracker` (`sort` turns the visual tracker off, VS9) and
/// `level` (`featureImgSizeLevel`). The arm's tracker file is the shipped default group's with the
/// keys changed, in one default group.
pub fn apply_arm(config: &mut AnalyserConfig) {
    let Some(arm) = gpu_parity::inputs::optional("OP_GATE_ARM") else {
        return;
    };
    let shipped = shipped_profiles();
    let mut file = "default_group.yml";
    let mut rules = "adopted";
    let mut keys: Vec<(&str, String)> = Vec::new();
    for setting in arm.split(',').filter(|s| !s.is_empty()) {
        let (key, value) = setting.split_once('=').expect("key=value");
        match key {
            "early" => keys.push(("earlyTerminationAge", value.to_owned())),
            "probation" => keys.push(("probationAge", value.to_owned())),
            "min_conf" => keys.push(("minTrackerConfidence", value.to_owned())),
            "new_iou" => keys.push(("minIouDiff4NewTarget", value.to_owned())),
            "shadow" => keys.push(("maxShadowTrackingAge", value.to_owned())),
            "level" => keys.push(("featureImgSizeLevel", value.to_owned())),
            "rules" => {
                assert!(
                    matches!(value, "adopted" | "previous"),
                    "OP_GATE_ARM: rules"
                );
                rules = if value == "adopted" {
                    "adopted"
                } else {
                    "previous"
                };
            }
            "tracker" => {
                assert_eq!(value, "sort", "OP_GATE_ARM: tracker=sort");
                file = "sort_group.yml";
            }
            "face_interval" => config.faces_interval = value.parse().expect("u32"),
            "face_score" => config.faces.spec.score_min = value.parse().expect("f64"),
            "interval" => {
                config.interval = value.parse().expect("u32");
                config.faces_interval = config.interval;
            }
            other => panic!("OP_GATE_ARM: unknown key {other}"),
        }
    }
    let mut text = std::fs::read_to_string(shipped.join(file)).expect("the shipped group file");
    for (key, value) in &keys {
        text = with_key(&text, key, value);
    }
    let dir = std::env::temp_dir().join(format!("op-gate-arm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder for the arm");
    std::fs::write(dir.join("group.yml"), text).expect("the arm's group file");
    let profile = format!(
        "[[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"group.yml\"\nrules = \"{rules}\"\n"
    );
    config.profile = Arc::new(Profile::parse(&profile, &dir).expect("the arm's profile"));
    std::fs::remove_dir_all(&dir).expect("remove the arm's folder");
    println!("arm settings: {arm}");
}
