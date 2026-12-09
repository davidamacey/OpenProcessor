//! The video analysis on a card: real NVDEC, the resident detectors of the photo path, the tracker
//! and nvJPEG, over a clip.
//!
//! Needs a card, a model repository and clips, so every test is `#[ignore]`d and a wave runs them:
//!
//! ```text
//! OP_VIDEO_TEST_MODELS=<repository> OP_VIDEO_TEST_CLIPS=<tsv of path and rotation> \
//! [OP_VIDEO_TEST_OUT=<jsonl>] CUDA_VISIBLE_DEVICES=2 \
//!   cargo test -p frame_engine --features gpu-tests --test video_analyse_device -- --ignored --nocapture
//! ```
//!
//! The repository holds `yolo26_small_trt` and `scrfd_10g_bnkps_uint8` (each with its
//! `config.pbtxt` and a numbered folder with `model.json` and `model.safetensors`). The per-frame
//! lines go to `OP_VIDEO_TEST_OUT` for comparison with a tracker capture, and the first still of
//! each clip to the folder `OP_VIDEO_TEST_STILLS` when it is set; `OP_VIDEO_TEST_MAX_PACKETS` ends
//! each clip early.
#![cfg(feature = "gpu-tests")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use frame_engine::engine::native::{Native, NativeConfig, Probes, default_ocr_shapes};
use frame_engine::metrics::Metrics;
use frame_engine::models::device::CudaSessions;
use frame_engine::models::families::Family;
use frame_engine::repository::ModelRepository;
use frame_engine::video::analyser::{AnalyserConfig, VideoAnalyser};
use frame_engine::video::card::{Card, CardParts, GpuPixels};
use frame_engine::video::device::{FileSources, NvdecDecoders};
use frame_engine::video::proto::video_engine_client::VideoEngineClient;
use frame_engine::video::proto::{AnalyseRequest, StatusRequest, analyse_event};
use frame_engine::video::sampling::{FrameSize, frame_geometry};
use frame_engine::video::service::{Analyser, Decoders, Sources};
use frame_engine::video::settings::VideoSettings;
use frame_engine::video::wiring::{Resources, analyser_config, start};
use gpu_frame::{ByteCount, Context, FramePool, Lanes, Region};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{CudaDevice, DeviceSelection, GpuError, MemoryProbe};
use gpu_track::config::VisualTrackerType;
use gpu_track::dcf::device::DcfKernels;
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, FrameSink, NvdecFactory};
use tokio::net::TcpListener;
use yolors::plan::Precision;

const MIB: u64 = 1 << 20;

struct Declared;

impl MemoryProbe for Declared {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(0)
    }
}

fn models_dir() -> PathBuf {
    PathBuf::from(std::env::var("OP_VIDEO_TEST_MODELS").expect("OP_VIDEO_TEST_MODELS"))
}

fn clips() -> Vec<(PathBuf, i32)> {
    let list =
        std::fs::read_to_string(std::env::var("OP_VIDEO_TEST_CLIPS").expect("OP_VIDEO_TEST_CLIPS"))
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
struct Rig {
    native: Native<CudaDevice>,
    parts: CardParts,
}

fn rig(models: &Path) -> Rig {
    let metrics = Metrics::new();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = Arc::new(CudaDevice::open(&selected).expect("the card"));
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("kernel runtime"));
    let precision = if std::env::var("OP_VIDEO_TEST_FP16").is_ok() {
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
        pool_bytes: 2048 * MIB,
        reserve_bytes: 1024 * MIB,
        model_dir: models.to_path_buf(),
        families: vec![Family::Yolo, Family::Faces],
        call_timeout: Duration::from_secs(30),
        ocr_shapes: default_ocr_shapes(),
        preload: Vec::new(),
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
        region: Region::local(&ctx, 256 * MIB as usize).expect("region"),
        frames,
        ctx,
        body: false,
    };
    // the lanes' nvJPEG state lives as long as the encoders it made
    std::mem::forget(lanes);
    Rig { native, parts }
}

fn load_models(rt: &tokio::runtime::Runtime, rig: &Rig, settings: &VideoSettings) {
    for name in [&settings.object_model, &settings.face_model] {
        rt.block_on(rig.native.repository.load(name))
            .unwrap_or_else(|e| panic!("loading {name}: {e}"));
    }
}

fn settings(clips_root: &Path) -> VideoSettings {
    let root = clips_root.to_string_lossy().into_owned();
    VideoSettings::read(&|name| (name == "OP_VIDEO_MEDIA_ROOTS").then(|| root.clone()))
        .expect("settings")
}

/// Records one line per frame: what the analyser made of it.
struct Recorder<'a> {
    analyser: Box<dyn Analyser + 'a>,
    container: FrameSize,
    rotation: i32,
    labels: &'a [String],
    lines: Vec<String>,
    stills: Option<PathBuf>,
    clip_no: usize,
    frames: u64,
    inferred: u64,
    still_bytes: usize,
}

impl FrameSink for Recorder<'_> {
    fn frame(&mut self, frame: &DecodedFrame) -> Result<(), VideoError> {
        if frame.pts_us < 0 {
            return Ok(());
        }
        let d = frame.display;
        let geometry = frame_geometry(
            (d.left, d.top, d.right, d.bottom),
            self.container,
            self.rotation,
        );
        let t = frame.pts_us as f64 / 1e6;
        let seen = self
            .analyser
            .observe(frame, &geometry, t)
            .map_err(|e| VideoError::Sink(e.to_string()))?;
        self.frames += 1;
        if seen.inferred {
            self.inferred += 1;
            if self.inferred == 1 || self.inferred.is_multiple_of(25) {
                let jpeg = self
                    .analyser
                    .encode_still()
                    .map_err(|e| VideoError::Sink(e.to_string()))?;
                assert!(jpeg.starts_with(&[0xFF, 0xD8]), "a JPEG");
                self.still_bytes += jpeg.len();
                if let (Some(dir), 1) = (&self.stills, self.inferred) {
                    std::fs::write(dir.join(format!("clip{}.jpg", self.clip_no)), &jpeg)
                        .map_err(|e| VideoError::Sink(e.to_string()))?;
                }
            }
        }
        let objects: Vec<_> = seen
            .objects
            .iter()
            .map(|o| {
                serde_json::json!({
                    "id": o.target_id,
                    "class": o.class_id,
                    "name": self.labels.get(usize::try_from(o.class_id).unwrap_or(usize::MAX)),
                    "face": matches!(o.source, frame_engine::video::sampling::Source::Faces),
                    "ltwh": [o.left, o.top, o.width, o.height],
                    "conf": o.confidence,
                })
            })
            .collect();
        self.lines.push(
            serde_json::json!({
                "t": t,
                "w": geometry.shown.width,
                "h": geometry.shown.height,
                "inferred": seen.inferred,
                "objects": objects,
                "terminated": seen.terminated,
            })
            .to_string(),
        );
        Ok(())
    }
}

fn run_clip(
    card: &Arc<Card<frame_engine::models::InProcess<CudaDevice>>>,
    config: &AnalyserConfig,
    path: &Path,
    rotation: i32,
    out: &mut Vec<String>,
    clip_no: usize,
) {
    let mut source = FileSources.open(path).expect("demux");
    let info = source.info().clone();
    let factory = NvdecFactory::open(0).expect("NVDEC");
    let mut decoder = NvdecDecoders(factory).create(&info).expect("decoder");
    let pixels = GpuPixels::open(card, rotation).expect("card side");
    let analyser = VideoAnalyser::new(pixels, Arc::new(config.clone()), true).expect("an analyser");
    let mut rec = Recorder {
        analyser: Box::new(analyser),
        container: FrameSize {
            width: info.width,
            height: info.height,
        },
        rotation,
        labels: &config.labels,
        lines: Vec::new(),
        stills: std::env::var_os("OP_VIDEO_TEST_STILLS").map(PathBuf::from),
        clip_no,
        frames: 0,
        inferred: 0,
        still_bytes: 0,
    };
    let started = Instant::now();
    let cap: usize = std::env::var("OP_VIDEO_TEST_MAX_PACKETS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let mut packets = 0;
    while let Some(packet) = source.next_packet().expect("packet") {
        decoder.decode(&packet, &mut rec).expect("decode");
        packets += 1;
        if packets >= cap {
            break;
        }
    }
    decoder.flush(&mut rec).expect("flush");
    let secs = started.elapsed().as_secs_f64();
    println!(
        "clip {} ({}x{}): {} frames, {} inferred, {:.1} frames/s, {} bytes of stills",
        path.display(),
        info.width,
        info.height,
        rec.frames,
        rec.inferred,
        rec.frames as f64 / secs,
        rec.still_bytes
    );
    assert!(rec.frames > 0, "a clip gives frames");
    out.extend(
        rec.lines
            .into_iter()
            .map(|l| format!("{{\"ref\":{clip_no},\"frame\":{l}}}")),
    );
}

#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS and OP_VIDEO_TEST_CLIPS"]
fn clips_are_analysed_frame_by_frame_on_the_card() {
    let models = models_dir();
    let rig = rig(&models);
    let first = clips().remove(0).0;
    let video = settings(first.ancestors().nth(2).expect("a folder two levels up"));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    load_models(&rt, &rig, &video);
    let mut config = analyser_config(&video, &models).expect("detector facts");
    // OP_VIDEO_TEST_DCF=0 runs the same clips on the tracker without the visual part
    if std::env::var("OP_VIDEO_TEST_DCF").is_ok_and(|v| v == "0") {
        config.tracker.visual.tracker = VisualTrackerType::None;
        config.dcf = None;
    }
    let visual = config.dcf.is_some().then(|| {
        let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("kernel runtime"));
        Arc::new(DcfKernels::load(runtime).expect("the track kernels"))
    });
    let card = Arc::new(
        Card::new(
            rig.parts,
            Arc::clone(&rig.native.process),
            rt.handle().clone(),
            visual,
        )
        .expect("card"),
    );
    let mut lines = Vec::new();
    for (i, (path, rotation)) in clips().iter().enumerate() {
        run_clip(&card, &config, path, *rotation, &mut lines, i);
    }
    if let Ok(out) = std::env::var("OP_VIDEO_TEST_OUT") {
        std::fs::write(out, lines.join("\n")).expect("write the lines");
    }
    let found = lines.iter().filter(|l| l.contains("\"id\":")).count();
    println!("{found} frames carry a tracked box");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS and OP_VIDEO_TEST_CLIPS"]
async fn the_service_streams_stills_and_tracks_for_a_clip() {
    let models = models_dir();
    let rig = rig(&models);
    let (path, rotation) = clips().remove(0);
    let video = settings(path.ancestors().nth(2).expect("a folder two levels up"));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let task = start(
        video,
        listener,
        Resources {
            parts: rig.parts,
            calls: Arc::clone(&rig.native.process),
            repository: Arc::new(rig.native.repository.clone()) as Arc<dyn ModelRepository>,
            model_dir: models,
            precision: "fp32",
        },
    )
    .expect("start");
    let channel = tonic::transport::Channel::from_shared(format!("http://{addr}"))
        .expect("uri")
        .connect()
        .await
        .expect("connect");
    let mut client = VideoEngineClient::new(channel);
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        let status = client
            .status(StatusRequest {})
            .await
            .expect("status")
            .into_inner();
        if status.ready {
            println!("ready: {:?}", status.models);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "not ready: {}",
            status.not_ready_reason
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let mut stream = client
        .analyse(AnalyseRequest {
            video_ref: "t1".into(),
            path: path.to_string_lossy().into_owned(),
            rotation_deg: rotation,
            duration_s: 10.0,
            frame_rate: 30.0,
            sample_every_s: 1.0,
            max_stills: 20,
            want_faces: true,
            ..AnalyseRequest::default()
        })
        .await
        .expect("analyse")
        .into_inner();
    let (mut stills, mut tracks, mut done) = (0, 0, false);
    while let Some(event) = stream.message().await.expect("event") {
        match event.event {
            Some(analyse_event::Event::Still(s)) => {
                stills += 1;
                assert!(s.jpeg.starts_with(&[0xFF, 0xD8]), "a JPEG still");
            }
            Some(analyse_event::Event::WindowEnd(w)) => {
                tracks += w.tracks.len();
                done |= w.done;
                println!("window {}: {:?}", w.window_no, w.counters);
            }
            Some(analyse_event::Event::Refusal(r)) => panic!("refused: {r:?}"),
            None => {}
        }
    }
    println!("{stills} stills, {tracks} tracks");
    assert!(done, "the last window arrives");
    assert!(stills > 0);
    task.finished().await;
}
