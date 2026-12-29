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

use frame_engine::repository::ModelRepository;
use frame_engine::video::analyser::{AnalyserConfig, visual_params};
use frame_engine::video::card::Card;
use frame_engine::video::device::{FileSources, NvdecDecoders};
use frame_engine::video::proto::video_engine_client::VideoEngineClient;
use frame_engine::video::proto::{AnalyseRequest, StatusRequest, analyse_event};
use frame_engine::video::sampling::{FrameObs, FrameSize, StillOutcome};
use frame_engine::video::service::{Decoders, Sources};
use frame_engine::video::settings::{TrackerProfile, VideoSettings};
use frame_engine::video::wiring::{Resources, analyser_config, start};
use gpu_nn::kernels::{Options, open_runtime};
use gpu_runtime::CudaDevice;
use gpu_track::dcf::device::DcfKernels;
use gpu_video::session::NvdecFactory;
use tokio::net::TcpListener;

mod video_rig;

use video_rig::drive::{drive, pair};
use video_rig::{clips, load_models, models_dir, rig, settings, shipped_profiles};

/// Records one line per frame: what the analysis made of it.
struct Recorder<'a> {
    labels: &'a [String],
    lines: Vec<String>,
    stills: Option<PathBuf>,
    clip_no: usize,
    frames: u64,
    inferred: u64,
    stills_taken: u64,
    still_bytes: usize,
}

impl Recorder<'_> {
    fn record(&mut self, seen: &FrameObs, still: StillOutcome, jpeg: &[u8]) {
        self.frames += 1;
        self.inferred += u64::from(seen.inferred);
        if still == StillOutcome::Encoded {
            assert!(jpeg.starts_with(&[0xFF, 0xD8]), "a JPEG");
            self.still_bytes += jpeg.len();
            self.stills_taken += 1;
            if let (Some(dir), 1) = (&self.stills, self.stills_taken) {
                std::fs::write(dir.join(format!("clip{}.jpg", self.clip_no)), jpeg)
                    .expect("write the still");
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
                "t": seen.t_s,
                "w": seen.size.width,
                "h": seen.size.height,
                "inferred": seen.inferred,
                "objects": objects,
                "terminated": seen.terminated,
            })
            .to_string(),
        );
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
    // a still a second, as the service's requests ask
    let request = AnalyseRequest {
        want_faces: true,
        sample_every_s: 1.0,
        rotation_deg: rotation,
        ..AnalyseRequest::default()
    };
    let container = FrameSize {
        width: info.width,
        height: info.height,
    };
    let mut rec = Recorder {
        labels: &config.labels,
        lines: Vec::new(),
        stills: gpu_parity::inputs::optional("OP_VIDEO_TEST_STILLS").map(PathBuf::from),
        clip_no,
        frames: 0,
        inferred: 0,
        stills_taken: 0,
        still_bytes: 0,
    };
    let started = Instant::now();
    let cap: usize = gpu_parity::inputs::optional("OP_VIDEO_TEST_MAX_PACKETS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    drive(
        pair(
            card,
            config,
            &request,
            container,
            video_rig::active_videos(),
        ),
        source.as_mut(),
        decoder.as_mut(),
        cap,
        |obs, still, jpeg| rec.record(&obs, still, &jpeg),
    )
    .expect("the clip is analysed");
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
    // OP_VIDEO_TEST_DCF=0 runs the same clips on the tracker without the visual part: the shipped
    // sort profile
    let profile = if gpu_parity::inputs::optional("OP_VIDEO_TEST_DCF").is_some_and(|v| v == "0") {
        "sort"
    } else {
        "default"
    };
    let video = VideoSettings {
        tracker_profile: TrackerProfile::Shipped(profile.to_owned()),
        ..video
    };
    let config = analyser_config(&video, &models, &shipped_profiles()).expect("detector facts");
    let visual = visual_params(&config.profile)
        .expect("the filter's tables")
        .iter()
        .any(Option::is_some)
        .then(|| {
            let runtime = Arc::new(open_runtime(0, Options::default()).expect("kernel runtime"));
            Arc::new(DcfKernels::load(runtime).expect("the track kernels"))
        });
    let card = Arc::new(Card::new(rig.parts, rt.handle().clone(), visual).expect("card"));
    let mut lines = Vec::new();
    for (i, (path, rotation)) in clips().iter().enumerate() {
        run_clip(&card, &config, path, *rotation, &mut lines, i);
    }
    if let Some(out) = gpu_parity::inputs::optional("OP_VIDEO_TEST_OUT") {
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
    let tasks = video_rig::default_tasks(&video);
    let task = start(
        video,
        listener,
        Resources {
            parts: rig.parts,
            repository: Arc::new(rig.native.repository.clone()) as Arc<dyn ModelRepository>,
            model_dir: models,
            profiles: shipped_profiles(),
            precision: "fp32",
            on_run_end: video_rig::metrics_sink(),
            door: video_rig::open_door(),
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
            ..tasks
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
