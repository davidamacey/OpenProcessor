//! The video gate's native side (plan `docs/design/v080_rust/00_plan.md` section 9.3, "Video gate").
//!
//! Device tests, all `#[ignore]`d because they need a card, the two detectors' weights and clips.
//! The arm of plan 06a F1 (`OP_VIDEO_DETECTOR_SHAPES`, `OP_VIDEO_FACE_INPUT`) is read by every one of
//! them through the rig; `every_clip_is_served_at_its_shape_under_the_arm` checks it serves each clip.
//! They write the native engine's figures as JSONL that `scripts/research/video/video_gate.py`
//! scores against the `DeepStream` runs:
//!
//! * `replay_capture_through_the_trackers`: the clips of a `DeepStream` tracker capture are decoded
//!   on the card; the capture's own detections (the ones that entered `nvtracker`) are fed to
//!   `gpu_track`, once with no visual tracker (SORT) and once with the correlation filter on the
//!   card (the shipped configuration); the native detector also runs on every frame the capture
//!   ran its detectors on, so detections can be compared at the same frames.
//! * `analyse_clips_to_a_dump`: the full analyser over a clip list, one thread per slot, in the
//!   dump format of run RV6 (`scripts/research/video/trackers_eval.py`).
//! * `serve_clips_through_the_service`: the real service over gRPC with `slots` slots and one
//!   request per clip, wall time and media seconds.
//! * `detect_at_judged_frames`: the detectors alone at the frames of the judged moments of run RV6
//!   (`OP_GATE_TIMES`, a TSV of clip stem and seconds), one track per box, so `trackers_eval` reads
//!   their detection recall on the judged truth.
//! * `vram_per_slot_parts`: what each part of a slot (decoder, card side, shown frame, still,
//!   visual tracker) adds to the process's device memory, then a full analysis on every slot.
//!
//! `OP_GATE_OBJECT_FILTER` and `OP_GATE_FACE_FILTER` (`antialias` or `bilinear`) override the
//! detectors' resample filters in the tests that run the detectors directly.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
//! OP_VIDEO_TEST_MODELS=<repository> OP_VIDEO_TEST_CLIPS=<tsv of path and rotation> \
//! OP_GATE_CAPTURE=<capture.jsonl> OP_GATE_OUT=<folder> \
//!   cargo test --release -p frame_engine --features gpu-tests --test video_gate_device -- \
//!   --ignored --nocapture replay_capture_through_the_trackers
//! ```
//!
//! `OP_GATE_SLOTS` is the thread (or slot) count, `OP_GATE_OUT` a folder the tests create files in.
#![cfg(feature = "gpu-tests")]

mod video_rig;

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use frame_engine::kernels::WEIGHT_CACHE_BYTES;
use frame_engine::repository::ModelRepository;
use frame_engine::video::analyser::{FrontCard, TrackCard, face_calls, object_canvas};
use frame_engine::video::card::{GpuPixels, GpuTrack};
use frame_engine::video::device::{FileSources, NvdecDecoders};
use frame_engine::video::proto::video_engine_client::VideoEngineClient;
use frame_engine::video::proto::{AnalyseRequest, Priority, StatusRequest, analyse_event};
use frame_engine::video::ring::rgb_bytes;
use frame_engine::video::sampling::{FrameObs, FrameSize, frame_geometry};
use frame_engine::video::service::{Decoders, Sources};
use frame_engine::video::stage::{Halt, Hold, decoder_estimate, ring_target, surface_bytes};
use frame_engine::video::wiring::{Resources, start};
use gpu_track::BBox;
use gpu_track::dcf::{Dcf, DcfParams};
use gpu_track::sort::{Detection, FrameResult, SortTracker};
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, FrameSink, NvdecFactory, ReadsDone};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use video_rig::coco::coco_rows;
use video_rig::detections::{native_detections, write_detections};
use video_rig::drive::{drive, pair};
use video_rig::gate::{Setup, decode_clip, setup};
use video_rig::shown::Shown;
use video_rig::{MIB, clips, models_dir, rig, settings_with, shipped_profiles};

/// A request with faces and no still: the gate's runs read the boxes only.
fn faces_only() -> AnalyseRequest {
    AnalyseRequest {
        want_faces: true,
        ..AnalyseRequest::default()
    }
}

fn out_dir() -> PathBuf {
    let dir = PathBuf::from(gpu_parity::inputs::required(
        "OP_GATE_OUT",
        "the folder the video gate writes its results to",
    ));
    std::fs::create_dir_all(&dir).expect("the output folder");
    dir
}

fn slots() -> usize {
    gpu_parity::inputs::optional("OP_GATE_SLOTS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
}

fn writer(path: &Path) -> BufWriter<File> {
    BufWriter::new(File::create(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

/// Runs `f` on every clip, `threads` at a time, in list order; results come back by clip index.
fn run_pool<T: Send>(
    list: &[(PathBuf, i32)],
    threads: usize,
    f: impl Fn(usize, &Path, i32) -> T + Sync,
) -> Vec<T> {
    let queue = Mutex::new((0..list.len()).collect::<VecDeque<_>>());
    let done = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    // the guard is dropped before the clip runs, so the threads overlap
                    let next = queue.lock().expect("queue").pop_front();
                    let Some(i) = next else { break };
                    let (path, rotation) = &list[i];
                    let r = f(i, path, *rotation);
                    done.lock().expect("done").push((i, r));
                }
            });
        }
    });
    let mut done = done.into_inner().expect("done");
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

// ------------------------------------------------------------------------------------------ replay

/// One capture line: the detections that entered the tracker, and the frame's own facts.
struct Captured {
    inferred: bool,
    t: f64,
    detections: Vec<Detection>,
}

/// The capture's lines of each `ref`, in frame order. A face detection (second detector) takes the
/// tracker class the analyser gives faces, one past the object classes.
fn read_capture(path: &Path, face_class: i32) -> Vec<Vec<Captured>> {
    let text = std::fs::read_to_string(path).expect("the capture");
    let mut by_ref: Vec<Vec<Captured>> = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let row: Value = serde_json::from_str(line).expect("a capture line");
        let r: usize = row["ref"]
            .as_str()
            .expect("ref")
            .parse()
            .expect("ref number");
        if by_ref.len() <= r {
            by_ref.resize_with(r + 1, Vec::new);
        }
        let detections = row["detections"]
            .as_array()
            .expect("detections")
            .iter()
            .map(|d| {
                let b = &d["ltwh"];
                let class = if d["gie"] == 2 {
                    face_class
                } else {
                    i32::try_from(d["class"].as_i64().expect("class")).expect("class id")
                };
                Detection {
                    bbox: BBox::new(
                        b[0].as_f64().expect("l") as f32,
                        b[1].as_f64().expect("t") as f32,
                        b[2].as_f64().expect("w") as f32,
                        b[3].as_f64().expect("h") as f32,
                    ),
                    class_id: class,
                    confidence: d["conf"].as_f64().expect("conf") as f32,
                }
            })
            .collect();
        by_ref[r].push(Captured {
            inferred: row["inferred"].as_bool().expect("inferred"),
            t: row["t"].as_f64().expect("t"),
            detections,
        });
    }
    by_ref
}

fn report_json(result: &FrameResult, face_class: i32) -> Value {
    Value::Array(
        result
            .reports
            .iter()
            .filter(|r| r.bbox.width > 0.0 && r.bbox.height > 0.0)
            .map(|r| {
                json!({
                    "id": r.id,
                    "class": r.class_id,
                    "face": r.class_id == face_class,
                    "ltwh": [r.bbox.left, r.bbox.top, r.bbox.width, r.bbox.height],
                })
            })
            .collect(),
    )
}

#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS, OP_VIDEO_TEST_CLIPS, OP_GATE_CAPTURE and OP_GATE_OUT"]
#[expect(
    clippy::too_many_lines,
    reason = "one device scenario, read top to bottom"
)]
fn replay_capture_through_the_trackers() {
    let mut s = setup(None);
    // OP_GATE_DETECT_ONLY=1 runs the detectors on the capture's detector frames and nothing else;
    // OP_GATE_FILL overrides the object detector's letterbox padding value
    let detect_only = gpu_parity::inputs::optional("OP_GATE_DETECT_ONLY").is_some_and(|v| v == "1");
    if let Some(fill) = gpu_parity::inputs::optional("OP_GATE_FILL").and_then(|v| v.parse().ok()) {
        s.config
            .objects
            .as_mut()
            .expect("the default detector")
            .fill = fill;
    }
    let face_class = i32::try_from(s.config.labels.len()).expect("classes");
    let capture = read_capture(
        Path::new(&gpu_parity::inputs::required(
            "OP_GATE_CAPTURE",
            "the folder of captured detector inputs",
        )),
        face_class,
    );
    let out = out_dir();
    let mut dcf_out = writer(&out.join("tracks_dcf.jsonl"));
    let mut sort_out = writer(&out.join("tracks_sort.jsonl"));
    let mut det_out = writer(&out.join("detections.jsonl"));
    let list = clips();
    assert_eq!(list.len(), capture.len(), "one capture ref per clip");
    let started = Instant::now();
    for (r, (path, rotation)) in list.iter().enumerate() {
        let lines = &capture[r];
        let mut pixels = GpuPixels::open(&s.card, *rotation, None).expect("card side");
        let mut track = GpuTrack::new(&s.card, None);
        let mut shown = Shown::default();
        let group = s.config.profile.default_group();
        let params = DcfParams::from_config(&group.tracker)
            .expect("the shipped config has the visual tracker");
        let mut dcf = Dcf::new(track.backend(params).expect("a backend"));
        let mut sort = SortTracker::new({
            let mut c = group.tracker.clone();
            c.visual.tracker = gpu_track::config::VisualTrackerType::None;
            c
        });
        let mut dcf_tracker = SortTracker::new(group.tracker.clone());
        let mut k = 0usize;
        let (frames, _) = decode_clip(path, *rotation, |frame, geometry| {
            let line = lines.get(k).ok_or_else(|| {
                VideoError::Sink(format!("clip {r}: more frames than the capture"))
            })?;
            let t = frame.pts_us as f64 / 1e6;
            if detect_only && !line.inferred {
                k += 1;
                return Ok(());
            }
            assert!(
                (t - line.t).abs() < 1e-3,
                "clip {r} frame {k}: pts {t} against {}",
                line.t
            );
            shown
                .load(&mut pixels, frame, geometry)
                .map_err(VideoError::Sink)?;
            if detect_only {
                write_detections(
                    &mut det_out,
                    (r, k, t),
                    &mut pixels,
                    shown.frame(),
                    &s.config,
                    geometry.shown,
                );
                k += 1;
                return Ok(());
            }
            let (sort_result, dcf_result);
            dcf_result = track
                .step_with(shown.frame(), |frame_ref| {
                    let mut view = dcf.frame(frame_ref);
                    if line.inferred {
                        dcf_tracker.step_with(&line.detections, &mut view)
                    } else {
                        dcf_tracker.step_predict_only_with(&mut view)
                    }
                })
                .map_err(|e| VideoError::Sink(e.to_string()))?;
            shown.add_reader(
                track
                    .release_of_step(dcf.backend())
                    .map_err(|e| VideoError::Sink(e.to_string()))?,
            );
            sort_result = if line.inferred {
                sort.step(&line.detections)
            } else {
                sort.step_predict_only()
            };
            let head = |objects: Value| json!({"ref": r, "frame": k, "t": t, "inferred": line.inferred, "objects": objects});
            writeln!(dcf_out, "{}", head(report_json(&dcf_result, face_class))).expect("write");
            writeln!(sort_out, "{}", head(report_json(&sort_result, face_class))).expect("write");
            if line.inferred {
                write_detections(
                    &mut det_out,
                    (r, k, t),
                    &mut pixels,
                    shown.frame(),
                    &s.config,
                    geometry.shown,
                );
            }
            k += 1;
            Ok(())
        });
        println!(
            "clip {r} {}: {frames} frames against {} captured",
            path.display(),
            lines.len()
        );
        assert_eq!(
            frames as usize,
            lines.len(),
            "clip {r}: the capture has as many frames"
        );
    }
    println!("replay took {:.1} s", started.elapsed().as_secs_f64());
    drop(s.rt);
}

// --------------------------------------------------------------------------------- judged frames

/// The judged moments of each clip, by file stem: `OP_GATE_TIMES`, a TSV of stem and seconds.
fn judged_times() -> std::collections::HashMap<String, Vec<f64>> {
    let path =
        gpu_parity::inputs::required("OP_GATE_TIMES", "the file of per-clip times the gate reads");
    let mut out: std::collections::HashMap<String, Vec<f64>> = std::collections::HashMap::new();
    for line in std::fs::read_to_string(&path).expect("the times").lines() {
        let mut f = line.split('\t');
        let (Some(stem), Some(t)) = (f.next(), f.next()) else {
            continue;
        };
        out.entry(stem.to_owned())
            .or_default()
            .push(t.parse().expect("seconds"));
    }
    out
}

/// The detectors alone (no tracker) at the frames next to each judged moment of the clips, in
/// the dump format of run RV6 with one track per box, so `trackers_eval` reads their detection
/// recall and precision on the judged truth. The filters are overridable as in the replay.
#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS, OP_VIDEO_TEST_CLIPS, OP_GATE_TIMES and OP_GATE_OUT"]
fn detect_at_judged_frames() {
    let s = setup(None);
    let times = judged_times();
    let list = clips();
    let out = out_dir();
    let mut dump = writer(&out.join("dump.jsonl"));
    let mut result = writer(&out.join("result.jsonl"));
    let mut next_id = 1_i64;
    let face_class = i32::try_from(s.config.labels.len()).expect("classes");
    for (i, (path, rotation)) in list.iter().enumerate() {
        let stem = path
            .file_stem()
            .expect("a stem")
            .to_string_lossy()
            .into_owned();
        let at = times.get(&stem).cloned().unwrap_or_default();
        let mut pixels = GpuPixels::open(&s.card, *rotation, None).expect("card side");
        let mut shown = Shown::default();
        let mut media = (None, 0.0_f64);
        let (frames, _) = decode_clip(path, *rotation, |frame, geometry| {
            let t = frame.pts_us as f64 / 1e6;
            media.0.get_or_insert(t);
            media.1 = t;
            if !at.iter().any(|j| (j - t).abs() <= 0.02) {
                return Ok(());
            }
            shown
                .load(&mut pixels, frame, geometry)
                .map_err(VideoError::Sink)?;
            let rows: Vec<Value> =
                native_detections(&mut pixels, shown.frame(), &s.config, geometry.shown)
                    .into_iter()
                    .map(|(c, score, b)| {
                        next_id += 1;
                        json!([
                            if c == face_class { 2 } else { 1 },
                            next_id,
                            -1,
                            c,
                            b[0],
                            b[1],
                            b[2],
                            b[3],
                            score
                        ])
                    })
                    .collect();
            writeln!(
                dump,
                "{}",
                json!({"s": i, "pts": t, "w": geometry.shown.width, "h": geometry.shown.height, "o": rows})
            )
            .expect("write");
            Ok(())
        });
        writeln!(
            result,
            "{}",
            json!({"type": "file", "index": i, "path": path, "frames": frames, "media_s": media.1 - media.0.unwrap_or(0.0), "wall_ms": 0.0})
        )
        .expect("write");
    }
    writeln!(
        result,
        "{}",
        json!({"type": "run", "face_path": "F", "interval": 0, "precision":
            if gpu_parity::inputs::optional("OP_VIDEO_TEST_FP16").is_some() { "fp16" } else { "fp32" },
            "k": 1, "files": list.len()})
    )
    .expect("write");
    drop(s.rt);
}

// ------------------------------------------------------------------------------------------- vram

/// Device memory this process holds, MiB, as `nvidia-smi` reports it per process (the gate's VRAM
/// row reads the same figure), after the context's work is done.
fn process_mib(ctx: &gpu_frame::Context) -> u64 {
    ctx.bind().expect("bind");
    ctx.synchronize().expect("sync");
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .expect("nvidia-smi");
    let me = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once(','))
        .filter(|(pid, _)| pid.trim() == me)
        .map(|(_, mib)| mib.trim().parse::<u64>().expect("MiB"))
        .sum()
}

/// Feeds `packets` packets of `source` to `decoder`, handing each frame to `each`.
fn feed(
    source: &mut dyn gpu_video::demux::PacketSource,
    decoder: &mut dyn gpu_video::session::Decoder,
    packets: usize,
    rotation: i32,
    each: &mut dyn FnMut(&DecodedFrame, &frame_engine::video::sampling::Geometry),
) {
    struct Sink<'a> {
        container: FrameSize,
        rotation: i32,
        each: &'a mut dyn FnMut(&DecodedFrame, &frame_engine::video::sampling::Geometry),
    }
    impl FrameSink for Sink<'_> {
        fn frame(
            &mut self,
            frame: &DecodedFrame,
        ) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
            let d = frame.display;
            let g = frame_geometry(
                (d.left, d.top, d.right, d.bottom),
                self.container,
                self.rotation,
            );
            (self.each)(frame, &g);
            Ok(None)
        }
    }
    let info = source.info().clone();
    let mut sink = Sink {
        container: FrameSize {
            width: info.width,
            height: info.height,
        },
        rotation,
        each,
    };
    for _ in 0..packets {
        let Some(p) = source.next_packet().expect("packet") else {
            break;
        };
        decoder.decode(&p, &mut sink).expect("decode");
    }
}

/// 120 frames of `path` analysed on every one of `slots` at once, each through its two stages.
fn analyse_on_every_slot(
    s: &Setup,
    factory: &NvdecFactory,
    path: &Path,
    rotation: i32,
    slots: usize,
) {
    let list = vec![(path.to_path_buf(), rotation); slots];
    run_pool(&list, slots, |_, path, rotation| {
        let mut source = FileSources.open(path).expect("demux");
        let info = source.info().clone();
        let mut decoder = NvdecDecoders(factory.clone())
            .create(&info)
            .expect("decoder");
        let request = AnalyseRequest {
            rotation_deg: rotation,
            ..faces_only()
        };
        let container = FrameSize {
            width: info.width,
            height: info.height,
        };
        drive(
            pair(
                &s.card,
                &s.config,
                &request,
                container,
                video_rig::active_videos(),
            ),
            source.as_mut(),
            decoder.as_mut(),
            120,
            |_, _, _| {},
        )
        .expect("analysed");
    });
}

/// What one slot's parts add to the process's device memory, part by part over `OP_GATE_SLOTS`
/// slots of the first clip: NVDEC decoders, the card sides (stream and nvJPEG encoder), the shown
/// frame each loads, a still each encodes, the visual tracker's state, and then a full analysis
/// of 120 frames on every slot at once. Prints the figure after each part and the part per slot.
#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS, OP_VIDEO_TEST_CLIPS and OP_GATE_SLOTS"]
fn vram_per_slot_parts() {
    let slots = slots();
    let s = setup(None);
    let (path, rotation) = clips().remove(0);
    let factory = NvdecFactory::open(0).expect("NVDEC");
    let ctx = gpu_frame::Context::new(0).expect("context");
    let mut last = process_mib(&ctx);
    println!("VRAM base after the models: {last} MiB");
    let mut step = |name: &str| {
        let now = process_mib(&ctx);
        println!(
            "VRAM {name:28} {now:6} MiB  {:+6} MiB  per slot {:+.1} MiB",
            now as i64 - last as i64,
            (now as f64 - last as f64) / slots as f64
        );
        last = now;
    };
    let mut sources: Vec<_> = (0..slots)
        .map(|_| FileSources.open(&path).expect("demux"))
        .collect();
    let mut decoders: Vec<_> = sources
        .iter()
        .map(|src| {
            NvdecDecoders(factory.clone())
                .create(src.info())
                .expect("decoder")
        })
        .collect();
    for (src, dec) in sources.iter_mut().zip(decoders.iter_mut()) {
        let mut real = 0;
        feed(&mut **src, &mut **dec, 30, rotation, &mut |f, _| {
            let surface = surface_bytes(f.format, f.coded_width, f.coded_height);
            real = usize::max(real, f.decode_surfaces as usize * surface);
        });
        let info = src.info();
        let estimate = decoder_estimate(FrameSize {
            width: info.width,
            height: info.height,
        });
        println!(
            "decoder charge: estimate {:.1} MiB, surfaces reported {:.1} MiB",
            estimate as f64 / MIB as f64,
            real as f64 / MIB as f64
        );
    }
    step("decoders, 30 frames each");
    let mut pixels: Vec<_> = (0..slots)
        .map(|_| {
            (
                GpuPixels::open(&s.card, rotation, None).expect("card side"),
                Shown::default(),
            )
        })
        .collect();
    step("card sides (stream, nvJPEG)");
    for ((src, dec), px) in sources
        .iter_mut()
        .zip(decoders.iter_mut())
        .zip(pixels.iter_mut())
    {
        let (px, shown) = px;
        feed(&mut **src, &mut **dec, 10, rotation, &mut |f, g| {
            shown.load(px, f, g).expect("load");
        });
    }
    step("shown frames loaded");
    for (px, shown) in &mut pixels {
        px.encode_still(shown.frame(), &Halt::new(Box::new(|| None)))
            .expect("still");
    }
    step("one still each");
    let params = DcfParams::from_config(&s.config.profile.default_group().tracker)
        .expect("the visual tracker");
    let backends: Vec<_> = pixels
        .iter_mut()
        .map(|_| {
            GpuTrack::new(&s.card, None)
                .backend(params.clone())
                .expect("backend")
        })
        .collect();
    step("visual tracker state");
    drop(backends);
    drop(pixels);
    drop(decoders);
    drop(sources);
    step("all dropped");
    analyse_on_every_slot(&s, &factory, &path, rotation, slots);
    step("after full analyses (ended)");
    drop(s.rt);
}

/// The parts the videos share and the parts the code charges a video (plan 06b section 3.4) at
/// 1080p and 4K: ring slots at W 1, 2 and 4, the decoder's estimate, two detector inputs; printed
/// beside the process's device memory before and after the models.
#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS and OP_VIDEO_TEST_CLIPS"]
fn vram_base_parts() {
    let ctx = gpu_frame::Context::new(0).expect("context");
    let before = process_mib(&ctx);
    let s = setup(None);
    let after = process_mib(&ctx);
    println!(
        "VRAM {before} MiB before the models, {after} MiB after; weight cache {WEIGHT_CACHE_BYTES} B"
    );
    let mib = |b: usize| b as f64 / MIB as f64;
    for (name, width, height) in [("1080p", 1920, 1080), ("4K", 3840, 2160)] {
        let size = FrameSize { width, height };
        for w in [1, 2, 4] {
            let slots = ring_target(w, s.config.interval, Hold::EveryFrame);
            println!(
                "{name} W {w}: {slots} ring slots, {:.1} MiB",
                mib(slots * rgb_bytes(size))
            );
        }
        println!(
            "{name}: decoder estimate {:.1} MiB, two detector inputs {:.1} MiB",
            mib(decoder_estimate(size)),
            mib(2 * 640 * 640 * 3)
        );
    }
    drop(s.rt);
}

/// The arm of plan 06a F1 under test: the first frame of every clip through both detectors at the
/// shape its own size picks. The models of the rig are lowered at the arm's shape set
/// (`OP_VIDEO_DETECTOR_SHAPES`, `OP_VIDEO_FACE_INPUT`), so a frame whose shape the models were not
/// built for fails here ("no session at the input shape") instead of in a long run. Prints, per
/// clip, the frame size, the shapes both detectors got and the detections found. Run once per arm.
#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS and OP_VIDEO_TEST_CLIPS; the arm is OP_VIDEO_DETECTOR_SHAPES and OP_VIDEO_FACE_INPUT"]
fn every_clip_is_served_at_its_shape_under_the_arm() {
    let s = setup(None);
    let inputs = s.config.inputs;
    println!("arm: {inputs:?}");
    let mut shapes: Vec<[i64; 4]> = Vec::new();
    for (path, rotation) in clips() {
        let mut pixels = GpuPixels::open(&s.card, rotation, None).expect("card side");
        let mut shown = Shown::default();
        let mut named = None;
        decode_clip(&path, rotation, |frame, geometry| {
            if named.is_some() {
                return Ok(());
            }
            shown
                .load(&mut pixels, frame, geometry)
                .map_err(VideoError::Sink)?;
            let found = native_detections(&mut pixels, shown.frame(), &s.config, geometry.shown);
            let object = object_canvas(
                s.config.objects.as_ref().expect("the default detector"),
                inputs.objects,
                geometry.shown,
            )
            .expect("canvas")
            .input
            .shape;
            let face = face_calls(&s.config.faces.spec, inputs.faces, geometry.shown)
                .expect("face calls")[0]
                .input
                .shape;
            println!(
                "{}: {}x{} objects {:?} faces {:?}, {} detections",
                path.display(),
                geometry.shown.width,
                geometry.shown.height,
                object,
                face,
                found.len()
            );
            named = Some([object[2], object[3], face[2], face[3]]);
            Ok(())
        });
        let got = named.expect("the clip had a frame");
        if !shapes.contains(&got) {
            shapes.push(got);
        }
    }
    println!("shapes served (object h w, face h w): {shapes:?}");
    drop(s.rt);
}

/// COCO val2017 through the video prep path (`video_rig::coco`): the images of
/// `OP_VIDEO_TEST_COCO_LIST` (`video_prep_coco.py list`), one row each to `OP_GATE_COCO_OUT` for
/// `video_prep_coco.py score`.
#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS, OP_VIDEO_TEST_CLIPS, OP_VIDEO_TEST_COCO_LIST and OP_GATE_COCO_OUT"]
fn coco_through_the_video_prep() {
    let s = setup(None);
    let list = PathBuf::from(gpu_parity::inputs::required(
        "OP_VIDEO_TEST_COCO_LIST",
        "a list of COCO clips for the video gate",
    ));
    let out = gpu_parity::inputs::required(
        "OP_GATE_COCO_OUT",
        "the file the COCO detections are written to",
    );
    let mut out = BufWriter::new(File::create(out).expect("the rows file"));
    let mut pixels = GpuPixels::open(&s.card, 0, None).expect("card side");
    let images = coco_rows(&mut pixels, &s.config, &list, &mut out);
    out.flush().expect("flush");
    println!("{images} COCO images through the video prep path");
    drop(pixels);
    drop(s.rt);
}

// ------------------------------------------------------------------------------------------ dump

/// One frame of the dump: the capture's row layout.
fn dump_line(clip: usize, seen: &FrameObs) -> String {
    let rows: Vec<Value> = seen
        .objects
        .iter()
        .map(|o| {
            let face = matches!(o.source, frame_engine::video::sampling::Source::Faces);
            json!([
                if face { 2 } else { 1 },
                o.target_id
                    .map_or(-1_i64, |id| i64::try_from(id).unwrap_or(-1)),
                -1,
                o.class_id,
                o.left,
                o.top,
                o.left + o.width,
                o.top + o.height,
                o.confidence,
            ])
        })
        .collect();
    json!({"s": clip, "pts": seen.t_s, "w": seen.size.width, "h": seen.size.height, "o": rows})
        .to_string()
}

#[test]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS, OP_VIDEO_TEST_CLIPS and OP_GATE_OUT"]
fn analyse_clips_to_a_dump() {
    let slots = slots();
    let s = setup(None);
    let list = clips();
    let out = out_dir();
    let started = Instant::now();
    let per_clip = run_pool(&list, slots, |i, path, rotation| {
        let mut source = FileSources.open(path).expect("demux");
        let info = source.info().clone();
        let mut decoder = NvdecDecoders(NvdecFactory::open(0).expect("NVDEC"))
            .create(&info)
            .expect("decoder");
        let request = AnalyseRequest {
            rotation_deg: rotation,
            ..faces_only()
        };
        let container = FrameSize {
            width: info.width,
            height: info.height,
        };
        let (mut lines, mut media_end, mut first_pts) = (Vec::new(), 0.0, None);
        let t0 = Instant::now();
        let frames = drive(
            pair(
                &s.card,
                &s.config,
                &request,
                container,
                video_rig::active_videos(),
            ),
            source.as_mut(),
            decoder.as_mut(),
            usize::MAX,
            |seen, _, _| {
                media_end = seen.t_s;
                first_pts.get_or_insert(seen.t_s);
                lines.push(dump_line(i, &seen));
            },
        )
        .expect("analysed");
        let wall = t0.elapsed().as_secs_f64();
        println!(
            "clip {i} {}: {frames} frames in {wall:.1} s",
            path.display()
        );
        (lines, frames, media_end - first_pts.unwrap_or(0.0), wall)
    });
    let total_wall = started.elapsed().as_secs_f64();
    let mut dump = writer(&out.join("dump.jsonl"));
    let mut result = writer(&out.join("result.jsonl"));
    let (mut frames_all, mut media) = (0u64, 0f64);
    for (i, ((path, _), (lines, frames, media_s, wall))) in list.iter().zip(&per_clip).enumerate() {
        for l in lines {
            writeln!(dump, "{l}").expect("write");
        }
        writeln!(
            result,
            "{}",
            json!({"type": "file", "index": i, "path": path, "frames": frames, "media_s": media_s, "wall_ms": wall * 1000.0})
        )
        .expect("write");
        frames_all += frames;
        media += media_s;
    }
    writeln!(
        result,
        "{}",
        json!({"type": "run", "face_path": "F", "interval": s.config.interval, "precision":
            if gpu_parity::inputs::optional("OP_VIDEO_TEST_FP16").is_some() { "fp16" } else { "fp32" },
            "k": slots, "files": list.len(), "frames": frames_all, "media_s": media, "wall_s": total_wall})
    )
    .expect("write");
    println!("{frames_all} frames, {media:.1} s of media, {total_wall:.1} s wall, {slots} threads");
    drop(s.rt);
}

// ------------------------------------------------------------------------------------------ service

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS, OP_VIDEO_TEST_CLIPS and OP_GATE_OUT"]
#[expect(
    clippy::too_many_lines,
    reason = "one device scenario, read top to bottom"
)]
async fn serve_clips_through_the_service() {
    let slots = slots();
    let models = models_dir();
    let rig = rig(&models);
    let list = clips();
    let video = settings_with(
        list[0]
            .0
            .ancestors()
            .nth(2)
            .expect("a folder two levels up"),
        Some(u32::try_from(slots).expect("slots")),
    );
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
            precision: if gpu_parity::inputs::optional("OP_VIDEO_TEST_FP16").is_some() {
                "fp16"
            } else {
                "fp32"
            },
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
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        let status = client
            .status(StatusRequest {})
            .await
            .expect("status")
            .into_inner();
        if status.ready {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "not ready: {}",
            status.not_ready_reason
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let started = Instant::now();
    let queue = Arc::new(tokio::sync::Mutex::new(
        list.iter().cloned().enumerate().collect::<VecDeque<_>>(),
    ));
    let mut workers = Vec::new();
    for _ in 0..slots {
        let (queue, mut client, tasks) = (Arc::clone(&queue), client.clone(), tasks.clone());
        workers.push(tokio::spawn(async move {
            let mut done = Vec::new();
            loop {
                let Some((i, (path, rotation))) = queue.lock().await.pop_front() else {
                    break;
                };
                let t0 = Instant::now();
                let mut stream = client
                    .analyse(AnalyseRequest {
                        video_ref: i.to_string(),
                        path: path.to_string_lossy().into_owned(),
                        rotation_deg: rotation,
                        sample_every_s: 1.0,
                        max_stills: 3600,
                        want_faces: true,
                        priority: Priority::Backlog as i32,
                        ..tasks.clone()
                    })
                    .await
                    .unwrap_or_else(|e| panic!("clip {i}: {e}"))
                    .into_inner();
                let (mut stills, mut tracks, mut frames, mut finished) = (0u64, 0u64, 0u64, false);
                while let Some(event) = stream.message().await.expect("event") {
                    match event.event {
                        Some(analyse_event::Event::Still(_)) => stills += 1,
                        Some(analyse_event::Event::WindowEnd(w)) => {
                            tracks += w.tracks.len() as u64;
                            frames += w.counters.as_ref().map_or(0, |c| c.frames_decoded);
                            finished |= w.done;
                        }
                        Some(analyse_event::Event::Refusal(r)) => panic!("clip {i} refused: {r:?}"),
                        None => {}
                    }
                }
                assert!(finished, "clip {i} ended without the last window");
                done.push((i, stills, tracks, frames, t0.elapsed().as_secs_f64()));
            }
            done
        }));
    }
    let mut rows = Vec::new();
    for w in workers {
        rows.extend(w.await.expect("worker"));
    }
    let wall = started.elapsed().as_secs_f64();
    rows.sort_by_key(|r| r.0);
    let out = out_dir();
    let mut f = writer(&out.join("service.jsonl"));
    for (i, stills, tracks, frames, secs) in &rows {
        writeln!(
            f,
            "{}",
            json!({"clip": i, "stills": stills, "tracks": tracks, "frames": frames, "wall_s": secs})
        )
        .expect("write");
    }
    let frames: u64 = rows.iter().map(|r| r.3).sum();
    writeln!(f, "{}", json!({"type": "run", "slots": slots, "clips": rows.len(), "frames": frames, "wall_s": wall}))
        .expect("write");
    println!(
        "{} clips, {frames} frames, {wall:.1} s wall on {slots} slots",
        rows.len()
    );
    task.finished().await;
}
