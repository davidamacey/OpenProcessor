//! The device backend against the host emulation, on the shipped configuration and the synthetic
//! frames of the host tests: the same targets learned, then followed through a moved frame, must
//! come out of both within the kernels' tolerances.
//!
//! Pending wave run: needs a card and `CUDAKIT_REQUIRE_GPU=1`, cudakit's switch for tests that touch
//! a shared device (without it every test returns at once).
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_track --features gpu-tests --test device -- --nocapture`

mod common;

use std::path::Path;
use std::sync::Arc;

use common::{background, render};
use cudakit::Options;
use cudakit::cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use gpu_nn::kernels::open_runtime;
use gpu_track::BBox;
use gpu_track::config::TrackerConfig;
use gpu_track::dcf::device::{DcfKernels, FrameView, GpuBackend};
use gpu_track::dcf::{
    CpuBackend, DcfError, DcfParams, Raw, Request, RgbFrame, Update, VisualBackend, search_region,
};

const SHIPPED_CONFIG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../video_engine/configs/tracker_nvdcf_perf.yml"
);
const SIZE: (usize, usize) = (320, 240);

fn params(max_targets: u32) -> DcfParams {
    let mut config =
        TrackerConfig::from_file(Path::new(SHIPPED_CONFIG)).expect("the shipped config reads");
    config.targets.max_targets_per_stream = max_targets;
    DcfParams::from_config(&config).expect("the config selects the correlation filter")
}

/// The kernels and a stream of the same card to upload frames on; `None` without the switch.
fn card() -> Option<(Arc<DcfKernels>, Arc<CudaStream>)> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return None;
    }
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    let stream = runtime
        .gpu()
        .context()
        .new_stream()
        .expect("a stream for the uploads");
    let shared = Arc::new(DcfKernels::load(runtime).expect("the track area"));
    Some((shared, stream))
}

/// A frame uploaded to the card, and the view of it the backend takes.
struct Uploaded {
    _data: CudaSlice<u8>,
    view: FrameView,
}

fn upload(stream: &Arc<CudaStream>, frame: &RgbFrame) -> Uploaded {
    let data = stream.clone_htod(frame.data()).expect("upload");
    stream.synchronize().expect("synchronize");
    let ptr = {
        let (ptr, _guard) = data.device_ptr(stream);
        ptr
    };
    // SAFETY: `ptr` addresses the `3 * width * height` bytes `data` holds; `data` is kept in the
    // returned value, so they stay allocated, and nothing writes them again.
    let view = unsafe { FrameView::from_device(ptr, SIZE.0, SIZE.1) };
    Uploaded { _data: data, view }
}

fn object(left: f32, top: f32) -> BBox {
    BBox::new(left, top, 60.0, 44.0)
}

fn near(a: f32, b: f32, tol: f32, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: device {a}, host {b}");
}

fn same(device: &Raw, host: &Raw) -> f32 {
    near(device.displacement.0, host.displacement.0, 0.02, "dx");
    near(device.displacement.1, host.displacement.1, 0.02, "dy");
    near(device.peak, host.peak, 1e-3, "peak");
    assert_eq!(device.map.len(), host.map.len());
    device
        .map
        .iter()
        .zip(&host.map)
        .map(|(d, h)| (d - h).abs())
        .fold(0.0, f32::max)
}

/// Three targets that move by different steps between frames, as `(id, texture, box)` per frame.
fn scene(frame: usize) -> [(u64, u64, BBox); 3] {
    let k = frame as f32;
    [
        (1, 7, object(40.0 + 3.0 * k, 50.0 + 2.0 * k)),
        (2, 8, object(150.0 - 4.0 * k, 100.0 + k)),
        (3, 9, object(220.0, 150.0 - 3.0 * k)),
    ]
}

fn frame_of(frame: usize) -> RgbFrame {
    let objects: Vec<(BBox, u64)> = scene(frame).iter().map(|&(_, t, b)| (b, t)).collect();
    render(&background(SIZE.0, SIZE.1), SIZE, &objects)
}

fn updates(frame: usize) -> Vec<Update> {
    scene(frame)
        .iter()
        .map(|&(id, _, b)| Update {
            id,
            region: search_region(&b, 1.0),
        })
        .collect()
}

#[test]
fn the_device_backend_follows_the_host_through_learns_and_moved_frames() {
    let Some((shared, stream)) = card() else {
        return;
    };
    let mut device = GpuBackend::new(&shared, params(8)).expect("the device backend");
    let mut host = CpuBackend::new(params(8));
    let mut worst = 0.0_f32;
    for step in 0..4 {
        let (here, next) = (frame_of(step), frame_of(step + 1));
        let (here_dev, next_dev) = (upload(&stream, &here), upload(&stream, &next));
        device
            .learn(&here_dev.view, &updates(step))
            .expect("device learns");
        host.learn(&here, &updates(step)).expect("host learns");
        // where each target was when learned: its search region on the next frame
        let asks: Vec<Request> = updates(step)
            .iter()
            .map(|u| Request {
                id: u.id,
                region: u.region,
            })
            .collect();
        let on_device = device
            .localize(&next_dev.view, &asks)
            .expect("device localizes");
        let on_host = host.localize(&next, &asks).expect("host localizes");
        for (d, h) in on_device.iter().zip(&on_host) {
            let (d, h) = (d.as_ref().expect("a filter"), h.as_ref().expect("a filter"));
            worst = worst.max(same(d, h));
            assert!(d.peak > 0.0, "a learned target has a response");
        }
    }
    eprintln!("largest difference of a response map sample: {worst:e}");
    assert!(worst < 1e-5, "response maps differ by {worst}");
    assert_eq!(device.held(), 3);
}

#[test]
fn a_target_without_a_filter_or_off_the_frame_is_not_localized_and_slots_come_back() {
    let Some((shared, stream)) = card() else {
        return;
    };
    let mut device = GpuBackend::new(&shared, params(2)).expect("the device backend");
    let frame = upload(&stream, &frame_of(0));
    let learn = |device: &mut GpuBackend, id: u64, left: f32| {
        device.learn(
            &frame.view,
            &[Update {
                id,
                region: search_region(&object(left, 60.0), 1.0),
            }],
        )
    };
    let ask = |device: &mut GpuBackend, id: u64, left: f32| {
        device
            .localize(
                &frame.view,
                &[Request {
                    id,
                    region: search_region(&object(left, 60.0), 1.0),
                }],
            )
            .expect("localizes")
            .remove(0)
    };
    assert!(ask(&mut device, 1, 40.0).is_none(), "no filter yet");
    learn(&mut device, 1, 40.0).expect("first");
    learn(&mut device, 2, 150.0).expect("second");
    assert!(ask(&mut device, 1, 40.0).is_some());
    assert!(
        ask(&mut device, 1, 4000.0).is_none(),
        "a region off the frame"
    );
    let full = learn(&mut device, 3, 220.0).expect_err("two slots only");
    assert!(
        full.to_string()
            .contains(&DcfError::Capacity { capacity: 2 }.to_string()),
        "{full}"
    );
    device.forget(&[1]);
    assert_eq!(device.held(), 1);
    learn(&mut device, 3, 220.0).expect("the freed slot is reused");
    assert_eq!(device.held(), 2);
}

/// What the backend answered through four learns and four moved frames, one line per answer:
/// the bits of the displacement and the peak, and a hash of the bits of the response map.
fn recorded_answers(shared: &Arc<DcfKernels>, stream: &Arc<CudaStream>) -> Vec<String> {
    let mut device = GpuBackend::new(shared, params(8)).expect("the device backend");
    let mut lines = Vec::new();
    for step in 0..4 {
        let (here, next) = (
            upload(stream, &frame_of(step)),
            upload(stream, &frame_of(step + 1)),
        );
        device
            .learn(&here.view, &updates(step))
            .expect("device learns");
        let asks: Vec<Request> = updates(step)
            .iter()
            .map(|u| Request {
                id: u.id,
                region: u.region,
            })
            .collect();
        let answers = device
            .localize(&next.view, &asks)
            .expect("device localizes");
        for (ask, raw) in asks.iter().zip(&answers) {
            let raw = raw.as_ref().expect("a filter");
            let hash = raw.map.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
                (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
            });
            lines.push(format!(
                "step {step} id {} dx {:08x} dy {:08x} peak {:08x} map {hash:016x}",
                ask.id,
                raw.displacement.0.to_bits(),
                raw.displacement.1.to_bits(),
                raw.peak.to_bits()
            ));
        }
    }
    lines
}

/// The answers are those the backend gave before its calls stopped tracking buffers with events:
/// the same kernels on the same inputs, so every bit equal. `OP_TRACK_GOLDEN=write` records them
/// again (only after a change of the kernels or of the scene).
#[test]
fn the_answers_equal_the_recorded_ones_bit_for_bit() {
    let Some((shared, stream)) = card() else {
        return;
    };
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/device_answers.txt");
    let now = recorded_answers(&shared, &stream).join("\n") + "\n";
    if std::env::var_os("OP_TRACK_GOLDEN").is_some_and(|v| v == "write") {
        std::fs::write(&path, &now).expect("the answers are written");
        return;
    }
    let recorded = std::fs::read_to_string(&path).expect("the recorded answers");
    assert_eq!(now, recorded, "the device answers changed");
}

/// Rounds of one `learn` and one `localize` on three targets, for the driver-call counts below.
/// Does nothing unless `OP_TRACK_ROUNDS` says how many; the parent test runs it under nsys.
#[test]
fn driver_call_rounds() {
    let Some(rounds) = std::env::var("OP_TRACK_ROUNDS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    else {
        return;
    };
    let Some((shared, stream)) = card() else {
        return;
    };
    let mut device = GpuBackend::new(&shared, params(8)).expect("the device backend");
    let frame = upload(&stream, &frame_of(0));
    let asks: Vec<Request> = updates(0)
        .iter()
        .map(|u| Request {
            id: u.id,
            region: u.region,
        })
        .collect();
    for _ in 0..rounds {
        device.learn(&frame.view, &updates(0)).expect("learns");
        device.localize(&frame.view, &asks).expect("localizes");
    }
}

/// The calls of the CUDA driver API a profile counts, by name.
type ApiCalls = std::collections::BTreeMap<String, u64>;

/// Runs [`driver_call_rounds`] in a child under `nsys` and counts its driver API calls
/// (`nsys stats --report cuda_api_sum`); `None` when `nsys` is not installed.
fn driver_calls_of(rounds: usize, scratch: &Path) -> Option<ApiCalls> {
    use std::process::Command;
    let nsys = ["nsys", "/usr/local/cuda/bin/nsys"].into_iter().find(|n| {
        Command::new(n)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })?;
    let report = scratch.join(format!("rounds{rounds}"));
    let run = Command::new(nsys)
        .args([
            "profile",
            "--trace=cuda",
            "--force-overwrite=true",
            "--stats=false",
            "-o",
        ])
        .arg(&report)
        .arg(std::env::current_exe().expect("this test binary"))
        .args(["--exact", "driver_call_rounds", "--nocapture"])
        .env("OP_TRACK_ROUNDS", rounds.to_string())
        .output()
        .expect("nsys runs");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stats = Command::new(nsys)
        .args([
            "stats",
            "--report",
            "cuda_api_sum",
            "--format",
            "csv",
            "--force-export=true",
        ])
        .arg(report.with_extension("nsys-rep"))
        .output()
        .expect("nsys stats runs");
    let text = String::from_utf8_lossy(&stats.stdout);
    let mut calls = ApiCalls::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(',').map(|f| f.trim_matches('"')).collect();
        if let (Some(count), Some(name)) = (fields.get(2), fields.last())
            && let Ok(count) = count.parse::<u64>()
        {
            calls.insert((*name).to_owned(), count);
        }
    }
    assert!(!calls.is_empty(), "no API calls in the profile: {text}");
    Some(calls)
}

/// Calls per round of `name`, from a short and a long run (the setup cancels out).
fn per_round(short: &ApiCalls, long: &ApiCalls, name: &str, extra_rounds: usize) -> f64 {
    let at = |c: &ApiCalls| {
        c.iter()
            .filter(|(k, _)| k.starts_with(name))
            .map(|(_, v)| *v)
            .sum::<u64>()
    };
    (at(long) as f64 - at(short) as f64) / extra_rounds as f64
}

/// A steady-state round (one learn, one localize) creates no event and makes the host wait for the
/// stream once: the localize's read. A learn returns with its work queued; each call records one
/// event after its upload and the next call waits for that event only, before it writes the
/// pinned block again.
///
/// Counts, not times: the driver API calls of a short and of a long run are compared, so the
/// setup (module load, the first allocations) cancels out. Needs `nsys` and a card.
#[test]
fn a_steady_state_round_creates_no_event_and_waits_for_its_stream_once() {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return;
    }
    let scratch = std::env::temp_dir().join(format!("op-track-calls-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("a scratch folder");
    let (short, long) = (driver_calls_of(5, &scratch), driver_calls_of(45, &scratch));
    std::fs::remove_dir_all(&scratch).ok();
    let (Some(short), Some(long)) = (short, long) else {
        eprintln!("skipping: nsys is not installed");
        return;
    };
    let rate = |name: &str| per_round(&short, &long, name, 40);
    eprintln!(
        "per round: create {} destroy {} record {} wait {} sync {} event sync {} htod {} dtoh {} launches {}",
        rate("cuEventCreate"),
        rate("cuEventDestroy"),
        rate("cuEventRecord"),
        rate("cuStreamWaitEvent"),
        rate("cuStreamSynchronize"),
        rate("cuEventSynchronize"),
        rate("cuMemcpyHtoDAsync"),
        rate("cuMemcpyDtoHAsync"),
        rate("cuLaunchKernel"),
    );
    for name in ["cuEventCreate", "cuEventDestroy", "cuStreamWaitEvent"] {
        assert!(
            rate(name) == 0.0,
            "{name}: {} per round, want none",
            rate(name)
        );
    }
    assert!(rate("cuEventRecord") <= 2.0, "one record per upload");
    // two are ours (one per upload); cudarc's pinned-slice accessors make four more, on events
    // that were never recorded, which return at once
    assert!(rate("cuEventSynchronize") <= 6.0, "one wait per upload");
    assert!(
        rate("cuStreamSynchronize") <= 1.0,
        "only the localize waits for its stream"
    );
    assert!(rate("cuMemcpyHtoDAsync") <= 2.0, "one upload per call");
    assert!(rate("cuMemcpyDtoHAsync") <= 1.0, "one read per round");
}

/// Learns that follow each other with no wait between them, each of its own frame and boxes,
/// leave the filters the host emulation's learns leave: no upload overwrites the pinned block
/// while an earlier copy still reads it. The calls only queue, so the only wait is the event of
/// each copy; the fence recorded on the backend's stream after the last learn is what the
/// frame's next writer waits for.
#[test]
fn learns_back_to_back_never_rewrite_the_upload_block_under_a_copy() {
    let Some((shared, stream)) = card() else {
        return;
    };
    let mut device = GpuBackend::new(&shared, params(8)).expect("the device backend");
    let mut host = CpuBackend::new(params(8));
    let frames: Vec<RgbFrame> = (0..24).map(frame_of).collect();
    let on_card: Vec<Uploaded> = frames.iter().map(|f| upload(&stream, f)).collect();
    for (step, (frame, card_frame)) in frames.iter().zip(&on_card).enumerate() {
        device
            .learn(&card_frame.view, &updates(step))
            .expect("device learns");
        host.learn(frame, &updates(step)).expect("host learns");
    }
    let fence = device
        .stream()
        .record_event(None)
        .expect("an event after the last learn");
    fence.synchronize().expect("the fence completes");
    assert!(fence.is_complete());
    let last = frames.len();
    let (next, next_card) = (frame_of(last), upload(&stream, &frame_of(last)));
    let asks: Vec<Request> = updates(last - 1)
        .iter()
        .map(|u| Request {
            id: u.id,
            region: u.region,
        })
        .collect();
    let on_device = device
        .localize(&next_card.view, &asks)
        .expect("device localizes");
    let on_host = host.localize(&next, &asks).expect("host localizes");
    let worst = on_device
        .iter()
        .zip(&on_host)
        .map(|(d, h)| same(d.as_ref().expect("a filter"), h.as_ref().expect("a filter")))
        .fold(0.0, f32::max);
    assert!(worst < 1e-5, "response maps differ by {worst}");
}

/// The host-side cost of one `learn` and one `localize` call (a learn only queues its work and a
/// localize waits for its stream, so the learn's device time shows up in the localize that
/// follows it, as the video service sees it): the median of 200 calls after a warm-up, on
/// 1280 x 720 noise with a grid of targets.
///
/// A measurement, not a check: it returns at once unless `OP_TRACK_BENCH=1` is set (and
/// `CUDAKIT_REQUIRE_GPU=1`, as every device test). Run a before and an after build back to back:
/// `OP_TRACK_BENCH=1 CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_track --features gpu-tests --test device -- --nocapture --exact the_device_backend_call_time`
#[test]
fn the_device_backend_call_time() {
    if std::env::var_os("OP_TRACK_BENCH").is_none_or(|v| v != "1") {
        eprintln!("skipping: set OP_TRACK_BENCH=1 to time the calls");
        return;
    }
    let Some((shared, stream)) = card() else {
        return;
    };
    let big = (1280, 720);
    let data = background(big.0, big.1);
    let uploaded = stream.clone_htod(&data).expect("upload");
    stream.synchronize().expect("synchronize");
    let ptr = {
        let (ptr, _guard) = uploaded.device_ptr(&stream);
        ptr
    };
    // SAFETY: `ptr` addresses the `3 * 1280 * 720` bytes `uploaded` holds, kept alive below, and
    // nothing writes them.
    let view = unsafe { FrameView::from_device(ptr, big.0, big.1) };
    for count in [4usize, 16, 64] {
        let mut device = GpuBackend::new(&shared, params(150)).expect("the device backend");
        let regions: Vec<[f32; 4]> = (0..count)
            .map(|i| {
                let (col, row) = ((i % 16) as f32, (i / 16) as f32);
                search_region(
                    &BBox::new(20.0 + 75.0 * col, 20.0 + 60.0 * row, 60.0, 44.0),
                    1.0,
                )
            })
            .collect();
        let updates: Vec<Update> = regions
            .iter()
            .enumerate()
            .map(|(i, r)| Update {
                id: i as u64,
                region: *r,
            })
            .collect();
        let asks: Vec<Request> = regions
            .iter()
            .enumerate()
            .map(|(i, r)| Request {
                id: i as u64,
                region: *r,
            })
            .collect();
        let median = |mut us: Vec<f64>| {
            us.sort_by(f64::total_cmp);
            us[us.len() / 2]
        };
        let (mut learns, mut localizes) = (Vec::new(), Vec::new());
        for round in 0..220 {
            let start = std::time::Instant::now();
            device.learn(&view, &updates).expect("learns");
            let learned = start.elapsed();
            let start = std::time::Instant::now();
            device.localize(&view, &asks).expect("localizes");
            let located = start.elapsed();
            if round >= 20 {
                learns.push(learned.as_secs_f64() * 1e6);
                localizes.push(located.as_secs_f64() * 1e6);
            }
        }
        println!(
            "TRACKHOST targets {count}: learn {:.0} us, localize {:.0} us",
            median(learns),
            median(localizes)
        );
    }
}
