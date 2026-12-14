//! The device backend against the host emulation, on the shipped configuration and the synthetic
//! frames of the host tests: the same targets learned, then followed through a moved frame, must
//! come out of both within the kernels' tolerances.
//!
//! Pending wave run: needs a card and `CUDAKIT_REQUIRE_GPU=1`, cudakit's switch for tests that touch
//! a shared device (without it every test returns at once).
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_track --features gpu-tests --test device -- --nocapture`

mod common;

use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

use common::{background, render};
use cudakit::Options;
use cudakit::cudarc::driver::{CudaSlice, CudaStream, DevicePtr, result};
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

/// The kernels and a stream of the same card to upload frames on; a failure without the switch.
fn card() -> (Arc<DcfKernels>, Arc<CudaStream>) {
    gpu_parity::inputs::require_gpu_switch();
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    let stream = runtime
        .gpu()
        .context()
        .new_stream()
        .expect("a stream for the uploads");
    let shared = Arc::new(DcfKernels::load(runtime).expect("the track area"));
    (shared, stream)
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
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_device_backend_follows_the_host_through_learns_and_moved_frames() {
    let (shared, stream) = card();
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
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_target_without_a_filter_or_off_the_frame_is_not_localized_and_slots_come_back() {
    let (shared, stream) = card();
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
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_answers_equal_the_recorded_ones_bit_for_bit() {
    let (shared, stream) = card();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/device_answers.txt");
    let now = recorded_answers(&shared, &stream).join("\n") + "\n";
    if gpu_parity::inputs::optional("OP_TRACK_GOLDEN").is_some_and(|v| v == "write") {
        std::fs::write(&path, &now).expect("the answers are written");
        return;
    }
    let recorded = std::fs::read_to_string(&path).expect("the recorded answers");
    assert_eq!(now, recorded, "the device answers changed");
}

/// Rounds of one `learn` and one `localize` on three targets, for the driver-call counts below.
/// The child of `a_steady_state_round_creates_no_event_and_waits_for_its_stream_once`: that test runs it
/// under nsys with `OP_TRACK_ROUNDS` set, so it is not run on its own (the device runner leaves it out by
/// name); run without the count it fails as a missing input.
#[test]
#[ignore = "child of a_steady_state_round_creates_no_event_and_waits_for_its_stream_once, run by it under nsys"]
fn driver_call_rounds() {
    let rounds: usize = gpu_parity::inputs::required(
        "OP_TRACK_ROUNDS",
        "the number of rounds the parent test asks of this child",
    )
    .parse()
    .expect("OP_TRACK_ROUNDS is a number");
    let (shared, stream) = card();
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
        .args([
            "--exact",
            "driver_call_rounds",
            "--include-ignored",
            "--nocapture",
        ])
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
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_steady_state_round_creates_no_event_and_waits_for_its_stream_once() {
    gpu_parity::inputs::require_gpu_switch();
    let scratch = std::env::temp_dir().join(format!("op-track-calls-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("a scratch folder");
    let (short, long) = (driver_calls_of(5, &scratch), driver_calls_of(45, &scratch));
    std::fs::remove_dir_all(&scratch).ok();
    let (Some(short), Some(long)) = (short, long) else {
        panic!("missing input nsys: the Nsight Systems command line tool, on the PATH");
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
    let exactly = |name: &str, want: f64, why: &str| {
        assert!(
            (rate(name) - want).abs() < 0.05,
            "{name}: {} per round, want {want} ({why})",
            rate(name)
        );
    };
    exactly("cuEventRecord", 2.0, "one record per upload");
    // Two waits are the guard's, one before each upload that follows a copy (the learn's waits for
    // the localize's of the round before, the localize's for the learn's). The other four are
    // cudarc's pinned-slice accessors, one for each `as_mut_slice` of the two uploads and of the
    // read and one `as_slice` of the read, on events that were never recorded, so they return at
    // once; the count is exact for the pinned cudakit-cudarc 0.19.10, and a new version that
    // changes it must be looked at, not tolerated.
    exactly(
        "cuEventSynchronize",
        6.0,
        "2 guard waits and 4 accessor waits",
    );
    exactly(
        "cuStreamSynchronize",
        1.0,
        "only the localize waits for its stream",
    );
    exactly("cuMemcpyHtoDAsync", 2.0, "one upload per call");
    exactly("cuMemcpyDtoHAsync", 1.0, "one read per round");
}

/// Learns that follow each other with no wait between them, each of its own frame and boxes,
/// leave the filters the host emulation's learns leave: no upload overwrites the pinned block
/// while an earlier copy still reads it. The calls only queue, so the only wait is the event of
/// each copy; the fence recorded on the backend's stream after the last learn is what the
/// frame's next writer waits for.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn learns_back_to_back_never_rewrite_the_upload_block_under_a_copy() {
    let (shared, stream) = card();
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

/// Holds a stream back, on the device, until the gate opens: a host function that blocks on the
/// gate (CUDA Driver API, `cuLaunchHostFunc`: the stream runs nothing after it until it returns;
/// the function makes no CUDA call). It gives up after 30 s so a failing test cannot hang.
struct Gate(Mutex<bool>, Condvar);

/// How long a test waits to see that a call is still blocked.
const BLOCKED: Duration = Duration::from_millis(300);

#[expect(
    unsafe_code,
    reason = "the host function a stream runs behind the gate"
)]
unsafe extern "C" fn wait_for_gate(arg: *mut c_void) {
    // SAFETY: `arg` is the `Arc<Gate>` raw pointer `hold_back` made for exactly this call.
    let gate = unsafe { Arc::from_raw(arg.cast::<Gate>()) };
    let open = gate.0.lock().expect("gate");
    let _ = gate
        .1
        .wait_timeout_while(open, Duration::from_secs(30), |open| !*open);
}

#[expect(unsafe_code, reason = "queues a host function on the stream")]
fn hold_back(stream: &CudaStream) -> Arc<Gate> {
    let gate = Arc::new(Gate(Mutex::new(false), Condvar::new()));
    // SAFETY: the host function takes back the `Arc` raw pointer made here, once.
    unsafe {
        result::stream::launch_host_function(
            stream.cu_stream(),
            wait_for_gate,
            Arc::into_raw(Arc::clone(&gate)).cast_mut().cast(),
        )
    }
    .expect("hold the stream back");
    gate
}

fn open_gate(gate: &Gate) {
    *gate.0.lock().expect("gate") = true;
    gate.1.notify_all();
}

/// A learn whose copy has not run yet, because its stream is held back, keeps the next learn from
/// writing the pinned upload block: the next call blocks in the guard until the copy has run, and
/// the filters both learns leave are the host emulation's. A guard that does not wait lets the
/// second call return at once, whatever the size of the copy.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_learn_waits_for_the_copy_that_reads_the_pinned_block_before_it_writes_it_again() {
    let (shared, stream) = card();
    let mut device = GpuBackend::new(&shared, params(8)).expect("the device backend");
    let mut host = CpuBackend::new(params(8));
    let (first, second) = (frame_of(0), frame_of(1));
    let (first_card, second_card) = (upload(&stream, &first), upload(&stream, &second));
    let gate = hold_back(device.stream());
    device
        .learn(&first_card.view, &updates(0))
        .expect("the first learn only queues");
    let (told, blocked) = mpsc::channel();
    let view = second_card.view;
    let learning = std::thread::spawn(move || {
        device.learn(&view, &updates(1)).expect("the second learn");
        told.send(()).expect("report");
        device
    });
    assert!(
        blocked.recv_timeout(BLOCKED).is_err(),
        "the second learn returned while the first one's copy was still queued"
    );
    open_gate(&gate);
    blocked
        .recv_timeout(Duration::from_secs(30))
        .expect("the second learn finishes once the copy has run");
    let mut device = learning.join().expect("the thread");
    host.learn(&first, &updates(0)).expect("host learns");
    host.learn(&second, &updates(1)).expect("host learns");
    let next = frame_of(2);
    let next_card = upload(&stream, &next);
    let asks: Vec<Request> = updates(1)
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

/// A call that fails with work queued waits for its stream before it returns the error, so a copy
/// in flight never reads a pinned block the next call writes: with the stream held back, a
/// localize that asks for more targets than the pool holds does not return until the gate opens.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_failed_call_drains_the_stream_before_it_returns() {
    let (shared, stream) = card();
    let mut device = GpuBackend::new(&shared, params(8)).expect("the device backend");
    let learned = upload(&stream, &frame_of(0));
    device
        .learn(&learned.view, &updates(0))
        .expect("device learns");
    device.stream().synchronize().expect("the learn has run");
    let asks: Vec<Request> = vec![
        Request {
            id: updates(0)[0].id,
            region: updates(0)[0].region,
        };
        9
    ];
    let gate = hold_back(device.stream());
    let (told, blocked) = mpsc::channel();
    let view = learned.view;
    let failing = std::thread::spawn(move || {
        let refused = device.localize(&view, &asks);
        told.send(()).expect("report");
        (device, refused)
    });
    assert!(
        blocked.recv_timeout(BLOCKED).is_err(),
        "the failed call returned with its stream still held back"
    );
    open_gate(&gate);
    blocked
        .recv_timeout(Duration::from_secs(30))
        .expect("the failed call returns once the stream has drained");
    let (_device, refused) = failing.join().expect("the thread");
    assert!(refused.is_err(), "nine requests do not fit a pool of eight");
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
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_device_backend_call_time() {
    let _ = gpu_parity::inputs::required("OP_TRACK_BENCH", "1 to time the calls (a measurement)");
    let (shared, stream) = card();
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
