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
use gpu_nn::kernels::NnRuntime;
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
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("the kernel runtime"));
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

/// The host-side cost of one `learn` and one `localize` call (each waits for its stream, so this
/// is the wall time of a call as the video service sees it): the median of 200 calls after a
/// warm-up, on 1280 x 720 noise with a grid of targets.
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
