//! The host-side cost of one `learn` and one `localize` call of the device backend (a learn only queues its
//! work and a localize waits for its stream, so the learn's device time shows up in the localize that follows
//! it, as the video service sees it): the median of 200 calls after a warm-up, on 1280 x 720 noise with a grid
//! of targets.
//!
//! A measurement, not a check: a plain `main` (`harness = false`,
//! <https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-harness-field>) that prints times and
//! asserts nothing; it needs `CUDAKIT_REQUIRE_GPU=1`, as every device program. Run a before and an after build
//! back to back:
//! `CUDAKIT_REQUIRE_GPU=1 cargo bench -p gpu_track --features gpu-tests --bench device_call_time`

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[expect(
    dead_code,
    reason = "the bench draws one background; the host tests use the rest of the helpers"
)]
#[path = "../tests/common/mod.rs"]
mod common;

use common::background;
use cudakit::Options;
use cudakit::cudarc::driver::{CudaStream, DevicePtr};
use gpu_nn::kernels::open_runtime;
use gpu_track::BBox;
use gpu_track::config::TrackerConfig;
use gpu_track::dcf::device::{DcfKernels, FrameView, GpuBackend};
use gpu_track::dcf::{DcfParams, Request, Update, VisualBackend, search_region};

const SHIPPED_CONFIG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../video_engine/configs/tracker_nvdcf_perf.yml"
);
const WARM_UP_ROUNDS: usize = 20;
const ROUNDS: usize = 220;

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

fn median(mut us: Vec<f64>) -> f64 {
    us.sort_by(f64::total_cmp);
    us[us.len() / 2]
}

fn main() {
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
        let (mut learns, mut localizes) = (Vec::new(), Vec::new());
        for round in 0..ROUNDS {
            let start = Instant::now();
            device.learn(&view, &updates).expect("learns");
            let learned = start.elapsed();
            let start = Instant::now();
            device.localize(&view, &asks).expect("localizes");
            let located = start.elapsed();
            if round >= WARM_UP_ROUNDS {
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
