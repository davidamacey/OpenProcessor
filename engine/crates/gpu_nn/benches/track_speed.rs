//! The time of each `track` kernel alone (card P7.4, lane track speed): the median of 50 samples
//! after a warm-up, each sample the CUDA events around several launches, one line per kernel and
//! batch shape.
//!
//! A measurement, not a check: a plain `main` (`harness = false`,
//! <https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-harness-field>) that prints times and
//! asserts nothing; it needs `CUDAKIT_REQUIRE_GPU=1`, as every device program. Run a before and an after build
//! of the kernels back to back, several times, on a card nothing else uses:
//! `CUDAKIT_REQUIRE_GPU=1 cargo bench -p gpu_nn --features kernels --bench track_speed`

use std::sync::Arc;

use cudakit::cudarc::driver::sys::CUevent_flags;
use cudakit::cudarc::driver::{CudaSlice, CudaStream, CudaView};
use cudakit::{Error, Options};
use gpu_nn::kernels::track::{Batch, DeviceFrame, StateMut, StateRef, Track};
use gpu_nn::kernels::{NnRuntime, open_runtime};
use gpu_nn::reference::track::{FeatureShape, constants, desired_spectrum, twiddles, window};

#[expect(
    dead_code,
    reason = "the bench draws values with `values`; the numerics tests use the rest of the helpers"
)]
#[path = "../tests/common/mod.rs"]
mod common;

use common::values;

/// A device runtime for the kernels; a failure unless `CUDAKIT_REQUIRE_GPU=1`.
fn open() -> Result<Arc<NnRuntime>, Error> {
    gpu_parity::inputs::require_gpu_switch();
    Ok(Arc::new(open_runtime(0, Options::default())?))
}

const WARM_UP: usize = 10;
const SAMPLES: usize = 50;
const LAUNCHES_PER_SAMPLE: usize = 8;
const SIZE: (usize, usize) = (1280, 720);

/// `(targets, n, use_cn, use_hog)`: the shipped configuration (`tracker_nvdcf_perf.yml`: colour
/// names, level 2, a 16-sample side) at a few batch sizes, and the widest shape (colour names and
/// gradients, a 32-sample side).
type Shape = (usize, usize, bool, bool);

/// The name the transform's row carries.
const FFT_NAME: &str = "track_fft2_f32";

const SHAPES: &[Shape] = &[
    (4, 16, true, false),
    (16, 16, true, false),
    (64, 16, true, false),
    (16, 32, true, true),
];

fn median_us(
    stream: &Arc<CudaStream>,
    launch: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<f64, Error> {
    for _ in 0..WARM_UP {
        launch()?;
    }
    stream.synchronize()?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        for _ in 0..LAUNCHES_PER_SAMPLE {
            launch()?;
        }
        let end = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        samples.push(f64::from(start.elapsed_ms(&end)?) * 1000.0 / LAUNCHES_PER_SAMPLE as f64);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[SAMPLES / 2])
}

/// The buffers of one batch shape on the device.
struct Buffers {
    shape: FeatureShape,
    batch: Batch,
    tag: String,
    boxes: CudaSlice<f32>,
    window: CudaSlice<f32>,
    twiddles: CudaSlice<f32>,
    desired: CudaSlice<f32>,
    slots: CudaSlice<u32>,
    rates: CudaSlice<f32>,
    x: CudaSlice<f32>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    lambda: CudaSlice<f32>,
    weights: CudaSlice<f32>,
    resp: CudaSlice<f32>,
    peak: CudaSlice<f32>,
}

impl Buffers {
    fn new(stream: &Arc<CudaStream>, (targets, n, use_cn, use_hog): Shape) -> Result<Self, Error> {
        let shape = FeatureShape {
            targets,
            n,
            use_cn,
            use_hog,
        };
        let channels = shape.channels();
        let boxes: Vec<f32> = (0..targets)
            .flat_map(|t| {
                [
                    (40 + 50 * (t % 20)) as f32,
                    (30 + 40 * (t / 20)) as f32,
                    90.0,
                    70.0,
                ]
            })
            .collect();
        let slots: Vec<u32> = (0..targets as u32).collect();
        let rates: Vec<f32> = (0..targets).flat_map(|_| [0.05f32, 0.1]).collect();
        let spectra = 2 * targets * channels * n * n;
        Ok(Self {
            shape,
            batch: Batch {
                targets,
                channels,
                n,
            },
            tag: format!("targets {targets} channels {channels} n {n}"),
            boxes: stream.clone_htod(&boxes)?,
            window: stream.clone_htod(&window(n, -0.2))?,
            twiddles: stream.clone_htod(&twiddles(n))?,
            desired: stream.clone_htod(&desired_spectrum(n, 0.75))?,
            slots: stream.clone_htod(&slots)?,
            rates: stream.clone_htod(&rates)?,
            x: stream.clone_htod(&values(spectra, 7, -1.0, 1.0))?,
            a: stream.clone_htod(&values(spectra, 8, -1.0, 1.0))?,
            b: stream.clone_htod(&values(spectra / 2, 9, 0.5, 2.0))?,
            lambda: stream.clone_htod(&values(targets * channels, 10, 0.01, 0.1))?,
            weights: stream.clone_htod(&values(targets * channels, 11, 0.0, 0.2))?,
            resp: stream.clone_htod(&values(2 * targets * n * n, 12, -1.0, 1.0))?,
            peak: stream.alloc_zeros::<f32>(4 * targets)?,
        })
    }
}

fn report(buffers: &Buffers, kernel: &str, us: f64) {
    println!("TRACKTIME {} {kernel}: {us:.1} us", buffers.tag);
}

/// The kernels of the frame's first half: features, the transform and the filter update.
fn time_learning(
    (stream, kernels): (&Arc<CudaStream>, &Track),
    (frame, consts): (DeviceFrame<'_>, &CudaView<'_, f32>),
    t: &mut Buffers,
) -> Result<(), Error> {
    let us = median_us(stream, &mut || {
        kernels.features(
            stream,
            frame,
            (&t.boxes.as_view(), (consts, &t.window.as_view())),
            &t.shape,
            &mut t.x.as_view_mut(),
        )
    })?;
    report(t, "track_features_f32", us);
    let (items, n) = (t.batch.targets * t.batch.channels, t.batch.n);
    let us = median_us(stream, &mut || {
        kernels.fft2(
            stream,
            &mut t.x.as_view_mut(),
            &t.twiddles.as_view(),
            (items, n),
            false,
        )
    })?;
    report(t, FFT_NAME, us);
    let us = median_us(stream, &mut || {
        kernels.train(
            stream,
            t.batch,
            (&t.x.as_view(), &t.desired.as_view()),
            (&t.slots.as_view(), &t.rates.as_view()),
            StateMut {
                a: &mut t.a.as_view_mut(),
                b: &mut t.b.as_view_mut(),
                lambda: &mut t.lambda.as_view_mut(),
            },
            0.01,
        )
    })?;
    report(t, "track_train_f32", us);
    Ok(())
}

/// The kernels of the localising half: response, channel weights and peak.
fn time_localising(
    (stream, kernels): (&Arc<CudaStream>, &Track),
    t: &mut Buffers,
) -> Result<(), Error> {
    let state = StateRef {
        a: &t.a.as_view(),
        b: &t.b.as_view(),
        lambda: &t.lambda.as_view(),
    };
    let us = median_us(stream, &mut || {
        kernels.respond(
            stream,
            t.batch,
            (&t.x.as_view(), &t.slots.as_view()),
            (state, &t.weights.as_view()),
            &mut t.resp.as_view_mut(),
        )
    })?;
    report(t, "track_respond_f32", us);
    let us = median_us(stream, &mut || {
        kernels.weights(
            stream,
            t.batch,
            (&t.x.as_view(), state),
            (&t.slots.as_view(), &t.rates.as_view()),
            &mut t.weights.as_view_mut(),
        )
    })?;
    report(t, "track_weights_f32", us);
    let (targets, n) = (t.batch.targets, t.batch.n);
    let us = median_us(stream, &mut || {
        kernels.peak(
            stream,
            (targets, n),
            &t.resp.as_view(),
            &mut t.peak.as_view_mut(),
        )
    })?;
    report(t, "track_peak_f32", us);
    Ok(())
}

fn main() -> Result<(), Error> {
    let rt = open()?;
    let kernels = Track::load(&rt)?;
    let stream = rt.stream();
    let frame_bytes: Vec<u8> = values(SIZE.0 * SIZE.1 * 3, 5, 0.0, 255.0)
        .iter()
        .map(|v| *v as u8)
        .collect();
    let dframe = stream.clone_htod(&frame_bytes)?;
    let dconsts = stream.clone_htod(&constants())?;
    let frame = DeviceFrame {
        data: &dframe.as_view(),
        width: SIZE.0,
        height: SIZE.1,
        pitch: SIZE.0 * 3,
    };
    for &shape in SHAPES {
        let mut buffers = Buffers::new(stream, shape)?;
        time_learning(
            (stream, &kernels),
            (frame, &dconsts.as_view()),
            &mut buffers,
        )?;
        time_localising((stream, &kernels), &mut buffers)?;
    }
    Ok(())
}
