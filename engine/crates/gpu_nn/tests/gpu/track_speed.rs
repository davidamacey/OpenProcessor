//! The time of each `track` kernel alone (card P7.4, lane track speed): the median of 50 samples
//! after a warm-up, each sample the CUDA events around several launches, one line per kernel and
//! batch shape.
//!
//! A measurement, not a check: it returns at once unless `OP_TRACK_BENCH=1` is set (and
//! `CUDAKIT_REQUIRE_GPU=1`, as every device test). Run a before and an after build of the kernels
//! back to back, several times, on a card nothing else uses:
//! `OP_TRACK_BENCH=1 CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture --exact track_speed::the_track_kernels_time_on_the_shipped_shapes`

use std::sync::Arc;

use cudakit::Error;
use cudakit::cudarc::driver::sys::CUevent_flags;
use cudakit::cudarc::driver::{CudaSlice, CudaStream, CudaView};
use gpu_nn::kernels::track::{Batch, DeviceFrame, StateMut, StateRef, Track};
use gpu_nn::reference::track::{FeatureShape, constants, desired_spectrum, twiddles, window};

use crate::common::values;
use crate::device::open;

const WARM_UP: usize = 10;
const SAMPLES: usize = 50;
const LAUNCHES_PER_SAMPLE: usize = 8;
const SIZE: (usize, usize) = (1280, 720);

/// `(targets, n, use_cn, use_hog)`: the shipped configuration (`tracker_nvdcf_perf.yml`: colour
/// names, level 2, a 16-sample side) at a few batch sizes, and the widest shape (colour names and
/// gradients, a 32-sample side).
type Shape = (usize, usize, bool, bool);

/// The name the transform's row carries.
const FFT_NAME: &str = "track_fft_lines_f32 (both passes)";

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

#[test]
fn the_track_kernels_time_on_the_shipped_shapes() -> Result<(), Error> {
    if std::env::var_os("OP_TRACK_BENCH").is_none_or(|value| value != "1") {
        eprintln!("skipping: set OP_TRACK_BENCH=1 to time the kernels");
        return Ok(());
    }
    let Some(rt) = open()? else {
        return Ok(());
    };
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
