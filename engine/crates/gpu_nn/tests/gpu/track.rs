//! The `track` area on a real device: the six kernels chained as the visual tracker runs them,
//! each stage against the f64 oracle under the kernel's row of `engine/kernels/tolerances.toml`.
//! Pending wave run, as `main.rs` says.

use cudakit::Error;
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::track::{Batch, DeviceFrame, StateMut, StateRef, Track};
use gpu_nn::reference::track::{
    FeatureShape, FilterState, Frame, constants, desired_spectrum, features, fft2, peaks, respond,
    train, twiddles, update_weights, window,
};

use crate::common::{cmp32, passes, round32, values};
use crate::device::open;

const SIZE: (usize, usize) = (96, 64);
const N: usize = 16;
const SLOTS: [u32; 4] = [0, 1, 2, 3];
const RATES: [f32; 8] = [1.0; 8];
const BOXES: [f32; 16] = [
    28.0, 12.0, 34.0, 38.0, -10.0, -6.0, 40.0, 30.0, 70.0, 40.0, 50.0, 40.0, 0.0, 0.0, 96.0, 64.0,
];

fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| f64::from(*x)).collect()
}

/// A frame of noise, and the same frame rolled by `(3, 2)` pixels.
fn frames() -> (Vec<u8>, Vec<u8>) {
    let (w, h) = SIZE;
    let base: Vec<u8> = values(w * h * 3, 77, 0.0, 255.0)
        .iter()
        .map(|v| *v as u8)
        .collect();
    let mut rolled = vec![0u8; base.len()];
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = ((x + w - 3) % w, (y + h - 2) % h);
            rolled[(y * w + x) * 3..(y * w + x) * 3 + 3]
                .copy_from_slice(&base[(sy * w + sx) * 3..(sy * w + sx) * 3 + 3]);
        }
    }
    (base, rolled)
}

/// What the chain produced, stage by stage (host vectors).
struct Stages {
    features: Vec<f32>,
    a: Vec<f32>,
    lambda: Vec<f32>,
    weights: Vec<f32>,
    resp: Vec<f32>,
    peak: Vec<f32>,
}

fn setup() -> (FeatureShape, Batch) {
    let shape = FeatureShape {
        targets: 4,
        n: N,
        use_cn: true,
        use_hog: true,
    };
    let batch = Batch {
        targets: 4,
        channels: shape.channels(),
        n: N,
    };
    (shape, batch)
}

#[expect(
    clippy::too_many_lines,
    reason = "one chain of six launches read top to bottom; splitting it would hide the order"
)]
/// The chain on the device: learn from `base`, then locate the targets in `rolled`.
fn on_device(rt: &NnRuntime, (base, rolled): (&[u8], &[u8])) -> Result<Stages, Error> {
    let k = Track::load(rt)?;
    let stream = rt.stream();
    let (shape, batch) = setup();
    let channels = batch.channels;
    let (consts, win, tw, y) = (
        constants(),
        window(N, -0.2),
        twiddles(N),
        desired_spectrum(N, 0.75),
    );
    let spectra = 4 * channels * N * N * 2;
    let (dboxes, dconsts, dwin, dtw, dy) = (
        stream.clone_htod(&BOXES)?,
        stream.clone_htod(&consts)?,
        stream.clone_htod(&win)?,
        stream.clone_htod(&tw)?,
        stream.clone_htod(&y)?,
    );
    let (dslots, drates) = (stream.clone_htod(&SLOTS)?, stream.clone_htod(&RATES)?);
    let (dbase, drolled) = (stream.clone_htod(base)?, stream.clone_htod(rolled)?);
    let (vbase, vrolled) = (dbase.as_view(), drolled.as_view());
    let frame = |data| DeviceFrame {
        data,
        width: SIZE.0,
        height: SIZE.1,
        pitch: SIZE.0 * 3,
    };
    let (vboxes, vconsts, vwin, vtw) = (
        dboxes.as_view(),
        dconsts.as_view(),
        dwin.as_view(),
        dtw.as_view(),
    );
    let mut x = stream.alloc_zeros::<f32>(spectra)?;
    k.features(
        stream,
        frame(&vbase),
        (&vboxes, (&vconsts, &vwin)),
        &shape,
        &mut x.as_view_mut(),
    )?;
    let features = stream.clone_dtoh(&x)?;
    k.fft2(stream, &mut x.as_view_mut(), &vtw, (4 * channels, N), false)?;
    let mut a = stream.alloc_zeros::<f32>(4 * channels * N * N * 2)?;
    let mut b = stream.alloc_zeros::<f32>(4 * channels * N * N)?;
    let mut lambda = stream.alloc_zeros::<f32>(4 * channels)?;
    let mut weights = stream.alloc_zeros::<f32>(4 * channels)?;
    k.train(
        stream,
        batch,
        (&x.as_view(), &dy.as_view()),
        (&dslots.as_view(), &drates.as_view()),
        StateMut {
            a: &mut a.as_view_mut(),
            b: &mut b.as_view_mut(),
            lambda: &mut lambda.as_view_mut(),
        },
        0.01,
    )?;
    let (av, bv, lv) = (a.as_view(), b.as_view(), lambda.as_view());
    let state = StateRef {
        a: &av,
        b: &bv,
        lambda: &lv,
    };
    k.weights(
        stream,
        batch,
        (&x.as_view(), state),
        (&dslots.as_view(), &drates.as_view()),
        &mut weights.as_view_mut(),
    )?;
    let mut x2 = stream.alloc_zeros::<f32>(spectra)?;
    k.features(
        stream,
        frame(&vrolled),
        (&vboxes, (&vconsts, &vwin)),
        &shape,
        &mut x2.as_view_mut(),
    )?;
    k.fft2(
        stream,
        &mut x2.as_view_mut(),
        &vtw,
        (4 * channels, N),
        false,
    )?;
    let mut resp = stream.alloc_zeros::<f32>(4 * N * N * 2)?;
    k.respond(
        stream,
        batch,
        (&x2.as_view(), &dslots.as_view()),
        (state, &weights.as_view()),
        &mut resp.as_view_mut(),
    )?;
    k.fft2(stream, &mut resp.as_view_mut(), &vtw, (4, N), true)?;
    let mut peak = stream.alloc_zeros::<f32>(16)?;
    k.peak(stream, (4, N), &resp.as_view(), &mut peak.as_view_mut())?;
    Ok(Stages {
        features,
        a: stream.clone_dtoh(&a)?,
        lambda: stream.clone_dtoh(&lambda)?,
        weights: stream.clone_dtoh(&weights)?,
        resp: stream.clone_dtoh(&resp)?,
        peak: stream.clone_dtoh(&peak)?,
    })
}

/// The same chain in f64 on the host.
fn on_host((base, rolled): (&[u8], &[u8])) -> Stages64 {
    let (shape, _) = setup();
    let channels = shape.channels();
    let (consts, win, tw) = (constants(), window(N, -0.2), wide(&twiddles(N)));
    let y = wide(&desired_spectrum(N, 0.75));
    let mut x1: Vec<f64> = features(&view(base), &BOXES, (&consts, &win), &shape);
    let features_o = x1.clone();
    fft2(&mut x1, &tw, N, false);
    let mut state = FilterState::<f64>::new(4, channels, N);
    train(&mut state, (&x1, &y), (&SLOTS, &RATES), 0.01);
    update_weights(&mut state, &x1, (&SLOTS, &RATES));
    let mut x2: Vec<f64> = features(&view(rolled), &BOXES, (&consts, &win), &shape);
    fft2(&mut x2, &tw, N, false);
    let mut resp = respond(&state, &x2, &SLOTS);
    fft2(&mut resp, &tw, N, true);
    let peak = peaks(&resp, 4, N);
    Stages64 {
        features: features_o,
        a: state.a,
        lambda: state.lambda,
        weights: state.weights,
        resp,
        peak,
    }
}

struct Stages64 {
    features: Vec<f64>,
    a: Vec<f64>,
    lambda: Vec<f64>,
    weights: Vec<f64>,
    resp: Vec<f64>,
    peak: Vec<f64>,
}

fn view(data: &[u8]) -> Frame<'_> {
    Frame {
        data,
        width: SIZE.0,
        height: SIZE.1,
        pitch: SIZE.0 * 3,
    }
}

#[test]
fn the_tracker_kernels_chained_match_the_oracle_and_follow_a_shift_on_the_device()
-> Result<(), Error> {
    let Some(rt) = open()? else {
        return Ok(());
    };
    let (base, rolled) = frames();
    let device = on_device(&rt, (&base, &rolled))?;
    let host = on_host((&base, &rolled));
    let judge = |kernel: &str, case: &str, got: &[f32], want: &[f64]| {
        passes(kernel, case, &cmp32(got, &round32(want.iter().copied())));
    };
    judge(
        "track_features_f32",
        "4 regions on the device",
        &device.features,
        &host.features,
    );
    judge("track_train_f32", "A on the device", &device.a, &host.a);
    judge(
        "track_train_f32",
        "lambda on the device",
        &device.lambda,
        &host.lambda,
    );
    judge(
        "track_weights_f32",
        "weights on the device",
        &device.weights,
        &host.weights,
    );
    judge(
        "track_respond_f32",
        "response map on the device",
        &device.resp,
        &host.resp,
    );
    // The peak position is a decision: the maps agree to the row, so a one-sample difference would
    // be a tie. The first target is the frame's shift of (3, 2) over a 34 x 38 region.
    judge(
        "track_peak_f32",
        "peaks on the device",
        &device.peak,
        &host.peak,
    );
    let (dx, dy) = (
        device.peak[0] * BOXES[2] / N as f32,
        device.peak[1] * BOXES[3] / N as f32,
    );
    assert!(
        (dx - 3.0).abs() < 1.0 && (dy - 2.0).abs() < 1.0,
        "found ({dx}, {dy}), moved (3, 2)"
    );
    Ok(())
}
