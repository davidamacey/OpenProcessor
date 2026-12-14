//! The `track` area on a real device: the six kernels chained as the visual tracker runs them,
//! each stage against the f64 oracle under the kernel's row of `engine/kernels/tolerances.toml`.
//! Pending wave run, as `main.rs` says.

use cudakit::Error;
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::track::{Batch, DeviceFrame, StateMut, StateRef, Track};
use gpu_nn::reference::track::{
    FeatureShape, FilterState, Frame, constants, desired_spectrum, features, fft2, peak_maps,
    peaks, respond, train, twiddles, update_weights, window,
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
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_tracker_kernels_chained_match_the_oracle_and_follow_a_shift_on_the_device()
-> Result<(), Error> {
    let rt = open()?;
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

/// `2^24` first in a plane of ones: a sequential FP32 sum keeps `2^24`, the kernels' parallel sums
/// recover the ones. The hand value is the exact sum `2^24 + 255` (host twins:
/// `numerics_track::lambda_is_the_mean_of_b_summed_in_the_blocks_order` and
/// `the_channel_weights_add_a_reliability_in_the_warps_order`).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_train_and_weights_sums_recover_the_ones_after_a_big_term_on_the_device() -> Result<(), Error>
{
    let rt = open()?;
    let k = Track::load(&rt)?;
    let stream = rt.stream();
    let plane = N * N;
    let big = 16_777_216.0f32;
    let exact = f64::from(big) + 255.0;
    // lambda: one target, one channel, X = 4096 then 1, so B = 2^24 then 1; reg = 1.
    let mut x = vec![0.0f32; plane * 2];
    for i in 0..plane {
        x[2 * i] = if i == 0 { 4096.0 } else { 1.0 };
    }
    let (dx, dy) = (
        stream.clone_htod(&x)?,
        stream.clone_htod(&vec![0.0f32; plane * 2])?,
    );
    let (dslots, drates) = (
        stream.clone_htod(&[0u32])?,
        stream.clone_htod(&[1.0f32; 2])?,
    );
    let mut a = stream.alloc_zeros::<f32>(plane * 2)?;
    let mut b = stream.alloc_zeros::<f32>(plane)?;
    let mut lambda = stream.alloc_zeros::<f32>(1)?;
    let one = Batch {
        targets: 1,
        channels: 1,
        n: N,
    };
    k.train(
        stream,
        one,
        (&dx.as_view(), &dy.as_view()),
        (&dslots.as_view(), &drates.as_view()),
        StateMut {
            a: &mut a.as_view_mut(),
            b: &mut b.as_view_mut(),
            lambda: &mut lambda.as_view_mut(),
        },
        1.0,
    )?;
    let got = f64::from(stream.clone_dtoh(&lambda)?[0]) * plane as f64;
    assert!(
        (got - exact).abs() / exact < 1.0e-7,
        "lambda * plane = {got}, exact {exact}"
    );
    // weights: two channels, X = 1, B = 1, A = 2^24 then 1 (channel 0) or 1 (channel 1), lambda 0.
    let mut x = vec![0.0f32; 2 * plane * 2];
    let mut a = vec![0.0f32; 2 * plane * 2];
    for c in 0..2 {
        for i in 0..plane {
            x[(c * plane + i) * 2] = 1.0;
            a[(c * plane + i) * 2] = if c == 0 && i == 0 { big } else { 1.0 };
        }
    }
    let (dx, da) = (stream.clone_htod(&x)?, stream.clone_htod(&a)?);
    let (db, dl) = (
        stream.clone_htod(&vec![1.0f32; 2 * plane])?,
        stream.clone_htod(&[0.0f32; 2])?,
    );
    let mut weights = stream.alloc_zeros::<f32>(2)?;
    let two = Batch {
        targets: 1,
        channels: 2,
        n: N,
    };
    k.weights(
        stream,
        two,
        (
            &dx.as_view(),
            StateRef {
                a: &da.as_view(),
                b: &db.as_view(),
                lambda: &dl.as_view(),
            },
        ),
        (&dslots.as_view(), &drates.as_view()),
        &mut weights.as_view_mut(),
    )?;
    let r0 = exact / plane as f64;
    let want = 1.0 / (r0 + 1.0);
    let got = f64::from(stream.clone_dtoh(&weights)?[1]);
    assert!(
        (got - want).abs() / want < 1.0e-6,
        "weight {got}, exact {want}"
    );
    Ok(())
}

/// Seven maps of side `n` with planted maxima: the first maximum in row-major order on a tie, a
/// maximum in the last sample or a late warp, an origin that nobody beats, and an all-equal map.
fn planted_maps(n: usize) -> Vec<f32> {
    let targets = 7;
    let plane = n * n;
    let mut resp = vec![0.0f32; targets * plane * 2];
    for (i, v) in values(targets * plane, 61 + n as u32, -1.0, 0.9)
        .iter()
        .enumerate()
    {
        resp[2 * i] = *v;
    }
    let at = |t: usize, y: usize, x: usize| (t * plane + y * n + x) * 2;
    resp[at(0, 5, 7)] = 1.0;
    resp[at(1, 3, 9)] = 1.0;
    resp[at(1, 3, 2)] = 1.0;
    resp[at(2, n - 1, n - 1)] = 1.0;
    resp[at(3, n - 2, 4)] = 1.0;
    resp[at(4, 0, 0)] = 1.0;
    resp[at(4, 6, 6)] = 1.0;
    for i in 0..plane {
        resp[(5 * plane + i) * 2] = 0.25;
    }
    for i in 0..plane {
        resp[(6 * plane + i) * 2] = -(i as f32);
    }
    resp
}

/// The peak search of a block per target finds what a sequential scan finds: the first maximum in
/// row-major order on a tie, a maximum in the last sample or a late warp, an origin that nobody
/// beats, and an all-equal map; on both sides (32 holds four samples per thread).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_peak_block_search_agrees_with_the_sequential_scan_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Track::load(&rt)?;
    let stream = rt.stream();
    for n in [16usize, 32] {
        let targets = 7;
        let resp = planted_maps(n);
        let dresp = stream.clone_htod(&resp)?;
        let mut dout = stream.alloc_zeros::<f32>(4 * targets)?;
        k.peak(
            stream,
            (targets, n),
            &dresp.as_view(),
            &mut dout.as_view_mut(),
        )?;
        let got = stream.clone_dtoh(&dout)?;
        let host: Vec<f32> = peaks(&resp, targets, n);
        let oracle: Vec<f64> = peaks(&wide(&resp), targets, n);
        passes(
            "track_peak_f32",
            &format!("seven planted maps {n} x {n} on the device"),
            &cmp32(&got, &round32(oracle.iter().copied())),
        );
        for (i, (g, h)) in got.iter().zip(&host).enumerate() {
            assert!(
                (g - h).abs() < 1.0e-5,
                "side {n} value {i}: device {g}, host {h}"
            );
        }
    }
    Ok(())
}

/// The maps behind the peaks (`peak_maps`, stride `4 + n * n`) are the response's real halves bit
/// for bit, and the peaks in front of them are the bits the peaks-only launch writes.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_maps_behind_the_peaks_are_the_responses_real_halves_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Track::load(&rt)?;
    let stream = rt.stream();
    for n in [16usize, 32] {
        let (targets, plane) = (7, n * n);
        let resp = planted_maps(n);
        let dresp = stream.clone_htod(&resp)?;
        let mut peaks_only = stream.alloc_zeros::<f32>(4 * targets)?;
        k.peak(
            stream,
            (targets, n),
            &dresp.as_view(),
            &mut peaks_only.as_view_mut(),
        )?;
        // Poisoned, to show that every float of the buffer is written.
        let mut with_maps =
            stream.clone_htod(&vec![f32::from_bits(0xDEAD_BEEF); targets * (4 + plane)])?;
        k.peak_maps(
            stream,
            (targets, n),
            &dresp.as_view(),
            &mut with_maps.as_view_mut(),
        )?;
        let (peaks_only, got) = (
            stream.clone_dtoh(&peaks_only)?,
            stream.clone_dtoh(&with_maps)?,
        );
        let want: Vec<f32> = peak_maps(&resp, targets, n);
        for t in 0..targets {
            let at = t * (4 + plane);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got[at..at + 4]),
                bits(&peaks_only[4 * t..4 * t + 4]),
                "side {n} target {t}: peaks"
            );
            assert_eq!(
                bits(&got[at + 4..at + 4 + plane]),
                bits(&want[at + 4..at + 4 + plane]),
                "side {n} target {t}: map"
            );
        }
        // Too small for the maps: refused, not written past.
        let mut short = stream.alloc_zeros::<f32>(4 * targets)?;
        assert!(
            k.peak_maps(
                stream,
                (targets, n),
                &dresp.as_view(),
                &mut short.as_view_mut()
            )
            .is_err()
        );
    }
    Ok(())
}
