//! Rung 2 of the parity ladder on the host for the `track` area (plan section 7, card P7.4): each
//! kernel's arithmetic as written (`gpu_nn::reference::track` at `f32`) against its f64 oracle,
//! judged by the kernel's row of `engine/kernels/tolerances.toml`, then with a defect the kernel
//! could plausibly carry, which must miss its limit by at least [`PLANTED_MARGIN`]. The last test
//! runs the six kernels as the tracker does and follows a translated patch.
//! `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing.

#[expect(
    dead_code,
    reason = "the FP16 helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{cmp32, measuring, passes, round32, tolerance, values, wide32};
use gpu_nn::reference::track::{
    FeatureShape, FilterState, Frame, constants, desired_spectrum, features, fft_lines, fft2,
    peak_maps, peaks, respond, train, twiddles, update_weights, window,
};
use gpu_parity::{Agreement, PLANTED_MARGIN};

/// Checks that a planted defect misses the row by the margin.
fn caught(kernel: &str, defect: &str, agreement: &Agreement) {
    if measuring() {
        eprintln!("{kernel}, planted {defect}: {agreement:?}");
        return;
    }
    let ratio = tolerance(kernel)
        .check_planted(agreement, defect, PLANTED_MARGIN)
        .unwrap_or_else(|error| panic!("{kernel}: {error}; {agreement:?}"));
    eprintln!("{kernel}, planted {defect}: {ratio:.1} times the limit");
}

/// A random colour channel of cell `(cx, cy)`: the same for the same cell, whatever the cell's place
/// in the frame.
fn cell_value(cx: isize, cy: isize, channel: usize) -> f32 {
    let mut h = (cx as u32).wrapping_mul(0x9e37_79b1) ^ (cy as u32).wrapping_mul(0x85eb_ca6b);
    h ^= (channel as u32 + 1).wrapping_mul(0xc2b2_ae35);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    (h >> 8) as f32 / (1u32 << 24) as f32 * 220.0 + 20.0
}

/// A 96 x 64 frame: a smooth background with fine noise, and an object of random 6-pixel colour cells
/// (so no two places look alike) that sits at `(30, 14)` plus `shift`, 28 x 32 pixels, interleaved RGB.
fn scene(shift: (isize, isize)) -> Vec<u8> {
    let (w, h) = (96usize, 64usize);
    let noise = values(w * h * 3, 5, 0.0, 16.0);
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = (x as isize - shift.0, y as isize - shift.1);
            let inside = (30..58).contains(&sx) && (14..46).contains(&sy);
            let base: [f32; 3] = if inside {
                let (cx, cy) = ((sx - 30) / 6, (sy - 14) / 6);
                [
                    cell_value(cx, cy, 0),
                    cell_value(cx, cy, 1),
                    cell_value(cx, cy, 2),
                ]
            } else {
                [
                    100.0 + (x as f32 * 0.07).sin() * 20.0,
                    110.0,
                    120.0 + (y as f32 * 0.05).cos() * 20.0,
                ]
            };
            for c in 0..3 {
                data[(y * w + x) * 3 + c] =
                    (base[c] + noise[(y * w + x) * 3 + c]).clamp(0.0, 255.0) as u8;
            }
        }
    }
    data
}

fn frame(data: &[u8]) -> Frame<'_> {
    Frame {
        data,
        width: 96,
        height: 64,
        pitch: 96 * 3,
    }
}

#[test]
fn the_transform_matches_a_direct_dft_and_inverts() {
    let n = 16;
    let data = values(n * n * 2, 31, -1.0, 1.0);
    let tw: Vec<f64> = twiddles(n).iter().map(|v| f64::from(*v)).collect();
    let mut fast = wide32(&data);
    fft2(&mut fast, &tw, n, false);
    // The direct transform, X[v][u] = sum x[y][x] exp(-2 pi i (u x + v y) / n), in f64.
    let angle = |k: usize| 2.0 * std::f64::consts::PI * k as f64 / n as f64;
    for (v, u) in [(0usize, 0usize), (0, 5), (3, 0), (7, 9), (15, 15)] {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for y in 0..n {
            for x in 0..n {
                let (a, b) = (
                    f64::from(data[(y * n + x) * 2]),
                    f64::from(data[(y * n + x) * 2 + 1]),
                );
                let t = angle((u * x + v * y) % n);
                re += a * t.cos() + b * t.sin();
                im += b * t.cos() - a * t.sin();
            }
        }
        let at = (v * n + u) * 2;
        // The table is FP32 (a 1e-8 relative error of each twiddle), so the figure is that of FP32 data.
        assert!(
            (fast[at] - re).abs() < 1e-5,
            "re[{v}][{u}] {} {re}",
            fast[at]
        );
        assert!(
            (fast[at + 1] - im).abs() < 1e-5,
            "im[{v}][{u}] {} {im}",
            fast[at + 1]
        );
    }
    fft2(&mut fast, &tw, n, true);
    for (got, want) in fast.iter().zip(&data) {
        assert!((got - f64::from(*want)).abs() < 1e-6);
    }
}

#[test]
fn the_line_transform_is_judged_and_a_missing_scale_or_a_wrong_sign_is_caught() {
    for n in [16usize, 32] {
        let data = values(3 * n * n * 2, 41 + n as u32, -2.0, 2.0);
        let tw = twiddles(n);
        let tw64: Vec<f64> = tw.iter().map(|v| f64::from(*v)).collect();
        let log2n = n.trailing_zeros();
        let mut want = wide32(&data);
        let mut got = data.clone();
        for axis in [0u32, 1] {
            fft_lines(&mut want, &tw64, (n, log2n), axis, false);
            fft_lines(&mut got, &tw, (n, log2n), axis, false);
        }
        let oracle = round32(want.iter().copied());
        passes(
            "track_fft2_f32",
            &format!("3 images {n} x {n}, forward"),
            &cmp32(&got, &oracle),
        );
        if n == 32 {
            let mut wrong = data.clone();
            for axis in [0u32, 1] {
                fft_lines(&mut wrong, &tw, (n, log2n), axis, true);
            }
            caught("track_fft2_f32", "inverse sign", &cmp32(&wrong, &oracle));
            let unscaled: Vec<f32> = {
                let mut inv = data.clone();
                for axis in [0u32, 1] {
                    fft_lines(&mut inv, &tw, (n, log2n), axis, true);
                }
                inv.iter().map(|v| v * (n * n) as f32).collect()
            };
            caught(
                "track_fft2_f32",
                "inverse not scaled",
                &cmp32(&unscaled, &data),
            );
        }
    }
}

fn shape(use_cn: bool, use_hog: bool) -> FeatureShape {
    FeatureShape {
        targets: 4,
        n: 16,
        use_cn,
        use_hog,
    }
}

const BOXES: [f32; 16] = [
    28.0, 12.0, 34.0, 38.0, // inside the scene
    -10.0, -6.0, 40.0, 30.0, // over the top-left corner: clamped samples
    70.0, 40.0, 50.0, 40.0, // over the bottom-right corner
    0.0, 0.0, 96.0, 64.0, // the whole frame: cells of 6 x 4 pixels, box-filtered
];

#[test]
fn the_features_are_judged_and_each_planted_defect_is_caught() {
    let data = scene((0, 0));
    let f = frame(&data);
    let consts = constants();
    let win = window(16, -0.2);
    for (cn, hog) in [(true, false), (false, true), (true, true)] {
        let s = shape(cn, hog);
        let got: Vec<f32> = features(&f, &BOXES, (&consts, &win), &s);
        let want: Vec<f64> = features(&f, &BOXES, (&consts, &win), &s);
        passes(
            "track_features_f32",
            &format!("4 regions, cn {cn}, hog {hog}"),
            &cmp32(&got, &round32(want.into_iter())),
        );
    }
    let s = shape(true, true);
    let oracle: Vec<f64> = features(&f, &BOXES, (&consts, &win), &s);
    let want = round32(oracle.into_iter());
    // No attention window.
    let flat = vec![1.0f32; 256];
    let no_window: Vec<f32> = features(&f, &BOXES, (&consts, &flat), &s);
    caught(
        "track_features_f32",
        "window not applied",
        &cmp32(&no_window, &want),
    );
    // Sampling at pixel corners instead of centres: the same regions shifted by half a feature pixel.
    let shifted: Vec<f32> = {
        let mut moved = BOXES;
        for t in 0..4 {
            moved[4 * t] += moved[4 * t + 2] / 32.0;
        }
        features(&f, &moved, (&consts, &win), &s)
    };
    caught(
        "track_features_f32",
        "half a feature pixel off",
        &cmp32(&shifted, &want),
    );
    // The two gradient signs swapped.
    let mut swapped = consts.clone();
    for k in 0..9 {
        swapped[30 + 2 * k] = -swapped[30 + 2 * k];
        swapped[31 + 2 * k] = -swapped[31 + 2 * k];
    }
    let flipped: Vec<f32> = features(&f, &BOXES, (&swapped, &win), &s);
    caught(
        "track_features_f32",
        "gradient direction reversed",
        &cmp32(&flipped, &want),
    );
    // The colour memberships are a partition of unity.
    let cn: Vec<f32> = features(&f, &BOXES, (&consts, &flat), &shape(true, false));
    for p in 0..256 {
        let total: f32 = (0..10).map(|c| cn[(c * 256 + p) * 2]).sum();
        assert!((total - 1.0).abs() < 1e-5, "pixel {p}: {total}");
    }
}

/// Learns every region of `BOXES` into slots 0 to 2 (a new target's first update), the way the
/// tracker does, and returns the state at the given precision plus the spectra of the patches.
macro_rules! learn {
    ($t:ty, $frame:expr, $s:expr) => {{
        let s: &FeatureShape = $s;
        let consts = constants();
        let win = window(s.n, -0.2);
        let mut x: Vec<$t> = features($frame, &BOXES, (&consts, &win), s);
        let tw: Vec<$t> = twiddles(s.n).iter().map(|v| <$t>::from(*v)).collect();
        fft2(&mut x, &tw, s.n, false);
        let y: Vec<$t> = desired_spectrum(s.n, 0.75)
            .iter()
            .map(|v| <$t>::from(*v))
            .collect();
        let mut state = FilterState::<$t>::new(4, s.channels(), s.n);
        let slots = [0u32, 1, 2, 3];
        let rates = [1.0f32; 8];
        train(&mut state, (&x, &y), (&slots, &rates), 0.01);
        update_weights(&mut state, &x, (&slots, &rates));
        (state, x, tw, slots)
    }};
}

#[test]
fn the_filter_kernels_are_judged_against_the_oracle() {
    let data = scene((0, 0));
    let f = frame(&data);
    let s = shape(true, true);
    let (state32, x32, tw32, slots) = learn!(f32, &f, &s);
    let (state64, x64, _tw64, _) = learn!(f64, &f, &s);
    passes(
        "track_train_f32",
        "A after the first update",
        &cmp32(&state32.a, &round32(state64.a.iter().copied())),
    );
    passes(
        "track_train_f32",
        "B after the first update",
        &cmp32(&state32.b, &round32(state64.b.iter().copied())),
    );
    passes(
        "track_train_f32",
        "lambda",
        &cmp32(&state32.lambda, &round32(state64.lambda.iter().copied())),
    );
    passes(
        "track_weights_f32",
        "weights",
        &cmp32(&state32.weights, &round32(state64.weights.iter().copied())),
    );
    // A second update at the documented rates on a moved patch, then the response of a third.
    let moved = scene((3, 2));
    let (_, x_moved32, _, _) = learn!(f32, &frame(&moved), &s);
    let (_, x_moved64, _, _) = learn!(f64, &frame(&moved), &s);
    let y32 = desired_spectrum(16, 0.75);
    let y64: Vec<f64> = y32.iter().map(|v| f64::from(*v)).collect();
    let rates = [0.075f32, 0.1, 0.075, 0.1, 0.075, 0.1, 0.075, 0.1];
    let (mut a32, mut a64) = (state32.clone(), state64);
    train(&mut a32, (&x_moved32, &y32), (&slots, &rates), 0.01);
    train(&mut a64, (&x_moved64, &y64), (&slots, &rates), 0.01);
    passes(
        "track_train_f32",
        "A after a 0.075 update",
        &cmp32(&a32.a, &round32(a64.a.iter().copied())),
    );
    update_weights(&mut a32, &x_moved32, (&slots, &rates));
    update_weights(&mut a64, &x_moved64, (&slots, &rates));
    passes(
        "track_weights_f32",
        "weights after a 0.1 update",
        &cmp32(&a32.weights, &round32(a64.weights.iter().copied())),
    );
    let r32 = respond(&a32, &x_moved32, &slots);
    let r64 = respond(&a64, &x_moved64, &slots);
    passes(
        "track_respond_f32",
        "4 targets",
        &cmp32(&r32, &round32(r64.iter().copied())),
    );
    // Planted: the filter's numerator not conjugated, the regulariser dropped, the rate swapped.
    let mut no_conj = a32.clone();
    for i in 0..no_conj.a.len() / 2 {
        no_conj.a[2 * i + 1] = -no_conj.a[2 * i + 1];
    }
    caught(
        "track_respond_f32",
        "numerator conjugated twice",
        &cmp32(
            &respond(&no_conj, &x_moved32, &slots),
            &round32(r64.iter().copied()),
        ),
    );
    let mut no_reg = a32.clone();
    no_reg.lambda.iter_mut().for_each(|l| *l = 0.0);
    caught(
        "track_respond_f32",
        "no regulariser",
        &cmp32(
            &respond(&no_reg, &x_moved32, &slots),
            &round32(r64.iter().copied()),
        ),
    );
    let mut wrong_rate = state32;
    train(
        &mut wrong_rate,
        (&x_moved32, &y32),
        (&slots, &[0.1, 0.075, 0.1, 0.075, 0.1, 0.075, 0.1, 0.075]),
        0.01,
    );
    caught(
        "track_train_f32",
        "the two rates swapped",
        &cmp32(&wrong_rate.a, &round32(a64.a.iter().copied())),
    );
    let _ = (tw32, x32, x64);
}

#[test]
fn the_peak_is_exact_on_a_planted_map_and_a_wrong_wrap_is_caught() {
    let n = 16;
    let mut resp = vec![0.0f32; 2 * n * n * 2];
    let at = |t: usize, y: usize, x: usize| (t * n * n + y * n + x) * 2;
    // Target 0: a peak 3 columns right and 2 rows up, with a skewed neighbourhood.
    resp[at(0, 14, 3)] = 0.9;
    resp[at(0, 14, 2)] = 0.5;
    resp[at(0, 14, 4)] = 0.7;
    resp[at(0, 13, 3)] = 0.6;
    resp[at(0, 15, 3)] = 0.6;
    // Target 1: the peak at the origin; its neighbours wrap.
    resp[at(1, 0, 0)] = 1.0;
    resp[at(1, 0, 15)] = 0.8;
    resp[at(1, 15, 0)] = 0.4;
    let p: Vec<f32> = peaks(&resp, 2, n);
    let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-5, "{a} != {b}");
    // dx = 3 + 0.5 * (0.5 - 0.7) / (0.5 - 1.8 + 0.7) = 3 + 1/6; dy = -2 (symmetric neighbours).
    near(p[0], 3.0 + 1.0 / 6.0);
    near(p[1], -2.0);
    // The parabola's rise at the vertex: 0.1 * (1/6) - 0.3 / 36 on x, none on y.
    near(p[2], 0.9 + 0.1 / 6.0 - 0.3 / 36.0);
    // Origin: dx = 0.5 * (0.8 - 0) / (0.8 - 2 + 0) = -1/3; dy = 0.5 * (0.4 - 0) / (0.4 - 2 + 0) = -0.125.
    near(p[4], -1.0 / 3.0);
    near(p[5], -0.125);
    // Rises: 0.4 * (1/3) - 0.6 / 9 on x, 0.2 * 0.125 - 0.8 * 0.015625 on y.
    near(p[6], 1.0 + 0.4 / 3.0 - 0.6 / 9.0 + 0.025 - 0.0125);
    let oracle: Vec<f64> = peaks(
        &resp.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
        2,
        n,
    );
    passes(
        "track_peak_f32",
        "two planted maps",
        &cmp32(&p, &round32(oracle.iter().copied())),
    );
    let mut unwrapped = p;
    unwrapped[1] = 14.0;
    caught(
        "track_peak_f32",
        "no wrap of a row past the middle",
        &cmp32(&unwrapped, &round32(oracle.iter().copied())),
    );
}

#[test]
fn the_kernels_chained_follow_a_translated_patch() {
    // Learn on the scene, then locate the same object moved by (+3, +2) frame pixels: the region
    // is centred on the object, 34 x 38 frame pixels over 16 feature pixels, so the displacement
    // found in feature pixels times 34/16 and 38/16 is the move.
    let s = shape(true, true);
    let base = scene((0, 0));
    let (state, _, tw, slots) = learn!(f32, &frame(&base), &s);
    let moved = scene((3, 2));
    let consts = constants();
    let win = window(s.n, -0.2);
    let mut x: Vec<f32> = features(&frame(&moved), &BOXES, (&consts, &win), &s);
    fft2(&mut x, &tw, s.n, false);
    let mut resp = respond(&state, &x, &slots);
    fft2(&mut resp, &tw, s.n, true);
    let p: Vec<f32> = peaks(&resp, 4, s.n);
    let dx_frame = p[0] * BOXES[2] / 16.0;
    let dy_frame = p[1] * BOXES[3] / 16.0;
    eprintln!("found ({dx_frame:.2}, {dy_frame:.2}) peak {:.3}", p[2]);
    assert!((dx_frame - 3.0).abs() < 1.0, "dx {dx_frame}");
    assert!((dy_frame - 2.0).abs() < 1.0, "dy {dy_frame}");
    assert!(
        p[2] > 0.3,
        "the peak of a true match is a clear one: {}",
        p[2]
    );
}

/// `2^24` first in a plane of ones: a sequential FP32 sum keeps `2^24` (each `+ 1` rounds back),
/// while the kernels' parallel sums (`lambda`'s block sum, the reliability's warp sum) recover most
/// of the ones. The hand value is the exact sum `2^24 + 255`.
const BIG: f32 = 16_777_216.0;

#[test]
fn lambda_is_the_mean_of_b_summed_in_the_blocks_order() {
    // One target, one channel, n = 16: B is |x|^2 of the first update, `x[0] = 4096` (B = 2^24)
    // and 1 elsewhere. reg = 1 makes lambda the mean of B.
    let (n, plane) = (16usize, 256usize);
    let mut x = vec![0.0f32; plane * 2];
    for k in 0..plane {
        x[2 * k] = if k == 0 { 4096.0 } else { 1.0 };
    }
    let y = vec![0.0f32; plane * 2];
    let mut state = FilterState::<f32>::new(1, 1, n);
    train(&mut state, (&x, &y), (&[0], &[1.0, 1.0]), 1.0);
    let exact = f64::from(BIG) + 255.0;
    let got = f64::from(state.lambda[0]) * plane as f64;
    // the sequential sum is 2^24, off by 255 (1.5e-5); the block order loses at most one 1
    assert!(
        (got - exact).abs() / exact < 1.0e-7,
        "lambda * plane = {got}, exact {exact}"
    );
}

#[test]
fn the_channel_weights_add_a_reliability_in_the_warps_order() {
    // Two channels, n = 16, A real, B = 1, X real, lambda 0: channel 0's terms are 2^24 then ones,
    // channel 1's all ones, so the weights are r / (r0 + r1) with the reliabilities r = mean term.
    let (n, plane) = (16usize, 256usize);
    let mut state = FilterState::<f32>::new(1, 2, n);
    let mut x = vec![0.0f32; 2 * plane * 2];
    for c in 0..2 {
        for k in 0..plane {
            x[(c * plane + k) * 2] = 1.0;
            state.a[(c * plane + k) * 2] = if c == 0 && k == 0 { BIG } else { 1.0 };
            state.b[c * plane + k] = 1.0;
        }
    }
    update_weights(&mut state, &x, (&[0], &[1.0, 1.0]));
    let r0 = (f64::from(BIG) + 255.0) / plane as f64;
    let want = 1.0 / (r0 + 1.0);
    let got = f64::from(state.weights[1]);
    // the sequential sum gives r0 too small by 1.5e-5, hence a weight too large by as much
    assert!(
        (got - want).abs() / want < 1.0e-6,
        "weight {got}, exact {want}"
    );
}

#[test]
fn the_maps_behind_the_peaks_are_the_real_halves_in_row_major_order() {
    let n = 16;
    let plane = n * n;
    let targets = 3;
    // Every sample carries its own number as the real part and a poison as the imaginary part.
    let resp: Vec<f32> = (0..targets * plane)
        .flat_map(|i| [i as f32, f32::NAN])
        .collect();
    let got: Vec<f32> = peak_maps(&resp, targets, n);
    let stride = 4 + plane;
    assert_eq!(got.len(), targets * stride);
    let peak_only: Vec<f32> = peaks(&resp, targets, n);
    for t in 0..targets {
        assert_eq!(got[t * stride..t * stride + 4], peak_only[4 * t..4 * t + 4]);
        for i in 0..plane {
            assert_eq!(
                got[t * stride + 4 + i],
                (t * plane + i) as f32,
                "target {t} sample {i}"
            );
        }
    }
    // A reader that forgot the four peak floats, or kept the complex pairs, reads other numbers.
    assert_ne!(got[plane + 4], got[plane]);
    assert!(got.iter().skip(4).take(plane).all(|v| !v.is_nan()));
}
