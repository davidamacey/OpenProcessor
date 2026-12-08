//! Rung 2 of the parity ladder on the host (plan section 7): each kernel's arithmetic as written
//! ([`gpu_nn::reference::emulate`]) against the f64 oracle ([`gpu_nn::reference`]), judged by the
//! kernel's row of `engine/kernels/tolerances.toml`, and then with a defect a kernel could
//! plausibly carry, which must miss its limit by at least [`PLANTED_MARGIN`].
//!
//! Every figure is printed (`cargo test -p gpu_nn --test numerics -- --nocapture`): the limits in
//! the file are twice the largest of these figures (`OP_NUMERICS_MEASURE=1` prints them and judges
//! nothing), the device's (pending the GPU legs in `tests/gpu/`) and the oracle's against the
//! framework.

mod common;

use common::{
    cmp16, cmp32, halves, measuring, passes, round16, round32, tolerance, values, wide, wide32,
};
use gpu_nn::reference::elementwise::{channel_of, gelu_erf, prelu, relu, silu};
use gpu_nn::reference::emulate;
use gpu_nn::reference::norm::{layernorm, softmax};
use gpu_parity::{Agreement, PLANTED_MARGIN, Scale, compare_f16};
use half::f16;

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

/// An odd length, so a launch's last block is partly empty.
const ODD: usize = 20_003;

/// A defect that rounds toward zero instead of to nearest.
fn toward_zero(value: f32) -> f16 {
    let nearest = f16::from_f32(value);
    if nearest.to_f32().abs() > value.abs() {
        f16::from_bits(nearest.to_bits() - 1)
    } else {
        nearest
    }
}

#[test]
fn relu_is_exact_and_a_leak_is_caught() {
    let x = values(ODD, 3, -4.0, 4.0);
    let h = halves(&x);
    let want16 = round16(wide(&h).into_iter().map(relu));
    passes(
        "elementwise_relu_f16",
        "20,003 values",
        &cmp16(&emulate::relu(&h), &want16),
    );
    let leaky: Vec<f16> = h
        .iter()
        .map(|v| {
            f16::from_f32(if v.to_f32() < 0.0 {
                v.to_f32() * 0.01
            } else {
                v.to_f32()
            })
        })
        .collect();
    caught(
        "elementwise_relu_f16",
        "leaky slope 0.01",
        &cmp16(&leaky, &want16),
    );
    let want32 = round32(wide32(&x).into_iter().map(relu));
    passes(
        "elementwise_relu_f32",
        "20,003 values",
        &cmp32(&emulate::relu(&x), &want32),
    );
    let leaky: Vec<f32> = x
        .iter()
        .map(|v| if *v < 0.0 { v * 0.01 } else { *v })
        .collect();
    caught(
        "elementwise_relu_f32",
        "leaky slope 0.01",
        &cmp32(&leaky, &want32),
    );
}

#[test]
fn silu_as_written_passes_and_a_sign_error_is_caught() {
    let x = values(ODD, 5, -12.0, 12.0);
    let h = halves(&x);
    let want16 = round16(wide(&h).into_iter().map(silu));
    passes(
        "elementwise_silu_f16",
        "[-12, 12)",
        &cmp16(&emulate::silu(&h), &want16),
    );
    // x / (1 + exp(x)): the sigmoid of the wrong sign.
    let wrong: Vec<f16> = h
        .iter()
        .map(|v| f16::from_f32(v.to_f32() / (1.0 + v.to_f32().exp())))
        .collect();
    caught(
        "elementwise_silu_f16",
        "sigmoid of -x swapped for x",
        &cmp16(&wrong, &want16),
    );
    // exp(-x) rounded to FP16 before the division: a plausible "keep it in half" mistake.
    let half_exp: Vec<f16> = h
        .iter()
        .map(|v| f16::from_f32(v.to_f32() / (1.0 + f16::from_f32((-v.to_f32()).exp()).to_f32())))
        .collect();
    caught(
        "elementwise_silu_f16",
        "exp rounded to FP16",
        &cmp16(&half_exp, &want16),
    );

    let x32 = values(ODD, 6, -12.0, 12.0);
    let want32 = round32(wide32(&x32).into_iter().map(silu));
    passes(
        "elementwise_silu_f32",
        "[-12, 12)",
        &cmp32(&emulate::silu(&x32), &want32),
    );
    let wrong: Vec<f32> = x32.iter().map(|v| v / (1.0 + v.exp())).collect();
    caught(
        "elementwise_silu_f32",
        "sigmoid of -x swapped for x",
        &cmp32(&wrong, &want32),
    );
    let half_exp: Vec<f32> = x32
        .iter()
        .map(|v| v / (1.0 + f16::from_f32((-v).exp()).to_f32()))
        .collect();
    caught(
        "elementwise_silu_f32",
        "exp rounded to FP16",
        &cmp32(&half_exp, &want32),
    );
}

fn tanh_gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

#[test]
fn gelu_as_written_passes_and_the_tanh_approximation_is_caught() {
    let x = values(ODD, 7, -12.0, 12.0);
    let h = halves(&x);
    let want16 = round16(wide(&h).into_iter().map(gelu_erf));
    passes(
        "gelu_erf_f16",
        "[-12, 12)",
        &cmp16(&emulate::gelu_erf(&h), &want16),
    );
    let tanh: Vec<f16> = h
        .iter()
        .map(|v| f16::from_f32(tanh_gelu(v.to_f32())))
        .collect();
    caught("gelu_erf_f16", "tanh approximation", &cmp16(&tanh, &want16));
    // erf of x without the 1/sqrt(2).
    let unscaled: Vec<f16> = h
        .iter()
        .map(|v| f16::from_f32(v.to_f32() * 0.5 * (1.0 + libm::erff(v.to_f32()))))
        .collect();
    caught(
        "gelu_erf_f16",
        "erf argument not scaled",
        &cmp16(&unscaled, &want16),
    );

    let x32 = values(ODD, 8, -12.0, 12.0);
    let want32 = round32(wide32(&x32).into_iter().map(gelu_erf));
    passes(
        "gelu_erf_f32",
        "[-12, 12)",
        &cmp32(&emulate::gelu_erf(&x32), &want32),
    );
    let tanh: Vec<f32> = x32.iter().map(|v| tanh_gelu(*v)).collect();
    caught("gelu_erf_f32", "tanh approximation", &cmp32(&tanh, &want32));
}

/// NCHW activations of 2 images, 5 channels, planes of 7 x 9 = 63 (odd).
const PLANE: usize = 63;
const CHANNELS: usize = 5;

#[test]
fn prelu_and_bias_are_exact_and_the_wrong_channel_is_caught() {
    let len = 2 * CHANNELS * PLANE;
    let x = values(len, 11, -3.0, 3.0);
    let s = values(CHANNELS, 12, 0.05, 0.6);
    let hx = halves(&x);
    let hs = halves(&s);
    let want16 = round16(
        hx.iter()
            .enumerate()
            .map(|(i, v)| prelu(f64::from(*v), f64::from(hs[channel_of(i, PLANE, CHANNELS)]))),
    );
    passes(
        "elementwise_prelu_f16",
        "NCHW 2 x 5 x 63",
        &cmp16(&emulate::prelu(&hx, &hs, PLANE, CHANNELS), &want16),
    );
    // The channel taken as i % channels, forgetting the plane.
    let wrong = emulate::prelu(&hx, &hs, 1, CHANNELS);
    caught(
        "elementwise_prelu_f16",
        "channel = i % channels",
        &cmp16(&wrong, &want16),
    );
    // A slope that touches positive values too.
    let always: Vec<f16> = hx
        .iter()
        .enumerate()
        .map(|(i, v)| f16::from_f32(v.to_f32() * hs[channel_of(i, PLANE, CHANNELS)].to_f32()))
        .collect();
    caught(
        "elementwise_prelu_f16",
        "slope on positives",
        &cmp16(&always, &want16),
    );

    let want32 = round32(
        x.iter()
            .enumerate()
            .map(|(i, v)| prelu(f64::from(*v), f64::from(s[channel_of(i, PLANE, CHANNELS)]))),
    );
    passes(
        "elementwise_prelu_f32",
        "NCHW 2 x 5 x 63",
        &cmp32(&emulate::prelu(&x, &s, PLANE, CHANNELS), &want32),
    );
    caught(
        "elementwise_prelu_f32",
        "channel = i % channels",
        &cmp32(&emulate::prelu(&x, &s, 1, CHANNELS), &want32),
    );

    let b = values(CHANNELS, 13, -1.0, 1.0);
    let hb = halves(&b);
    let want16 = round16(
        hx.iter()
            .enumerate()
            .map(|(i, v)| f64::from(*v) + f64::from(hb[channel_of(i, PLANE, CHANNELS)])),
    );
    passes(
        "elementwise_bias_f16",
        "NCHW 2 x 5 x 63",
        &cmp16(&emulate::bias(&hx, &hb, PLANE, CHANNELS), &want16),
    );
    caught(
        "elementwise_bias_f16",
        "channel = i % channels",
        &cmp16(&emulate::bias(&hx, &hb, 1, CHANNELS), &want16),
    );
    let truncated: Vec<f16> = hx
        .iter()
        .enumerate()
        .map(|(i, v)| toward_zero(v.to_f32() + hb[channel_of(i, PLANE, CHANNELS)].to_f32()))
        .collect();
    caught(
        "elementwise_bias_f16",
        "rounds toward zero",
        &cmp16(&truncated, &want16),
    );
    let want32 = round32(
        x.iter()
            .enumerate()
            .map(|(i, v)| f64::from(*v) + f64::from(b[channel_of(i, PLANE, CHANNELS)])),
    );
    passes(
        "elementwise_bias_f32",
        "NCHW 2 x 5 x 63",
        &cmp32(&emulate::bias(&x, &b, PLANE, CHANNELS), &want32),
    );
    caught(
        "elementwise_bias_f32",
        "channel = i % channels",
        &cmp32(&emulate::bias(&x, &b, 1, CHANNELS), &want32),
    );
}

#[test]
fn residual_is_exact_and_a_truncating_add_is_caught() {
    let (x, r) = (values(ODD, 15, -8.0, 8.0), values(ODD, 16, -8.0, 8.0));
    let (hx, hr) = (halves(&x), halves(&r));
    let want16 = round16(
        hx.iter()
            .zip(&hr)
            .map(|(a, b)| f64::from(*a) + f64::from(*b)),
    );
    passes(
        "elementwise_residual_f16",
        "20,003 values",
        &cmp16(&emulate::residual(&hx, &hr), &want16),
    );
    let truncated: Vec<f16> = hx
        .iter()
        .zip(&hr)
        .map(|(a, b)| toward_zero(a.to_f32() + b.to_f32()))
        .collect();
    caught(
        "elementwise_residual_f16",
        "rounds toward zero",
        &cmp16(&truncated, &want16),
    );
    let want32 = round32(x.iter().zip(&r).map(|(a, b)| f64::from(*a) + f64::from(*b)));
    passes(
        "elementwise_residual_f32",
        "20,003 values",
        &cmp32(&emulate::residual(&x, &r), &want32),
    );
    let skipped: Vec<f32> = x.iter().zip(&r).map(|(a, b)| a + b * 0.999_999).collect();
    caught(
        "elementwise_residual_f32",
        "residual scaled by 1 - 1e-6",
        &cmp32(&skipped, &want32),
    );
}

/// Rows of `d` inputs with a mean away from zero, a gain near 1 and a small bias.
struct Rows {
    x: Vec<f32>,
    w: Vec<f32>,
    b: Vec<f32>,
    d: usize,
}

impl Rows {
    fn new(d: usize, rows: usize, seed: u32) -> Self {
        let x = values(d * rows, seed, -1.0, 1.0)
            .iter()
            .map(|v| v * 3.0 + 0.5)
            .collect();
        Self {
            x,
            w: values(d, seed + 1, 0.5, 1.5),
            b: values(d, seed + 2, -0.5, 0.5),
            d,
        }
    }
}

const EPS: f32 = 1e-5;

/// The oracle of the quantised inputs, and the layer norm's error scale per element:
/// `(|x - mean| + |mean|) * rstd * |w| + |b|` (plan section 7).
fn layernorm_oracle(x: &[f64], w: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let want = layernorm(x, w, b, f64::from(EPS));
    let d = w.len();
    let mut scale = Vec::new();
    for row in x.chunks(d) {
        let mean = row.iter().sum::<f64>() / d as f64;
        let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d as f64;
        let rstd = 1.0 / (variance + f64::from(EPS)).sqrt();
        scale.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| ((v - mean).abs() + mean.abs()) * rstd * w[i].abs() + b[i].abs()),
        );
    }
    (want, scale)
}

/// The kernel with the variance divided by `d - 1`.
fn unbiased_layernorm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let d = w.len();
    let mut out = Vec::new();
    for row in x.chunks(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (d - 1) as f32;
        let rstd = 1.0 / (variance + EPS).sqrt();
        out.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| (v - mean) * rstd * w[i] + b[i]),
        );
    }
    out
}

/// The kernel with no epsilon under the square root.
fn layernorm_without_eps(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let d = w.len();
    let mut out = Vec::new();
    for row in x.chunks(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let rstd = 1.0 / variance.sqrt();
        out.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| (v - mean) * rstd * w[i] + b[i]),
        );
    }
    out
}

#[test]
fn layernorm_as_written_passes_and_the_classic_defects_are_caught() {
    // Rows of 64 (one warp's worth of work per half), 300 (past the block) and 1,001 (odd).
    for (d, rows, seed) in [(64, 200, 21), (300, 40, 31), (1001, 20, 41)] {
        let case = Rows::new(d, rows, seed);
        let (hx, hw, hb) = (halves(&case.x), halves(&case.w), halves(&case.b));
        let (want, scale) = layernorm_oracle(&wide(&hx), &wide(&hw), &wide(&hb));
        let want16 = round16(want.iter().copied());
        let compare = |got: &[f16]| compare_f16(got, &want16, Scale::PerElement(&scale)).unwrap();
        let label = format!("{rows} rows of {}", case.d);
        passes(
            "norm_layernorm_f16",
            &label,
            &compare(&emulate::layernorm(&hx, &hw, &hb, EPS)),
        );
        if d == 64 {
            let to16 = |v: Vec<f32>| halves(&v);
            let (xf, wf, bf) = (
                hx.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
                wide(&hw).iter().map(|v| *v as f32).collect::<Vec<_>>(),
                wide(&hb).iter().map(|v| *v as f32).collect::<Vec<_>>(),
            );
            caught(
                "norm_layernorm_f16",
                "unbiased variance (n - 1)",
                &compare(&to16(unbiased_layernorm(&xf, &wf, &bf))),
            );
            caught(
                "norm_layernorm_f16",
                "no epsilon",
                &compare(&to16(layernorm_without_eps(&xf, &wf, &bf))),
            );
        }

        let (want, _) = layernorm_oracle(&wide32(&case.x), &wide32(&case.w), &wide32(&case.b));
        let want32 = round32(want.into_iter());
        passes(
            "norm_layernorm_f32",
            &label,
            &cmp32(&emulate::layernorm(&case.x, &case.w, &case.b, EPS), &want32),
        );
        if d == 64 {
            caught(
                "norm_layernorm_f32",
                "unbiased variance (n - 1)",
                &cmp32(&unbiased_layernorm(&case.x, &case.w, &case.b), &want32),
            );
            caught(
                "norm_layernorm_f32",
                "no epsilon",
                &cmp32(&layernorm_without_eps(&case.x, &case.w, &case.b), &want32),
            );
        }
    }
}

/// Softmax without the maximum subtracted.
fn softmax_unshifted(x: &[f32], d: usize) -> Vec<f32> {
    x.chunks(d)
        .flat_map(|row| {
            let sum: f32 = row.iter().map(|v| v.exp()).sum();
            row.iter().map(move |v| v.exp() / sum)
        })
        .collect()
}

/// Softmax normalised by the sum of all but the last element.
fn softmax_short_sum(x: &[f32], d: usize) -> Vec<f32> {
    x.chunks(d)
        .flat_map(|row| {
            let largest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row[..d - 1].iter().map(|v| (v - largest).exp()).sum();
            row.iter().map(move |v| (v - largest).exp() / sum)
        })
        .collect()
}

#[test]
fn softmax_as_written_passes_and_the_classic_defects_are_caught() {
    // Rows of 2, 33, 300 and 1,001 logits of ordinary spread, then rows of 33 logits near 100,
    // where exp overflows FP32 unless the maximum is subtracted.
    for (d, rows, seed, spread) in [
        (2, 400, 51, 6.0),
        (33, 200, 52, 6.0),
        (300, 40, 53, 3.0),
        (1001, 20, 54, 3.0),
        (33, 50, 55, 100.0),
    ] {
        let x: Vec<f32> = values(d * rows, seed, -1.0, 1.0)
            .iter()
            .map(|v| v * spread)
            .collect();
        let h = halves(&x);
        let want = softmax(&wide(&h), d);
        let want16 = round16(want.iter().copied());
        let label = format!("{rows} rows of {d}, spread {spread}");
        passes(
            "norm_softmax_f16",
            &label,
            &cmp16(&emulate::softmax(&h, d), &want16),
        );
        let want32 = round32(softmax(&wide32(&x), d).into_iter());
        passes(
            "norm_softmax_f32",
            &label,
            &cmp32(&emulate::softmax(&x, d), &want32),
        );
        if d == 33 && spread > 50.0 {
            let hf: Vec<f32> = h.iter().map(|v| v.to_f32()).collect();
            caught(
                "norm_softmax_f16",
                "no maximum subtracted",
                &cmp16(&halves(&softmax_unshifted(&hf, d)), &want16),
            );
            caught(
                "norm_softmax_f32",
                "no maximum subtracted",
                &cmp32(&softmax_unshifted(&x, d), &want32),
            );
        }
        if d == 33 && spread < 50.0 {
            let hf: Vec<f32> = h.iter().map(|v| v.to_f32()).collect();
            caught(
                "norm_softmax_f16",
                "sum short by the last element",
                &cmp16(&halves(&softmax_short_sum(&hf, d)), &want16),
            );
            caught(
                "norm_softmax_f32",
                "sum short by the last element",
                &cmp32(&softmax_short_sum(&x, d), &want32),
            );
        }
    }
}
