//! The one error rule of every FP16 kernel leg (host emulation and device): a per-element bound
//! derived from floating-point error analysis, not from a measured figure. Included by path, like
//! `scaled.rs`, by the tests that judge an FP16 row with `max_scaled_excess = 1`.
//!
//! An FP16 output `got = fl16(y_dev)` is compared with `want = fl16(y)`, the f64 oracle `y` on the
//! same FP16 values rounded once. The rule, per element:
//!
//! ```text
//! |got - want| <= step16(want) + bound,
//! bound = 2 * (lambda * sqrt(n) * u_acc * M  +  lambda * ||u_t * t||_2  +  logit terms)
//! ```
//!
//! - `step16(want)`: the two FP16 roundings (device and oracle) are half a step each; it is the
//!   step `gpu_parity::scaled_excess` already subtracts, so `max_scaled_excess = 1` with the scale set
//!   to `bound` reads "inside the derived bound".
//! - `M`: the sum of the absolute values of the terms the element adds, through the epilogue:
//!   `L * (sum |x w| + |bias|) + |residual|`, `L` the activation's Lipschitz constant. An
//!   accumulated value is accurate relative to its terms, not to itself (Higham, *Accuracy and
//!   Stability of Numerical Algorithms*, 2nd ed., SIAM 2002, section 3.1, `|fl(x^T y) - x^T y| <=
//!   gamma_n |x|^T |y|`).
//! - `lambda * sqrt(n) * u_acc`: Higham and Mary, "A New Approach to Probabilistic Rounding Error
//!   Analysis", SIAM J. Sci. Comput. 41(5), A2815-A2835 (2019), Theorem 3.1: under independent
//!   rounding errors of mean zero, `gamma_n` may be replaced by `exp(lambda sqrt(n) u + n u^2 /
//!   (1 - u)) - 1 ~ lambda sqrt(n) u`, holding with probability at least `1 - 2 n exp(-lambda^2 (1 -
//!   u)^2 / 2)` for every order of summation. `u_acc = 2^-23`, twice FP32's unit roundoff, because
//!   tensor cores truncate (round toward zero) when they align and normalise (Fasi, Higham,
//!   Mikaitis, Pranesh, "Numerical behavior of NVIDIA tensor cores", `PeerJ` Comput. Sci. 7:e330,
//!   2021; for FP16 inputs on A100: 8 products and the accumulator per normalisation, 24 fractional
//!   alignment bits, truncation, "Accurate Models of NVIDIA Tensor Cores", arXiv 2512.07004): a
//!   truncation error is below one FP32 step, `2^-23` relative. `n` counts the terms and the
//!   epilogue's roundings (alpha, bias, activation, residual).
//! - `lambda = 8`: `2 n exp(-32)` is `2.2e-11` for the deepest sum here (864 terms), so a correct
//!   kernel fails fewer than one element in 10^10.
//! - `||u_t * t||_2`: terms rounded on their own before the sum (the attention's probabilities,
//!   rounded to FP16 before `P V`): Hoeffding's inequality on `sum delta_j t_j` with independent
//!   `|delta_j| <= u_t` (Higham and Mary, Lemma 2.3) gives `lambda * ||u_t t||_2`.
//! - The factor 2: when `y_dev` and `y` lie in different FP16 binades the larger step can add up to
//!   the accumulated error once more.
//!
//! Truncation errors are not of mean zero: their sign follows the partial sum's. For zero-mean
//! terms (every leg's data) the partial sums wander and the drift stays of order `sqrt(n)`; for
//! terms of one sign it grows as about `n / 6` FP32 steps of `M`, which stays under `16 sqrt(n)` up
//! to `n` of about 9,000. Beyond that, or for data of one sign, use the deterministic `n * u_acc`.

#![expect(
    clippy::cast_precision_loss,
    reason = "term counts of at most a few thousand are exact in f64"
)]

use gpu_nn::reference::conv::{ConvOperands, conv, dwconv, max_blur};
use gpu_nn::shape::{Activation, AttnShape, ConvShape, Layout, MapShape};
use gpu_parity::{Agreement, Scale, compare_f16};
use half::f16;

/// The confidence multiplier of Higham and Mary's Theorem 3.1.
pub const LAMBDA: f64 = 8.0;
/// The largest relative error of one FP32 accumulation step, truncation included: `2^-23`.
pub const U_ACC: f64 = f32::EPSILON as f64;
/// FP16's unit roundoff (round to nearest): `2^-11`.
pub const U16: f64 = 1.0 / 2048.0;
/// FP16's subnormal step, the absolute error of rounding a value below `2^-14`: half of `2^-24`.
const SUBNORMAL_HALF_STEP: f64 = 1.0 / 33_554_432.0;
/// The epilogue's roundings after the sum: the product of an FP32 weight (where the terms are not
/// exact), alpha, bias, up to four in the activation (`exp`, an add, a divide, libdevice's 2 ulp
/// `exp` counted twice), the residual.
const EPILOGUE_ROUNDINGS: usize = 8;
/// Two FP16 binades: see the module text.
const BINADE: f64 = 2.0;

/// The largest slope of an activation, which carries an error of its input to its output.
pub fn lipschitz(act: Activation) -> f64 {
    match act {
        Activation::None | Activation::Relu | Activation::ReluAfterResidual => 1.0,
        // max of d/dx x sigma(x) = 1.0998 at x = 2.3994.
        Activation::Silu => 1.1,
        Activation::Sigmoid => 0.25,
        Activation::HardSigmoid => 1.0 / 6.0,
    }
}

/// The bound of an FP32 sum of `terms` terms of magnitude `magnitude` per element.
pub fn sum_bound(magnitude: &[f64], terms: usize) -> Vec<f64> {
    let gamma = BINADE * LAMBDA * ((terms + EPILOGUE_ROUNDINGS) as f64).sqrt() * U_ACC;
    magnitude.iter().map(|m| gamma * m).collect()
}

fn abs(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| x.abs()).collect()
}

/// `L * (sum |x w| + |bias|) + |residual|` of a convolution whose dense output has `pixels` pixels
/// per image and `channels` channels, through the oracle `body` (the dense, depthwise or any other
/// body over [`ConvOperands`]) run on absolute values with no activation.
pub fn conv_magnitude(
    op: &ConvOperands<'_, f64>,
    (pixels, channels): (usize, usize),
    body: impl Fn(&ConvOperands<'_, f64>) -> Vec<f64>,
) -> Vec<f64> {
    let (src, weight, bias) = (abs(op.src), abs(op.weight), abs(op.bias));
    let pre = body(&ConvOperands {
        src: &src,
        src_layout: op.src_layout,
        weight: &weight,
        wc: op.wc,
        bias: &bias,
        act: Activation::None,
        residual: None,
    });
    let slope = lipschitz(op.act);
    pre.iter()
        .enumerate()
        .map(|(i, p)| {
            let residual = op.residual.map_or(0.0, |r| {
                let (o, pixel) = (i % channels, i / channels);
                r.data[r.layout.at(pixel / pixels, pixel % pixels, o)].abs()
            });
            slope * p + residual
        })
        .collect()
}

/// The dense output geometry of a convolution: pixels per image and channels.
fn out_geometry(shape: &ConvShape) -> (usize, usize) {
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|error| panic!("conv shape: {error}"));
    (oh * ow, shape.c_out)
}

/// The bound of a dense convolution (tensor-core tiles): `k * k * c_in` exact products.
pub fn conv_bound(shape: &ConvShape, op: &ConvOperands<'_, f64>) -> Vec<f64> {
    sum_bound(
        &conv_magnitude(op, out_geometry(shape), |abs_op| conv(shape, abs_op)),
        shape.k * shape.k * shape.c_in,
    )
}

/// The bound of a depthwise convolution: `k * k` FP32 products of an FP16 value and an FP32 weight.
pub fn dw_bound(shape: &ConvShape, op: &ConvOperands<'_, f64>) -> Vec<f64> {
    sum_bound(
        &conv_magnitude(op, out_geometry(shape), |abs_op| dwconv(shape, abs_op)),
        shape.k * shape.k,
    )
}

/// FP16 tensors against the oracle under the per-element `bound`.
pub fn cmp16_bounded(got: &[f16], want: &[f16], bound: &[f64]) -> Agreement {
    compare_f16(got, want, Scale::PerElement(bound))
        .unwrap_or_else(|error| panic!("bounded comparison: {error}"))
}

/// The bound of the first layer: `uint8` planes over 255 (or centred), 27 FP32 products of an
/// FP16 weight, bias, activation. The pixel's division and the product round once each.
pub fn first_u8_bound(
    shape: &ConvShape,
    src: &[u8],
    (weight, wc): (&[f64], usize),
    bias: &[f64],
    (act, centred): (Activation, bool),
) -> Vec<f64> {
    let plane = shape.h * shape.w;
    let mut pixels = vec![0.0f64; shape.batch * plane * 3];
    for n in 0..shape.batch {
        for c in 0..3 {
            for p in 0..plane {
                let byte = f64::from(src[n * 3 * plane + c * plane + p]);
                let v = if centred {
                    (byte - 127.5) / 255.0
                } else {
                    byte / 255.0
                };
                pixels[(n * plane + p) * 3 + c] = v;
            }
        }
    }
    let op = ConvOperands {
        src: &pixels,
        src_layout: Layout::dense(shape.h, shape.w, 3),
        weight,
        wc,
        bias,
        act,
        residual: None,
    };
    // The division and the product are two more roundings per term.
    sum_bound(
        &conv_magnitude(&op, out_geometry(shape), |abs_op| conv(shape, abs_op)),
        shape.k * shape.k * 3 + 2,
    )
}

/// The bound of the max-blur pool: nine FP32 products of a 2 x 2 maximum and an FP32 weight. The
/// oracle on absolute values gives `sum |w| max |x|`, at least `sum |w| |max x|`.
pub fn maxblur_bound(m: &MapShape, src: &[f64], layout: Layout, weight: &[f64]) -> Vec<f64> {
    sum_bound(&max_blur(m, &abs(src), layout, &abs(weight)), 9)
}

/// The bound of the attention context `sum_j p_j v_j` (both arms): the probabilities rounded to
/// FP16 before `P V` (Hoeffding over the terms, `lambda * ||u_j p_j v_j||_2`, `u_j` FP16's unit
/// roundoff or its subnormal half step over `p_j`), the FP32 sums of `P V` and of the softmax
/// denominator (`lambda sqrt(n) u_acc`), and the logits' FP32 error (`q k` over `key_dim` exact
/// products, the scale, the `exp` and its argument), which moves each probability by at most twice
/// the largest logit error relative to it.
pub fn attn_bound(shape: &AttnShape, qkv: &[f64], layout: Layout) -> Vec<f64> {
    let AttnShape {
        batch,
        tokens,
        heads,
        key_dim: kd,
        head_dim: hd,
        scale,
    } = *shape;
    let span = 2 * kd + hd;
    let at = |n: usize, t: usize, head: usize, c: usize| qkv[layout.at(n, t, head * span + c)];
    context_bound(
        &ContextDims {
            batch,
            queries: tokens,
            keys: tokens,
            heads,
            key_dim: kd,
            value_dim: hd,
            scale,
        },
        &|n, t, head, c| at(n, t, head, c),
        &|n, t, head, c| at(n, t, head, kd + c),
        &|n, t, head, c| at(n, t, head, 2 * kd + c),
    )
}

/// The shape of the attention [`context_bound`] judges.
#[derive(Debug, Clone, Copy)]
pub struct ContextDims {
    /// Images.
    pub batch: usize,
    /// Query tokens per image.
    pub queries: usize,
    /// Key and value tokens per image.
    pub keys: usize,
    /// Heads.
    pub heads: usize,
    /// Query and key channels per head.
    pub key_dim: usize,
    /// Value channels per head.
    pub value_dim: usize,
    /// The score scale.
    pub scale: f32,
}

/// [`attn_bound`] for any layout of the three operands: each closure takes `(image, token, head,
/// channel of the head)` and returns the (FP16) value as an f64. The rule is the one above, with
/// the sums running over the keys.
pub fn context_bound(
    dims: &ContextDims,
    q: &dyn Fn(usize, usize, usize, usize) -> f64,
    k: &dyn Fn(usize, usize, usize, usize) -> f64,
    v: &dyn Fn(usize, usize, usize, usize) -> f64,
) -> Vec<f64> {
    let ContextDims {
        batch,
        queries,
        keys,
        heads,
        key_dim: kd,
        value_dim: hd,
        scale,
    } = *dims;
    let scale = f64::from(scale);
    let accumulate = LAMBDA * ((keys + EPILOGUE_ROUNDINGS) as f64).sqrt() * U_ACC;
    let mut out = Vec::with_capacity(batch * queries * heads * hd);
    for n in 0..batch {
        for query in 0..queries {
            for head in 0..heads {
                let scores: Vec<f64> = (0..keys)
                    .map(|j| {
                        scale
                            * (0..kd)
                                .map(|d| q(n, query, head, d) * k(n, j, head, d))
                                .sum::<f64>()
                    })
                    .collect();
                let terms_abs = (0..keys)
                    .map(|j| {
                        scale
                            * (0..kd)
                                .map(|d| (q(n, query, head, d) * k(n, j, head, d)).abs())
                                .sum::<f64>()
                    })
                    .fold(0.0f64, f64::max);
                let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let spread = scores
                    .iter()
                    .map(|s| (s - largest).abs())
                    .fold(0.0f64, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
                let total: f64 = exps.iter().sum();
                // A logit's error: its sum and scale (lambda sqrt(kd + 1) u_acc of |q||k| scale), the
                // argument of exp (one rounding of a value up to `spread`), exp (2 ulp). Twice that
                // moves a normalised probability; the denominator's sum adds its own.
                let logit = LAMBDA * ((kd + 1) as f64).sqrt() * U_ACC * terms_abs
                    + U_ACC * spread
                    + 2.0 * U_ACC;
                let relative = 2.0 * logit + accumulate;
                for e in 0..hd {
                    let (mut m1, mut sq) = (0.0f64, 0.0f64);
                    for (j, e_j) in exps.iter().enumerate() {
                        let t = (e_j / total * v(n, j, head, e)).abs();
                        m1 += t;
                        // The kernel rounds exp(s - running max) >= e_j to FP16.
                        let u = U16.max(SUBNORMAL_HALF_STEP / e_j);
                        sq += (u * t) * (u * t);
                    }
                    out.push(BINADE * (LAMBDA * sq.sqrt() + relative * m1));
                }
            }
        }
    }
    out
}
