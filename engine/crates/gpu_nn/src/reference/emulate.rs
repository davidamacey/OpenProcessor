//! The kernels' arithmetic as written, on the host.
//!
//! Each function does what the device kernel does, in the same precision and the same order of
//! operations: FP32 arithmetic, one rounding on an FP16 store, and for a row reduction the
//! kernel's order of additions (strided partial sums per thread, an xor butterfly inside each
//! warp, another across the warps). A limit in `engine/kernels/tolerances.toml` is twice the
//! largest of this emulation's error against the f64 oracle, the device's and the oracle's against
//! the framework (plan section 7, rung 2).
//!
//! The device may differ from this in two ways the GPU legs measure: it may contract a multiply
//! and an add into one fused operation, and its `exp`, `sqrt` and division round as the PTX
//! instruction the compiler picks does.

use super::elementwise::channel_of;
use super::storage::Storage;

/// Threads per block of the row kernels (`op-nn-kernels` `norm::ROW_THREADS`; the `kernel_abi` test
/// keeps the two equal).
pub const ROW_THREADS: usize = 256;

/// Lanes of a warp.
pub(crate) const WARP: usize = 32;

/// What every lane holds after an xor butterfly over `lanes` (all lanes equal, as the device's).
pub(crate) fn butterfly(mut lanes: [f32; WARP], combine: impl Fn(f32, f32) -> f32) -> f32 {
    let mut offset = WARP / 2;
    while offset > 0 {
        let previous = lanes;
        for (lane, slot) in lanes.iter_mut().enumerate() {
            *slot = combine(previous[lane], previous[lane ^ offset]);
        }
        offset /= 2;
    }
    lanes[0]
}

/// The sum a block reduces `values` (one per thread, at most 1,024) to, as device `block_sum`:
/// each warp's xor butterfly, then one across the warps' partials. Missing lanes and warps add 0.
///
/// # Panics
///
/// When `values` holds more than 1,024 values: a block has at most 32 warps.
pub fn block_sum(values: &[f32]) -> f32 {
    assert!(
        values.len() <= WARP * WARP,
        "a block has at most 1,024 threads"
    );
    let mut partials = [0.0f32; WARP];
    for (warp, chunk) in values.chunks(WARP).enumerate() {
        let mut lanes = [0.0f32; WARP];
        lanes[..chunk.len()].copy_from_slice(chunk);
        partials[warp] = butterfly(lanes, |a, b| a + b);
    }
    butterfly(partials, |a, b| a + b)
}

/// Each of [`ROW_THREADS`] threads' sum of `term(i)` over `i = t, t + ROW_THREADS, ...` below `d`,
/// in that order.
pub(crate) fn strided_sums(d: usize, term: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..ROW_THREADS)
        .map(|thread| {
            let mut sum = 0.0f32;
            let mut i = thread;
            while i < d {
                sum += term(i);
                i += ROW_THREADS;
            }
            sum
        })
        .collect()
}

fn map<S: Storage>(x: &[S], f: impl Fn(f32) -> f32) -> Vec<S> {
    x.iter().map(|v| S::store(f(v.load()))).collect()
}

/// `ReLU`: a NaN and a `-0.0` stay as they are.
pub fn relu<S: Storage>(x: &[S]) -> Vec<S> {
    map(x, |v| if v < 0.0 { 0.0 } else { v })
}

/// `SiLU`: `x / (1 + exp(-x))`.
pub fn silu<S: Storage>(x: &[S]) -> Vec<S> {
    map(x, |v| v / (1.0 + (-v).exp()))
}

/// Exact-erf GELU: `x * 0.5 * (1 + erff(x * FRAC_1_SQRT_2))`, with `libm`'s single-precision `erff`
/// standing for libdevice's.
pub fn gelu_erf<S: Storage>(x: &[S]) -> Vec<S> {
    map(x, |v| {
        v * 0.5 * (1.0 + libm::erff(v * std::f32::consts::FRAC_1_SQRT_2))
    })
}

/// `PReLU` with one slope per channel; `plane` is `H * W` for NCHW and 1 for a channels-last layout.
///
/// # Panics
///
/// When `plane` or `slope` is empty, or `slope` is shorter than `channels`.
pub fn prelu<S: Storage>(x: &[S], slope: &[S], plane: usize, channels: usize) -> Vec<S> {
    x.iter()
        .enumerate()
        .map(|(i, v)| {
            let value = v.load();
            S::store(if value < 0.0 {
                value * slope[channel_of(i, plane, channels)].load()
            } else {
                value
            })
        })
        .collect()
}

/// The per-channel bias add: one FP32 addition, one rounding.
///
/// # Panics
///
/// When `plane` is zero or `bias` is shorter than `channels`.
pub fn bias<S: Storage>(x: &[S], bias: &[S], plane: usize, channels: usize) -> Vec<S> {
    x.iter()
        .enumerate()
        .map(|(i, v)| S::store(v.load() + bias[channel_of(i, plane, channels)].load()))
        .collect()
}

/// The residual add: one FP32 addition, one rounding.
///
/// # Panics
///
/// When `r` is shorter than `x`.
pub fn residual<S: Storage>(x: &[S], r: &[S]) -> Vec<S> {
    x.iter()
        .zip(r)
        .map(|(a, b)| S::store(a.load() + b.load()))
        .collect()
}

/// Layer norm of each row of `w.len()` values: FP32 mean, then biased variance about the FP32
/// mean, `1 / sqrt(var + eps)`, and `(x - mean) * rstd * w + b` rounded once.
///
/// # Panics
///
/// When `w` is empty or `x` is not whole rows of `w.len()`.
pub fn layernorm<S: Storage>(x: &[S], w: &[S], b: &[S], eps: f32) -> Vec<S> {
    let d = w.len();
    assert!(
        d > 0 && x.len().is_multiple_of(d) && b.len() == d,
        "layernorm shape"
    );
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let mean = block_sum(&strided_sums(d, |i| row[i].load())) / d as f32;
        let variance = block_sum(&strided_sums(d, |i| {
            let centred = row[i].load() - mean;
            centred * centred
        })) / d as f32;
        let rstd = 1.0 / (variance + eps).sqrt();
        out.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| S::store((v.load() - mean) * rstd * w[i].load() + b[i].load())),
        );
    }
    out
}

/// Softmax of each row of `d` values: `exp(x - max)` summed in the block's order, divided by the
/// sum, one rounding.
///
/// # Panics
///
/// When `d` is zero or `x` is not whole rows.
pub fn softmax<S: Storage>(x: &[S], d: usize) -> Vec<S> {
    assert!(d > 0 && x.len().is_multiple_of(d), "softmax shape");
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let largest = row.iter().fold(f32::NEG_INFINITY, |a, v| a.max(v.load()));
        let sum = block_sum(&strided_sums(d, |i| (row[i].load() - largest).exp()));
        out.extend(
            row.iter()
                .map(|v| S::store((v.load() - largest).exp() / sum)),
        );
    }
    out
}

/// L2 normalisation of each row of `d` values: the sum of squares in the block's order, its
/// square root floored at `eps`, one division per element, one rounding.
///
/// # Panics
///
/// When `d` is zero or `x` is not whole rows.
pub fn l2norm<S: Storage>(x: &[S], d: usize, eps: f32) -> Vec<S> {
    assert!(d > 0 && x.len().is_multiple_of(d), "l2norm shape");
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let norm = block_sum(&strided_sums(d, |i| row[i].load() * row[i].load())).sqrt();
        let denominator = norm.max(eps);
        out.extend(row.iter().map(|v| S::store(v.load() / denominator)));
    }
    out
}
