//! Planted defects against the tolerance classes (plan section 7, rung 2): each kernel's arithmetic
//! is emulated on the host in the kernel's order and precision, once as written (it must pass its
//! row) and once with a defect a kernel could plausibly carry (it must miss its limit by at least
//! [`PLANTED_MARGIN`]). This keeps limits from being loose enough to pass a real bug. The method
//! is the sibling transcription project's `ot-nn/tests/kernel_numerics`.

use std::num::FpCategory;
use std::path::Path;

use gpu_parity::{
    Agreement, PLANTED_MARGIN, Scale, Tolerance, ToleranceFile, compare_f16, compare_f32,
};
use half::f16;

fn tolerance(kernel: &str) -> Tolerance {
    ToleranceFile::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kernel_tolerances.toml"),
    )
    .expect("the fixture parses")
    .tolerance_for(kernel)
    .expect("the fixture has the kernel")
}

/// Deterministic values in `[-1, 1)` (xorshift32).
fn values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (f64::from(state) / f64::from(u32::MAX)).mul_add(2.0, -1.0) as f32
        })
        .collect()
}

fn halves(v: &[f32]) -> Vec<f16> {
    v.iter().map(|x| f16::from_f32(*x)).collect()
}

fn passes(kernel: &str, agreement: &Agreement) {
    let ratio = tolerance(kernel).worst_ratio(agreement);
    eprintln!("{kernel}, as written: {ratio:.3} of the limit; {agreement:?}");
    let verdict = tolerance(kernel).check(agreement);
    assert!(
        verdict.is_ok(),
        "{kernel}: {:?} {agreement:?}",
        verdict.failures
    );
}

fn caught(kernel: &str, agreement: &Agreement, what: &str) {
    let ratio = tolerance(kernel)
        .check_planted(agreement, what, PLANTED_MARGIN)
        .expect("the planted defect is caught by the margin");
    eprintln!("{kernel}, {what}: {ratio:.1} times the limit; {agreement:?}");
    assert!(!tolerance(kernel).check(agreement).is_ok());
}

/// Rows of `width` FP16 inputs, layer-normalised with unit gain and no bias.
struct LayerNorm {
    input: Vec<f16>,
    width: usize,
}

impl LayerNorm {
    fn new() -> Self {
        let width = 64;
        let raw = values(width * 200, 7);
        // A mean away from zero so the statistics matter.
        Self {
            input: halves(&raw.iter().map(|x| x * 3.0 + 0.5).collect::<Vec<_>>()),
            width,
        }
    }

    /// The f64 oracle: biased variance, output rounded once, with the error scale of each element.
    fn reference(&self) -> (Vec<f16>, Vec<f64>) {
        let (mut out, mut scale) = (Vec::new(), Vec::new());
        for row in self.input.chunks(self.width) {
            let x: Vec<f64> = row.iter().map(|v| f64::from(*v)).collect();
            let n = x.len() as f64;
            let mean = x.iter().sum::<f64>() / n;
            let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            let rstd = 1.0 / (var + 1e-5).sqrt();
            for v in &x {
                out.push(f16::from_f64((v - mean) * rstd));
                scale.push(((v - mean).abs() + mean.abs()) * rstd);
            }
        }
        (out, scale)
    }

    /// The kernel as written: FP32 sums in sequence, biased variance. `unbiased` divides by n - 1.
    fn emulate(&self, unbiased: bool) -> Vec<f16> {
        let mut out = Vec::new();
        for row in self.input.chunks(self.width) {
            let x: Vec<f32> = row.iter().map(|v| f32::from(*v)).collect();
            let n = x.len() as f32;
            let mean = x.iter().sum::<f32>() / n;
            let divisor = if unbiased { n - 1.0 } else { n };
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / divisor;
            let rstd = 1.0 / (var + 1e-5).sqrt();
            out.extend(x.iter().map(|v| f16::from_f32((v - mean) * rstd)));
        }
        out
    }
}

#[test]
fn layernorm_as_written_passes_and_unbiased_variance_is_caught() {
    let case = LayerNorm::new();
    let (want, scale) = case.reference();
    let compare = |got: &[f16]| compare_f16(got, &want, Scale::PerElement(&scale)).unwrap();
    passes("layernorm_f16", &compare(&case.emulate(false)));
    caught(
        "layernorm_f16",
        &compare(&case.emulate(true)),
        "unbiased variance (n - 1)",
    );
}

/// FP16 inputs whose `tanh` lands in the FP16 subnormal range for a quarter of them.
fn tanh_inputs() -> Vec<f16> {
    let wide = values(3000, 11);
    let tiny = values(1000, 13).into_iter().map(|x| x * 5e-5);
    halves(&wide.into_iter().chain(tiny).collect::<Vec<_>>())
}

#[test]
fn tanh_as_written_passes_and_a_subnormal_flush_is_caught() {
    let input = tanh_inputs();
    let want: Vec<f16> = input
        .iter()
        .map(|x| f16::from_f64(f64::from(*x).tanh()))
        .collect();
    let written: Vec<f16> = input
        .iter()
        .map(|x| f16::from_f32(f32::from(*x).tanh()))
        .collect();
    let flushed: Vec<f16> = written
        .iter()
        .map(|y| {
            if y.classify() == FpCategory::Subnormal {
                f16::ZERO
            } else {
                *y
            }
        })
        .collect();
    passes(
        "tanh_f16",
        &compare_f16(&written, &want, Scale::Plain).unwrap(),
    );
    caught(
        "tanh_f16",
        &compare_f16(&flushed, &want, Scale::Plain).unwrap(),
        "FP16 subnormals flushed to zero",
    );
}

#[test]
fn mean_pool_as_written_passes_and_a_dropped_chunk_is_caught() {
    const CHUNK: usize = 32;
    let (tokens, width) = (100, 48);
    let rows = values(tokens * width, 17);
    let want: Vec<f32> = (0..width)
        .map(|c| {
            let sum: f64 = (0..tokens).map(|t| f64::from(rows[t * width + c])).sum();
            (sum / tokens as f64) as f32
        })
        .collect();
    // The kernel sums the tokens in FP32; the defect stops at the last whole chunk of 32.
    let pooled = |used: usize| -> Vec<f32> {
        (0..width)
            .map(|c| (0..used).map(|t| rows[t * width + c]).sum::<f32>() / tokens as f32)
            .collect()
    };
    passes(
        "mean_pool_f32",
        &compare_f32(&pooled(tokens), &want).unwrap(),
    );
    caught(
        "mean_pool_f32",
        &compare_f32(&pooled(tokens / CHUNK * CHUNK), &want).unwrap(),
        "the last partial chunk of tokens dropped",
    );
}

#[test]
fn a_copy_that_flips_one_bit_is_caught_by_the_exact_class() {
    let input = halves(&values(2048, 19));
    passes(
        "copy_f16",
        &compare_f16(&input, &input, Scale::Plain).unwrap(),
    );
    let mut flipped = input.clone();
    flipped[1000] = f16::from_bits(flipped[1000].to_bits() ^ 1);
    caught(
        "copy_f16",
        &compare_f16(&flipped, &input, Scale::Plain).unwrap(),
        "one mantissa bit flipped",
    );
}
