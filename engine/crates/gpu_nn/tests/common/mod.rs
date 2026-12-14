//! Helpers of the numerics and GPU tests: data, the tolerance rows and the judge.
//!
//! `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing: the way to re-measure the
//! limits of `tolerances.toml` after a kernel's arithmetic changes.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "helper functions outside #[test] fns: a malformed fixture must fail the test"
)]

use std::path::Path;

use gpu_parity::{Agreement, Scale, Tolerance, ToleranceFile, compare_f16, compare_f32};
use half::f16;

pub fn tolerance(kernel: &str) -> Tolerance {
    ToleranceFile::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/tolerances.toml"),
    )
    .expect("engine/kernels/tolerances.toml parses")
    .tolerance_for(kernel)
    .unwrap_or_else(|error| panic!("{kernel}: {error}"))
}

pub fn measuring() -> bool {
    gpu_parity::inputs::optional("OP_NUMERICS_MEASURE").is_some_and(|value| value == "1")
}

/// Prints the figures and checks the kernel's row.
pub fn passes(kernel: &str, case: &str, agreement: &Agreement) {
    eprintln!("{kernel} [{case}]: {agreement:?}");
    if measuring() {
        return;
    }
    let verdict = tolerance(kernel).check(agreement);
    assert!(verdict.is_ok(), "{kernel} [{case}]: {:?}", verdict.failures);
}

/// Deterministic values in `[low, high)` (xorshift32).
pub fn values(len: usize, seed: u32, low: f32, high: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = f64::from(state) / f64::from(u32::MAX);
            (f64::from(low) + unit * f64::from(high - low)) as f32
        })
        .collect()
}

pub fn halves(v: &[f32]) -> Vec<f16> {
    v.iter().map(|x| f16::from_f32(*x)).collect()
}

pub fn wide(v: &[f16]) -> Vec<f64> {
    v.iter().map(|x| f64::from(*x)).collect()
}

pub fn wide32(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| f64::from(*x)).collect()
}

pub fn cmp16(got: &[f16], want: &[f16]) -> Agreement {
    compare_f16(got, want, Scale::Plain).unwrap()
}

pub fn cmp32(got: &[f32], want: &[f32]) -> Agreement {
    compare_f32(got, want).unwrap()
}

/// The oracle's value rounded once to each storage type.
pub fn round16(oracle: impl Iterator<Item = f64>) -> Vec<f16> {
    oracle.map(f16::from_f64).collect()
}

pub fn round32(oracle: impl Iterator<Item = f64>) -> Vec<f32> {
    oracle.map(|v| v as f32).collect()
}
