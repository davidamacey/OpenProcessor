//! The layer norm's oracle with its per-element error scale, for the tests that judge
//! `max_scaled_excess` (the host numerics and the device legs). Included by path, so a test binary
//! that does not judge a scaled row does not carry it.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a malformed fixture must fail the test"
)]

use gpu_nn::reference::norm::layernorm;
use gpu_parity::{Agreement, Scale, compare_f16};
use half::f16;

/// The oracle of the quantised inputs, and the layer norm's error scale per element:
/// `(|x - mean| + |mean|) * rstd * |w| + |b|` (plan section 7).
pub fn layernorm_oracle(x: &[f64], w: &[f64], b: &[f64], eps: f32) -> (Vec<f64>, Vec<f64>) {
    let want = layernorm(x, w, b, f64::from(eps));
    let d = w.len();
    let mut scale = Vec::new();
    for row in x.chunks(d) {
        let mean = row.iter().sum::<f64>() / d as f64;
        let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d as f64;
        let rstd = 1.0 / (variance + f64::from(eps)).sqrt();
        scale.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| ((v - mean).abs() + mean.abs()) * rstd * w[i].abs() + b[i].abs()),
        );
    }
    (want, scale)
}

/// FP16 tensors against the oracle with the per-element error scale.
pub fn cmp16_scaled(got: &[f16], want: &[f16], scale: &[f64]) -> Agreement {
    compare_f16(got, want, Scale::PerElement(scale)).unwrap()
}
