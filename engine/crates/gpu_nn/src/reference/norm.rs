//! Oracles of the layer-norm and softmax kernels.

/// Layer norm of each row of `w.len()` values: biased variance,
/// `(x - mean) / sqrt(var + eps) * w + b`, in f64.
///
/// # Panics
///
/// When `w` is empty or `x` is not whole rows.
pub fn layernorm(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let d = w.len();
    assert!(
        d > 0 && x.len().is_multiple_of(d) && b.len() == d,
        "layernorm shape"
    );
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let mean = row.iter().sum::<f64>() / d as f64;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
        let rstd = 1.0 / (variance + eps).sqrt();
        out.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| (v - mean) * rstd * w[i] + b[i]),
        );
    }
    out
}

/// Softmax of each row of `d` values, in f64.
///
/// # Panics
///
/// When `d` is zero or `x` is not whole rows.
pub fn softmax(x: &[f64], d: usize) -> Vec<f64> {
    assert!(d > 0 && x.len().is_multiple_of(d), "softmax shape");
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let largest = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|v| (v - largest).exp()).collect();
        let sum: f64 = exps.iter().sum();
        out.extend(exps.iter().map(|e| e / sum));
    }
    out
}

/// L2 normalisation of each row of `d` values, in f64: `x / max(sqrt(sum x^2), eps)`.
///
/// # Panics
///
/// When `d` is zero or `x` is not whole rows.
pub fn l2norm(x: &[f64], d: usize, eps: f64) -> Vec<f64> {
    assert!(d > 0 && x.len().is_multiple_of(d), "l2norm shape");
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        let denominator = norm.max(eps);
        out.extend(row.iter().map(|v| v / denominator));
    }
    out
}

/// The flag of each image of `per_image` values: 1 when it holds a NaN or an infinity, else 0. The
/// oracle of `norm_finite_flag_f32`.
///
/// # Panics
///
/// When `per_image` is zero or `x` is not whole images.
#[must_use]
pub fn finite_flags(x: &[f32], per_image: usize) -> Vec<u32> {
    assert!(
        per_image > 0 && x.len().is_multiple_of(per_image),
        "finite_flags shape"
    );
    x.chunks(per_image)
        .map(|image| u32::from(image.iter().any(|v| !v.is_finite())))
        .collect()
}
