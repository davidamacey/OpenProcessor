//! The blocks of the vision transformer as `PyTorch` states them, in FP32 storage with f64
//! accumulation: the oracle the lowering and the kernels are judged against. Row-major `[rows][c]`
//! slices; nothing here knows a buffer, a view or a kernel.

/// Layer norm of every row of width `d`: `(x - mean) / sqrt(var + eps) * w + b`, biased variance.
///
/// # Panics
///
/// When `x` is not whole rows of `d` or the gain or bias is not `d` long.
#[must_use]
pub fn layer_norm(x: &[f32], d: usize, (w, b): (&[f32], &[f32]), eps: f64) -> Vec<f32> {
    assert!(x.len().is_multiple_of(d) && w.len() == d && b.len() == d);
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / d as f64;
        let var = row
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / d as f64;
        let rstd = 1.0 / (var + eps).sqrt();
        out.extend(row.iter().zip(w.iter().zip(b)).map(|(v, (g, o))| {
            ((f64::from(*v) - mean) * rstd * f64::from(*g) + f64::from(*o)) as f32
        }));
    }
    out
}

/// `x * weight^T + bias` over `rows` rows of `k` values; `weight` is `[n][k]` (`F.linear`).
///
/// # Panics
///
/// When an operand is not the size the shape says.
#[must_use]
pub fn linear(x: &[f32], k: usize, weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let n = bias.len();
    assert!(x.len().is_multiple_of(k) && weight.len() == n * k);
    let mut out = Vec::with_capacity(x.len() / k * n);
    for row in x.chunks(k) {
        for (o, bo) in bias.iter().enumerate() {
            let dot: f64 = row
                .iter()
                .zip(&weight[o * k..(o + 1) * k])
                .map(|(a, w)| f64::from(*a) * f64::from(*w))
                .sum();
            out.push((dot + f64::from(*bo)) as f32);
        }
    }
    out
}

/// The exact GELU, `x * (1 + erf(x / sqrt 2)) / 2` (`nn.GELU()`), in f64.
#[must_use]
pub fn gelu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|v| {
            let v = f64::from(*v);
            (0.5 * v * (1.0 + libm::erf(v * std::f64::consts::FRAC_1_SQRT_2))) as f32
        })
        .collect()
}

/// Elementwise sum.
///
/// # Panics
///
/// When the lengths differ.
#[must_use]
pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// `rotate_half` rotary embedding of `PyTorch`'s interleaved pairs, per head: with the pair `(x1,
/// x2) = (x[2m], x[2m + 1])`, `out = x * cos + (-x2, x1) * sin`. `x` is `[tokens][heads * head_dim]`
/// and the tables `[tokens][head_dim]`, shared by the heads.
///
/// # Panics
///
/// When the operands are not the sizes the shape says.
#[must_use]
pub fn rope_interleaved(
    x: &[f32],
    heads: usize,
    head_dim: usize,
    (cos, sin): (&[f32], &[f32]),
) -> Vec<f32> {
    let width = heads * head_dim;
    assert!(x.len().is_multiple_of(width) && cos.len() == x.len() / width * head_dim);
    let mut out = x.to_vec();
    for (t, row) in out.chunks_mut(width).enumerate() {
        for head in row.chunks_mut(head_dim) {
            let source = head.to_vec();
            for m in 0..head_dim / 2 {
                let (a, b) = (source[2 * m], source[2 * m + 1]);
                let table = t * head_dim + 2 * m;
                head[2 * m] = a * cos[table] - b * sin[table];
                head[2 * m + 1] = b * cos[table + 1] + a * sin[table + 1];
            }
        }
    }
    out
}

/// Attention of `q` (`[lq][heads * head_dim]`) over `k` and `v` (`[lk][heads * head_dim]`), per
/// head `softmax(scale * q k^T) v` (`F.scaled_dot_product_attention`), in f64.
///
/// # Panics
///
/// When the operands are not the sizes the shape says.
#[must_use]
pub fn attention(
    qkv: (&[f32], &[f32], &[f32]),
    heads: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<f32> {
    attention_masked(qkv, heads, head_dim, scale, false)
}

/// [`attention`] with an optional causal mask: query `i` attends to keys `0..=i` only
/// (`is_causal=True`), as the text tower of PE does.
///
/// # Panics
///
/// When the operands are not the sizes the shape says, or `causal` with more queries than keys.
#[must_use]
pub fn attention_masked(
    (q, k, v): (&[f32], &[f32], &[f32]),
    heads: usize,
    head_dim: usize,
    scale: f64,
    causal: bool,
) -> Vec<f32> {
    let width = heads * head_dim;
    let (lq, lk) = (q.len() / width, k.len() / width);
    assert!(q.len() == lq * width && k.len() == lk * width && v.len() == k.len());
    let mut out = Vec::with_capacity(lq * width);
    for qi in 0..lq {
        for h in 0..heads {
            let base = h * head_dim;
            let query = &q[qi * width + base..qi * width + base + head_dim];
            let visible = if causal { qi + 1 } else { lk };
            assert!(visible <= lk, "a causal mask needs a key for every query");
            let scores: Vec<f64> = (0..visible)
                .map(|j| {
                    let key = &k[j * width + base..j * width + base + head_dim];
                    scale
                        * query
                            .iter()
                            .zip(key)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            out.extend((0..head_dim).map(|d| {
                let sum: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(j, p)| p * f64::from(v[j * width + base + d]))
                    .sum();
                (sum / total) as f32
            }));
        }
    }
    out
}

/// `x / max(||x||, eps)` (`F.normalize(x, dim=-1)`).
#[must_use]
pub fn l2_normalize(x: &[f32], eps: f64) -> Vec<f32> {
    let norm = x
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(eps);
    x.iter().map(|v| (f64::from(*v) / norm) as f32).collect()
}
