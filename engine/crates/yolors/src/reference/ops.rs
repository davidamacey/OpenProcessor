//! The operations of the modules, one function each, on NCHW tensors.

use super::tensor::Tensor;

/// The activation of a convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// None.
    None,
    /// `x * sigmoid(x)`.
    Silu,
}

fn activate(v: f32, act: Act) -> f32 {
    match act {
        Act::None => v,
        Act::Silu => v / (1.0 + (-v).exp()),
    }
}

/// `nn.Conv2d` with `groups`, padding `(k - 1) / 2` and a bias, then the activation. The sum is in `f64`.
///
/// # Panics
///
/// When the weight does not fit the input's channels.
pub fn conv2d(
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    (stride, groups): (usize, usize),
    act: Act,
) -> Tensor {
    let (n, c, h, wd) = x.dims();
    let (o, ipg, kh, kw) = w.dims();
    assert_eq!(
        ipg * groups,
        c,
        "weight {:?} on {c} channels in {groups} groups",
        w.shape
    );
    let pad = (kh - 1) / 2;
    let (oh, ow) = (
        (h + 2 * pad - kh) / stride + 1,
        (wd + 2 * pad - kw) / stride + 1,
    );
    let opg = o / groups;
    let mut out = vec![0.0f32; n * o * oh * ow];
    for ni in 0..n {
        for oc in 0..o {
            let group = oc / opg;
            for y in 0..oh {
                for xx in 0..ow {
                    let mut acc = 0.0f64;
                    for ic in 0..ipg {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let (iy, ix) = (
                                    (y * stride + ky) as i64 - pad as i64,
                                    (xx * stride + kx) as i64 - pad as i64,
                                );
                                if iy < 0 || ix < 0 || iy >= h as i64 || ix >= wd as i64 {
                                    continue;
                                }
                                let xv = x.data[((ni * c + group * ipg + ic) * h + iy as usize)
                                    * wd
                                    + ix as usize];
                                acc += f64::from(xv)
                                    * f64::from(w.data[((oc * ipg + ic) * kh + ky) * kw + kx]);
                            }
                        }
                    }
                    let v = (acc + f64::from(b.data[oc])) as f32;
                    out[((ni * o + oc) * oh + y) * ow + xx] = activate(v, act);
                }
            }
        }
    }
    Tensor::new(vec![n, o, oh, ow], out)
}

/// `ConvTranspose2d(c, c, 2, 2)` with a bias: `w` is `[ic, oc, 2, 2]`, the output `[n, oc, 2h, 2w]`; each
/// output pixel is one input pixel times its tap's matrix. The sum is in `f64`.
#[must_use]
pub fn conv_transpose2(x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
    let (n, c, h, wd) = x.dims();
    let o = w.shape[1];
    let mut out = Vec::with_capacity(n * o * 4 * h * wd);
    for ni in 0..n {
        for oc in 0..o {
            for y in 0..2 * h {
                for xx in 0..2 * wd {
                    let acc: f64 = (0..c)
                        .map(|ic| {
                            f64::from(x.data[((ni * c + ic) * h + y / 2) * wd + xx / 2])
                                * f64::from(w.data[((ic * o + oc) * 2 + y % 2) * 2 + xx % 2])
                        })
                        .sum();
                    out.push((acc + f64::from(b.data[oc])) as f32);
                }
            }
        }
    }
    Tensor::new(vec![n, o, 2 * h, 2 * wd], out)
}

/// `x + y`.
///
/// # Panics
///
/// When the shapes differ.
#[must_use]
pub fn add(x: &Tensor, y: &Tensor) -> Tensor {
    assert_eq!(x.shape, y.shape);
    Tensor::new(
        x.shape.clone(),
        x.data.iter().zip(&y.data).map(|(a, b)| a + b).collect(),
    )
}

/// Channels `[from, from + count)`.
#[must_use]
pub fn channels(x: &Tensor, from: usize, count: usize) -> Tensor {
    let (n, c, h, w) = x.dims();
    let plane = h * w;
    let mut data = Vec::with_capacity(n * count * plane);
    for ni in 0..n {
        data.extend_from_slice(&x.data[(ni * c + from) * plane..(ni * c + from + count) * plane]);
    }
    Tensor::new(vec![n, count, h, w], data)
}

/// `torch.cat(parts, 1)`.
///
/// # Panics
///
/// When the parts differ in batch or size.
#[must_use]
pub fn concat(parts: &[&Tensor]) -> Tensor {
    let (n, _, h, w) = parts[0].dims();
    let total: usize = parts.iter().map(|p| p.dims().1).sum();
    let mut data = Vec::with_capacity(n * total * h * w);
    for ni in 0..n {
        for p in parts {
            let (pn, pc, ph, pw) = p.dims();
            assert_eq!((pn, ph, pw), (n, h, w), "concat of unequal maps");
            data.extend_from_slice(&p.data[ni * pc * h * w..(ni + 1) * pc * h * w]);
        }
    }
    Tensor::new(vec![n, total, h, w], data)
}

/// `nn.MaxPool2d(5, stride=1, padding=2)`.
#[must_use]
pub fn maxpool5(x: &Tensor) -> Tensor {
    let (n, c, h, w) = x.dims();
    let mut out = Vec::with_capacity(x.data.len());
    for plane in x.data.chunks(h * w).take(n * c) {
        for y in 0..h {
            for xx in 0..w {
                let mut best = f32::NEG_INFINITY;
                for dy in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                    for dx in xx.saturating_sub(2)..=(xx + 2).min(w - 1) {
                        best = best.max(plane[dy * w + dx]);
                    }
                }
                out.push(best);
            }
        }
    }
    Tensor::new(x.shape.clone(), out)
}

/// `nn.Upsample(scale_factor=2, mode="nearest")`.
#[must_use]
pub fn upsample2(x: &Tensor) -> Tensor {
    let (n, c, h, w) = x.dims();
    let mut out = Vec::with_capacity(4 * x.data.len());
    for plane in x.data.chunks(h * w).take(n * c) {
        for y in 0..2 * h {
            for xx in 0..2 * w {
                out.push(plane[(y / 2) * w + xx / 2]);
            }
        }
    }
    Tensor::new(vec![n, c, 2 * h, 2 * w], out)
}

/// The tokens-by-heads attention of `Attention.forward` on the fused `qkv` map: returns
/// `(v @ softmax((q * scale)^T k)^T, v)` with `v` as `[n, heads * head_dim, h, w]`.
///
/// # Panics
///
/// When the channels do not match the heads.
#[must_use]
pub fn attention_core(
    qkv: &Tensor,
    (heads, key_dim, head_dim): (usize, usize, usize),
) -> (Tensor, Tensor) {
    let (n, c, h, w) = qkv.dims();
    let tokens = h * w;
    let span = 2 * key_dim + head_dim;
    assert_eq!(c, heads * span, "qkv channels");
    let scale = (key_dim as f64).powf(-0.5) as f32;
    let at = |ni: usize, head: usize, ch: usize, t: usize| {
        qkv.data[(ni * c + head * span + ch) * tokens + t]
    };
    let mut ctx = vec![0.0f32; n * heads * head_dim * tokens];
    let mut v = vec![0.0f32; ctx.len()];
    for ni in 0..n {
        for head in 0..heads {
            for q in 0..tokens {
                let scores: Vec<f64> = (0..tokens)
                    .map(|j| {
                        (0..key_dim)
                            .map(|d| {
                                f64::from(at(ni, head, d, q) * scale)
                                    * f64::from(at(ni, head, key_dim + d, j))
                            })
                            .sum()
                    })
                    .collect();
                let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
                let total: f64 = exps.iter().sum();
                for e in 0..head_dim {
                    let sum: f64 = (0..tokens)
                        .map(|j| f64::from(at(ni, head, 2 * key_dim + e, j)) * (exps[j] / total))
                        .sum();
                    let slot = (ni * heads * head_dim + head * head_dim + e) * tokens + q;
                    ctx[slot] = sum as f32;
                    v[slot] = at(ni, head, 2 * key_dim + e, q);
                }
            }
        }
    }
    let shape = vec![n, heads * head_dim, h, w];
    (Tensor::new(shape.clone(), ctx), Tensor::new(shape, v))
}
