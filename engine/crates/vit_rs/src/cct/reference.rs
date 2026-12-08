//! The plate reader as `fast-plate-ocr`'s graph computes it (`export/weights/identity_text_numpy.py`
//! states the same model op by op), on the checkpoint's own tensors: FP32 storage with f64
//! accumulation, the oracle the lowering and the kernels are judged against. Images are NHWC rows
//! (`[h * w][channels]`); convolution weights are `PyTorch`'s `[oc][ic][ky][kx]`.

use crate::SpecError;
use crate::reference::ops::{add, attention, linear};
use crate::weights::{Checkpoint, LoadError};

use super::spec::CctSpec;
use super::tensors::block_names;

/// `SiLU`, `x / (1 + e^-x)`, in f64.
#[must_use]
pub fn silu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|v| {
            let v = f64::from(*v);
            (v / (1.0 + (-v).exp())) as f32
        })
        .collect()
}

/// Dynamic tanh over rows of `gamma.len()` values: `gamma * tanh(alpha * x) + beta`, in f64.
///
/// # Panics
///
/// When `x` is not whole rows or `beta` is not as long as `gamma`.
#[must_use]
pub fn dyt(x: &[f32], alpha: f32, (gamma, beta): (&[f32], &[f32])) -> Vec<f32> {
    let d = gamma.len();
    assert!(x.len().is_multiple_of(d) && beta.len() == d);
    x.iter()
        .enumerate()
        .map(|(i, v)| {
            let c = i % d;
            (f64::from(gamma[c]) * (f64::from(alpha) * f64::from(*v)).tanh() + f64::from(beta[c]))
                as f32
        })
        .collect()
}

/// The geometry of a convolution over an NHWC image.
#[derive(Debug, Clone, Copy)]
pub struct ConvGeometry {
    /// Input height and width.
    pub hw: (usize, usize),
    /// Input and output channels.
    pub channels: (usize, usize),
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Zero padding on each side.
    pub pad: usize,
}

impl ConvGeometry {
    /// The output height and width.
    #[must_use]
    pub fn out(&self) -> (usize, usize) {
        let along = |n: usize| (n + 2 * self.pad - self.k) / self.stride + 1;
        (along(self.hw.0), along(self.hw.1))
    }
}

/// A convolution with bias of an NHWC image by `weight` `[oc][ic][ky][kx]`, dense NHWC output.
///
/// # Panics
///
/// When an operand is not the size the geometry says.
#[must_use]
pub fn conv(x: &[f32], geometry: &ConvGeometry, (weight, bias): (&[f32], &[f32])) -> Vec<f32> {
    let ConvGeometry {
        hw: (h, w),
        channels: (cin, cout),
        k,
        stride,
        pad,
    } = *geometry;
    assert!(x.len() == h * w * cin && weight.len() == cout * cin * k * k && bias.len() == cout);
    let (oh, ow) = geometry.out();
    let mut out = Vec::with_capacity(oh * ow * cout);
    for oy in 0..oh {
        for ox in 0..ow {
            for o in 0..cout {
                let mut acc = 0.0f64;
                for ky in 0..k {
                    for kx in 0..k {
                        let (iy, ix) = (
                            (oy * stride + ky).wrapping_sub(pad),
                            (ox * stride + kx).wrapping_sub(pad),
                        );
                        if iy < h && ix < w {
                            for c in 0..cin {
                                acc += f64::from(x[(iy * w + ix) * cin + c])
                                    * f64::from(weight[((o * cin + c) * k + ky) * k + kx]);
                            }
                        }
                    }
                }
                out.push((acc + f64::from(bias[o])) as f32);
            }
        }
    }
    out
}

/// `MaxPool2d(2, stride=1)` padded by one at the end (padding is minus infinity), then a depthwise
/// 3 x 3 stride-2 convolution of `blur` `[c][1][3][3]` padded by one at the end (zeros), no bias;
/// NHWC in and out, the output `((h - 2) / 2 + 1) x ((w - 2) / 2 + 1)`.
///
/// # Panics
///
/// When an operand is not the size the shape says or the image is under 2 pixels a side.
#[must_use]
pub fn max_blur(x: &[f32], (h, w, c): (usize, usize, usize), blur: &[f32]) -> Vec<f32> {
    assert!(h >= 2 && w >= 2 && x.len() == h * w * c && blur.len() == c * 9);
    let (oh, ow) = ((h - 2) / 2 + 1, (w - 2) / 2 + 1);
    let pooled = |y: usize, x_: usize, ch: usize| -> f32 {
        let mut best = f32::NEG_INFINITY;
        for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            if y + dy < h && x_ + dx < w {
                best = best.max(x[((y + dy) * w + x_ + dx) * c + ch]);
            }
        }
        best
    };
    let mut out = Vec::with_capacity(oh * ow * c);
    for oy in 0..oh {
        for ox in 0..ow {
            for ch in 0..c {
                let mut acc = 0.0f64;
                for ky in 0..3 {
                    for kx in 0..3 {
                        let (y, x_) = (2 * oy + ky, 2 * ox + kx);
                        if y < h && x_ < w {
                            acc += f64::from(pooled(y, x_, ch))
                                * f64::from(blur[ch * 9 + ky * 3 + kx]);
                        }
                    }
                }
                out.push(acc as f32);
            }
        }
    }
    out
}

/// Every stage of one image's pass: the values the lowering's [`super::graph::Stop`]s end at.
#[derive(Debug, Clone, PartialEq)]
pub struct Stages {
    /// After the stem, NHWC `[h * w][channels]`.
    pub stem: Vec<f32>,
    /// After the patch embedding and the position embedding, `[tokens][width]`.
    pub embedded: Vec<f32>,
    /// The residual stream after each block over the patches, `[tokens][width]`.
    pub blocks: Vec<Vec<f32>>,
    /// After the token reducer, `[slots][width]`.
    pub reduced: Vec<f32>,
    /// The stream after each block over the reduced tokens, `[slots][width]`.
    pub post: Vec<Vec<f32>>,
    /// The per-slot logits, `[slots][classes]`.
    pub logits: Vec<f32>,
}

/// Why the reference could not run.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReferenceError {
    /// The spec is not one this crate builds.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// A tensor is missing.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The image is not `3 * height * width` bytes.
    #[error("an image of {want} bytes is expected, got {got}")]
    Image {
        /// Bytes expected.
        want: usize,
        /// Bytes given.
        got: usize,
    },
}

/// One pre-norm block of `rows` tokens of the stream `x`.
fn block(
    ckpt: &Checkpoint,
    spec: &CctSpec,
    (prefix, x, rows): (&str, &[f32], usize),
) -> Result<Vec<f32>, LoadError> {
    let w = spec.width;
    let norm = |x: &[f32], which: &str| -> Result<Vec<f32>, LoadError> {
        Ok(dyt(
            x,
            ckpt.get(&format!("{prefix}.{which}.alpha"))?[0],
            (
                ckpt.get(&format!("{prefix}.{which}.weight"))?,
                ckpt.get(&format!("{prefix}.{which}.bias"))?,
            ),
        ))
    };
    let dense = |x: &[f32], name: &str, k: usize| -> Result<Vec<f32>, LoadError> {
        Ok(linear(
            x,
            k,
            ckpt.get(&format!("{prefix}.{name}.weight"))?,
            ckpt.get(&format!("{prefix}.{name}.bias"))?,
        ))
    };
    let qkv = dense(&norm(x, "norm1")?, "attn.qkv", w)?;
    let part = |lo: usize| -> Vec<f32> {
        qkv.chunks(3 * w)
            .flat_map(|r| r[lo * w..(lo + 1) * w].to_vec())
            .collect()
    };
    let (q, k, v) = (part(0), part(1), part(2));
    let ctx = attention(
        (&q, &k, &v),
        spec.heads,
        spec.head_dim(),
        (spec.head_dim() as f64).powf(-0.5),
    );
    debug_assert_eq!(ctx.len(), rows * w);
    let x = add(x, &dense(&ctx, "attn.out", w)?);
    let hidden = silu(&dense(&norm(&x, "norm2")?, "mlp.fc1", w)?);
    Ok(add(
        &x,
        &silu(&dense(&hidden, "mlp.fc2", spec.mlp_width())?),
    ))
}

/// The token reducer: the learned queries attend over the tokens `x`, the queries are added, then a
/// dynamic tanh; `[slots][width]`.
fn reduce(spec: &CctSpec, ckpt: &Checkpoint, x: &[f32]) -> Result<Vec<f32>, LoadError> {
    let wd = spec.width;
    let query = ckpt.get("reducer.query")?;
    let kv = linear(
        x,
        wd,
        ckpt.get("reducer.attn.kv.weight")?,
        ckpt.get("reducer.attn.kv.bias")?,
    );
    let part = |lo: usize| -> Vec<f32> {
        kv.chunks(2 * wd)
            .flat_map(|r| r[lo * wd..(lo + 1) * wd].to_vec())
            .collect()
    };
    let q = linear(
        query,
        wd,
        ckpt.get("reducer.attn.q.weight")?,
        ckpt.get("reducer.attn.q.bias")?,
    );
    let ctx = attention(
        (&q, &part(0), &part(1)),
        spec.reducer_heads,
        spec.reducer_head_dim(),
        (spec.reducer_head_dim() as f64).powf(-0.5),
    );
    let out = linear(
        &ctx,
        wd,
        ckpt.get("reducer.attn.out.weight")?,
        ckpt.get("reducer.attn.out.bias")?,
    );
    Ok(dyt(
        &add(&out, query),
        ckpt.get("reducer.norm.alpha")?[0],
        (
            ckpt.get("reducer.norm.weight")?,
            ckpt.get("reducer.norm.bias")?,
        ),
    ))
}

/// One image (planar `uint8` RGB, `[3][height][width]`) through the reader.
///
/// # Errors
///
/// [`ReferenceError`] for an image of the wrong size or a missing tensor.
pub fn forward(spec: &CctSpec, ckpt: &Checkpoint, image: &[u8]) -> Result<Stages, ReferenceError> {
    let (h, w) = (spec.input_height, spec.input_width);
    if image.len() != 3 * h * w {
        return Err(ReferenceError::Image {
            want: 3 * h * w,
            got: image.len(),
        });
    }
    // The stem: planar bytes to NHWC floats scaled by 1/255, then conv + SiLU, the blur pool after the first.
    let mut x: Vec<f32> = (0..h * w * 3)
        .map(|i| f32::from(image[(i % 3) * h * w + i / 3]) / 255.0)
        .collect();
    let (mut size, mut cin) = ((h, w), 3);
    for (i, &cout) in spec.stem_channels.iter().enumerate() {
        let g = ConvGeometry {
            hw: size,
            channels: (cin, cout),
            k: 3,
            stride: 1,
            pad: 1,
        };
        x = silu(&conv(
            &x,
            &g,
            (
                ckpt.get(&format!("stem.{i}.weight"))?,
                ckpt.get(&format!("stem.{i}.bias"))?,
            ),
        ));
        cin = cout;
        if i == 0 {
            x = max_blur(&x, (size.0, size.1, cout), ckpt.get("stem.blur.weight")?);
            size = ((size.0 - 2) / 2 + 1, (size.1 - 2) / 2 + 1);
        }
    }
    let stem = x.clone();
    let g = ConvGeometry {
        hw: size,
        channels: (cin, spec.width),
        k: spec.patch,
        stride: spec.patch,
        pad: 0,
    };
    let embed = silu(&conv(
        &x,
        &g,
        (ckpt.get("embed.weight")?, ckpt.get("embed.bias")?),
    ));
    let mut x = add(&embed, ckpt.get("pos_embed")?);
    let embedded = x.clone();
    let names = block_names(spec);
    let mut blocks = Vec::new();
    for name in &names[..spec.layers] {
        x = block(ckpt, spec, (name, &x, spec.tokens))?;
        blocks.push(x.clone());
    }
    let mut x = reduce(spec, ckpt, &x)?;
    let reduced = x.clone();
    let mut post = Vec::new();
    for name in &names[spec.layers..] {
        x = block(ckpt, spec, (name, &x, spec.slots))?;
        post.push(x.clone());
    }
    let logits = linear(
        &x,
        spec.width,
        ckpt.get("head.weight")?,
        ckpt.get("head.bias")?,
    );
    Ok(Stages {
        stem,
        embedded,
        blocks,
        reduced,
        post,
        logits,
    })
}
