//! The layers of both networks as a straightforward FP32 NCHW forward of one image: direct loops in
//! the order kernel row, kernel column, input channel (the order of the device kernels; the dense
//! convolutions sum in blocks, as they do), no batching, no tiling. The oracle of the lowering; judged against ONNX Runtime by the tests.

use gpu_nn::reference::conv::{ACC_BLOCK, BlockedSum};

use crate::weights::{Checkpoint, LoadError};

/// One image, channels first.
#[derive(Debug, Clone, PartialEq)]
pub struct Chw {
    /// Channels.
    pub c: usize,
    /// Height.
    pub h: usize,
    /// Width.
    pub w: usize,
    /// `[c][h][w]`.
    pub data: Vec<f32>,
}

impl Chw {
    /// A zero image.
    #[must_use]
    pub fn zeros(c: usize, h: usize, w: usize) -> Self {
        Self {
            c,
            h,
            w,
            data: vec![0.0; c * h * w],
        }
    }

    fn at(&self, c: usize, y: usize, x: usize) -> f32 {
        self.data[(c * self.h + y) * self.w + x]
    }

    /// The same image with `f` applied to every value.
    #[must_use]
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self {
            data: self.data.iter().map(|v| f(*v)).collect(),
            ..self.clone()
        }
    }

    /// The sum with `other` of the same size.
    ///
    /// # Panics
    ///
    /// When the two images differ in size.
    #[must_use]
    pub fn plus(&self, other: &Self) -> Self {
        assert_eq!(
            (self.c, self.h, self.w),
            (other.c, other.h, other.w),
            "a sum of two sizes"
        );
        Self {
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + b)
                .collect(),
            ..self.clone()
        }
    }
}

/// A convolution's operands: `weight` is `[oc][ic or 1][kh][kw]`.
#[derive(Debug, Clone, Copy)]
pub struct ConvArgs<'a> {
    /// The weights.
    pub weight: &'a [f32],
    /// The bias, if any.
    pub bias: Option<&'a [f32]>,
    /// Output channels.
    pub oc: usize,
    /// Kernel height and width.
    pub kernel: (usize, usize),
    /// Stride down and across.
    pub stride: (usize, usize),
    /// Padding top, left, bottom, right.
    pub pads: [usize; 4],
    /// One filter per channel.
    pub depthwise: bool,
}

/// A convolution.
#[must_use]
pub fn conv(x: &Chw, a: &ConvArgs<'_>) -> Chw {
    let (kh, kw) = a.kernel;
    let oh = (x.h + a.pads[0] + a.pads[2] - kh) / a.stride.0 + 1;
    let ow = (x.w + a.pads[1] + a.pads[3] - kw) / a.stride.1 + 1;
    let mut out = Chw::zeros(a.oc, oh, ow);
    let ic = if a.depthwise { 1 } else { x.c };
    for o in 0..a.oc {
        for y in 0..oh {
            for xx in 0..ow {
                // A dense convolution adds in the blocks of `gpu_nn`'s `conv_nhwc_f32`; a depthwise
                // one is one sequential sum, as `conv_dw_f32`.
                let mut sums = BlockedSum::new();
                let mut acc = 0.0f32;
                for ky in 0..kh {
                    for kx in 0..kw {
                        let (iy, ix) = (
                            (y * a.stride.0 + ky).wrapping_sub(a.pads[0]),
                            (xx * a.stride.1 + kx).wrapping_sub(a.pads[1]),
                        );
                        if iy >= x.h || ix >= x.w {
                            continue;
                        }
                        let term = |c: usize| {
                            let src = if a.depthwise { o } else { c };
                            x.at(src, iy, ix) * a.weight[((o * ic + c) * kh + ky) * kw + kx]
                        };
                        if a.depthwise {
                            acc += term(0);
                            continue;
                        }
                        for c0 in (0..ic).step_by(ACC_BLOCK) {
                            let end = (c0 + ACC_BLOCK).min(ic);
                            sums.add_block((c0..end).fold(0.0f32, |s, c| s + term(c)));
                        }
                    }
                }
                let sum = if a.depthwise { acc } else { sums.total() };
                out.data[(o * oh + y) * ow + xx] = sum + a.bias.map_or(0.0, |b| b[o]);
            }
        }
    }
    out
}

/// `max(x, 0)`.
#[must_use]
pub fn relu(x: &Chw) -> Chw {
    x.map(|v| if v < 0.0 { 0.0 } else { v })
}

/// Exact-erf GELU.
#[must_use]
pub fn gelu(x: &Chw) -> Chw {
    x.map(|v| v * 0.5 * (1.0 + libm::erff(v * std::f32::consts::FRAC_1_SQRT_2)))
}

/// `x * sigmoid(x)`.
#[must_use]
pub fn swish(x: &Chw) -> Chw {
    x.map(|v| v / (1.0 + (-v).exp()))
}

/// The exporter's `HardSigmoid`: `min(max(x * 0.1666667 + 0.5, 0), 1)`.
#[must_use]
pub fn hard_sigmoid(x: &Chw) -> Chw {
    x.map(|v| (v * 0.166_666_7 + 0.5).clamp(0.0, 1.0))
}

/// `1 / (1 + e^-x)`.
#[must_use]
pub fn sigmoid(x: &Chw) -> Chw {
    x.map(|v| 1.0 / (1.0 + (-v).exp()))
}

/// 2 x 2 max pool at stride 1, padded at the end with minus infinity.
#[must_use]
pub fn max_pool2_end(x: &Chw) -> Chw {
    let mut out = Chw::zeros(x.c, x.h, x.w);
    for c in 0..x.c {
        for y in 0..x.h {
            for xx in 0..x.w {
                let mut best = f32::NEG_INFINITY;
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    if y + dy < x.h && xx + dx < x.w {
                        let v = x.at(c, y + dy, xx + dx);
                        if v > best || v.is_nan() {
                            best = v;
                        }
                    }
                }
                out.data[(c * x.h + y) * x.w + xx] = best;
            }
        }
    }
    out
}

/// The mean of each window of `window` rows and columns at stride `window` (no padding).
#[must_use]
pub fn mean_pool(x: &Chw, window: (usize, usize)) -> Chw {
    let (oh, ow) = (x.h / window.0, x.w / window.1);
    let mut out = Chw::zeros(x.c, oh, ow);
    for c in 0..x.c {
        for y in 0..oh {
            for xx in 0..ow {
                let mut sum = 0.0f32;
                for dy in 0..window.0 {
                    for dx in 0..window.1 {
                        sum += x.at(c, y * window.0 + dy, xx * window.1 + dx);
                    }
                }
                out.data[(c * oh + y) * ow + xx] = sum / (window.0 * window.1) as f32;
            }
        }
    }
    out
}

/// Nearest-neighbour upsampling by an integer `factor`.
#[must_use]
pub fn up(x: &Chw, factor: usize) -> Chw {
    let mut out = Chw::zeros(x.c, x.h * factor, x.w * factor);
    for c in 0..x.c {
        for y in 0..out.h {
            for xx in 0..out.w {
                out.data[(c * out.h + y) * out.w + xx] = x.at(c, y / factor, xx / factor);
            }
        }
    }
    out
}

/// The channels of `parts` one after the other.
#[must_use]
pub fn concat(parts: &[&Chw]) -> Chw {
    let (h, w) = (parts[0].h, parts[0].w);
    Chw {
        c: parts.iter().map(|p| p.c).sum(),
        h,
        w,
        data: parts.iter().flat_map(|p| p.data.iter().copied()).collect(),
    }
}

/// The mean of each channel over the pixels, as a 1 x 1 image.
#[must_use]
pub fn global_mean(x: &Chw) -> Chw {
    let n = (x.h * x.w) as f32;
    Chw {
        c: x.c,
        h: 1,
        w: 1,
        data: (0..x.c)
            .map(|c| {
                x.data[c * x.h * x.w..(c + 1) * x.h * x.w]
                    .iter()
                    .sum::<f32>()
                    / n
            })
            .collect(),
    }
}

/// `x` times the per-channel `gate`.
#[must_use]
pub fn scale_channels(x: &Chw, gate: &Chw) -> Chw {
    let mut out = x.clone();
    for c in 0..x.c {
        for v in &mut out.data[c * x.h * x.w..(c + 1) * x.h * x.w] {
            *v *= gate.data[c];
        }
    }
    out
}

/// `ConvTranspose` 2 x 2 at stride 2 with weight `[ic][oc][2][2]`: each pixel writes a 2 x 2 block.
#[must_use]
pub fn conv_transpose2(x: &Chw, weight: &[f32], bias: &[f32], oc: usize) -> Chw {
    let mut out = Chw::zeros(oc, 2 * x.h, 2 * x.w);
    for o in 0..oc {
        for y in 0..out.h {
            for xx in 0..out.w {
                let (sy, sx, dy, dx) = (y / 2, xx / 2, y % 2, xx % 2);
                let mut acc = 0.0f32;
                for c in 0..x.c {
                    acc += x.at(c, sy, sx) * weight[((c * oc + o) * 2 + dy) * 2 + dx];
                }
                out.data[(o * out.h + y) * out.w + xx] = acc + bias[o];
            }
        }
    }
    out
}

/// Layer norm of each row of `width` values.
#[must_use]
pub fn layer_norm(x: &[f32], width: usize, (gain, bias): (&[f32], &[f32]), eps: f32) -> Vec<f32> {
    x.chunks(width)
        .flat_map(|row| {
            let mean = row.iter().sum::<f32>() / width as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
            let rstd = 1.0 / (var + eps).sqrt();
            row.iter()
                .enumerate()
                .map(move |(i, v)| (v - mean) * rstd * gain[i] + bias[i])
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `x * W^T + b` for `rows` rows, `W` as `[out][in]`.
#[must_use]
pub fn linear(x: &[f32], (w, b): (&[f32], &[f32]), (n_in, n_out): (usize, usize)) -> Vec<f32> {
    x.chunks(n_in)
        .flat_map(|row| {
            (0..n_out).map(|o| {
                row.iter()
                    .zip(&w[o * n_in..(o + 1) * n_in])
                    .fold(0.0f32, |acc, (a, b)| acc + a * b)
                    + b[o]
            })
        })
        .collect()
}

/// Softmax of each row of `width` values.
#[must_use]
pub fn softmax(x: &[f32], width: usize) -> Vec<f32> {
    x.chunks(width)
        .flat_map(|row| {
            let largest = row.iter().fold(f32::NEG_INFINITY, |a, v| a.max(*v));
            let sum: f32 = row.iter().map(|v| (v - largest).exp()).sum();
            row.iter()
                .map(move |v| (v - largest).exp() / sum)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The tensors `{name}.weight` and, if `bias`, `{name}.bias` of a convolution.
///
/// # Errors
///
/// [`LoadError::Tensor`] for a name the checkpoint lacks.
pub fn layer<'a>(
    ckpt: &'a Checkpoint,
    name: &str,
    bias: bool,
) -> Result<(&'a [f32], Option<&'a [f32]>), LoadError> {
    let w = ckpt.get(&format!("{name}.weight"))?;
    let b = if bias {
        Some(ckpt.get(&format!("{name}.bias"))?)
    } else {
        None
    };
    Ok((w, b))
}
