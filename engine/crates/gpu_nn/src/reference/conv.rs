//! Host side of the `conv` area: the dense, first-layer and depthwise convolutions of
//! `engine/kernels/op-nn-kernels/src/conv.rs`.
//!
//! One body per kernel, generic over [`Real`]: instantiated with `f64` it is the oracle of rung 2
//! (plan section 7), with `f32` it is the kernel as written (plain multiplies and adds in the
//! order kernel row, kernel column, input channel, summed in blocks for the dense convolution, then
//! bias, activation and residual). The
//! inputs are the device's views: a source slice that starts at the view's first channel and
//! row, read through a [`Layout`]; weights `[oc][ky][kx][wc]`; the output is dense
//! `[batch][oh][ow][oc]`.

use super::real::Real;
use crate::shape::{Activation, ConvShape, Layout, MapShape, WindowMode, WindowShape};

/// A residual input: a view and its layout, added after the activation.
#[derive(Debug, Clone, Copy)]
pub struct Residual<'a, R> {
    /// The residual's elements, starting at its view's first channel and row.
    pub data: &'a [R],
    /// Its layout.
    pub layout: Layout,
}

/// The operands of a convolution beyond its shape.
#[derive(Debug, Clone, Copy)]
pub struct ConvOperands<'a, R> {
    /// The input view.
    pub src: &'a [R],
    /// Its layout.
    pub src_layout: Layout,
    /// Weights `[oc][ky][kx][wc]` (depthwise: `[ky * k + kx][wc]`).
    pub weight: &'a [R],
    /// The input-channel stride of the weights, at least `c_in`.
    pub wc: usize,
    /// One bias per output channel.
    pub bias: &'a [R],
    /// The activation after the bias.
    pub act: Activation,
    /// An optional residual, added after the activation.
    pub residual: Option<Residual<'a, R>>,
}

/// The activation of one value, the expressions of the device kernel. `ReluAfterResidual` acts
/// after the residual is added (in the convolution's epilogue), so here it leaves the value alone.
pub fn activate<R: Real>(value: R, act: Activation) -> R {
    match act {
        Activation::None | Activation::ReluAfterResidual => value,
        Activation::Silu => value / (R::ONE + (-value).exp()),
        Activation::Sigmoid => R::ONE / (R::ONE + (-value).exp()),
        Activation::Relu => {
            if value < R::ZERO {
                R::ZERO
            } else {
                value
            }
        }
        Activation::HardSigmoid => {
            let y = value * R::from_f32(HARD_SIGMOID_SLOPE) + R::from_f32(0.5);
            if y < R::ZERO {
                R::ZERO
            } else if y > R::ONE {
                R::ONE
            } else {
                y
            }
        }
    }
}

/// The slope of [`Activation::HardSigmoid`]: the FP32 value of `0.166_666_7`.
const HARD_SIGMOID_SLOPE: f32 = 0.166_666_7;

/// Input coordinate of output coordinate `o` at tap `t`, or `None` outside `0..size`.
fn tap(o: usize, t: usize, shape: &ConvShape, size: usize) -> Option<usize> {
    (o * shape.stride + t)
        .checked_sub(shape.pad)
        .filter(|v| *v < size)
}

/// `(channel, x, y, image)` of dense output element `i`.
fn split(i: usize, c: usize, ow: usize, oh: usize) -> (usize, usize, usize, usize) {
    let (ch, rest) = (i % c, i / c);
    let (x, rest) = (rest % ow, rest / ow);
    (ch, x, rest % oh, rest / oh)
}

/// The kernel's taps of output pixel `(y, x)`: the input pixel number of each tap inside the
/// image, in kernel-row-major order, with its weight tap index.
fn taps(shape: &ConvShape, y: usize, x: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for ky in 0..shape.k {
        for kx in 0..shape.k {
            if let (Some(iy), Some(ix)) = (tap(y, ky, shape, shape.h), tap(x, kx, shape, shape.w)) {
                out.push((iy * shape.w + ix, ky * shape.k + kx));
            }
        }
    }
    out
}

fn finish<R: Real>(
    acc: R,
    bias: R,
    op: &ConvOperands<'_, R>,
    n: usize,
    pixel: usize,
    o: usize,
) -> R {
    let value = activate(acc + bias, op.act);
    match (&op.residual, op.act) {
        (Some(r), Activation::ReluAfterResidual) => {
            activate(value + r.data[r.layout.at(n, pixel, o)], Activation::Relu)
        }
        (Some(r), _) => value + r.data[r.layout.at(n, pixel, o)],
        (None, Activation::ReluAfterResidual) => activate(value, Activation::Relu),
        (None, _) => value,
    }
}

/// Input channels of one tap summed in sequence before the block sum is added on: the constant
/// `ACC_BLOCK` of the kernel (`engine/kernels/op-nn-kernels/src/conv.rs`).
pub const ACC_BLOCK: usize = 16;

/// Block sums added in sequence into a group sum before it is added to the total: the kernel's
/// `ACC_GROUP`.
pub const ACC_GROUP: usize = 16;

/// The blocked sum of the dense convolution and the global mean: block sums (of [`ACC_BLOCK`]
/// terms; in the convolution the last block of a tap is shorter) add into a group sum,
/// [`ACC_GROUP`] block sums to a group, and the group sums add into the total. The rounding error
/// of n terms then grows as `ACC_BLOCK + ACC_GROUP + n / (ACC_BLOCK * ACC_GROUP)` where one
/// sequential sum grows as n; this is the tiled reduction of production libraries (cuDNN,
/// CUTLASS's split-K partial sums, the pairwise sum of `NumPy`). The order is the kernels', so the
/// emulation (`f32`) is the kernel as written and the oracle (`f64`) differs from it only by
/// precision.
#[derive(Debug, Clone, Copy)]
pub struct BlockedSum<R> {
    total: R,
    group: R,
    blocks: usize,
}

impl<R: Real> BlockedSum<R> {
    /// An empty sum.
    #[must_use]
    pub fn new() -> Self {
        Self {
            total: R::ZERO,
            group: R::ZERO,
            blocks: 0,
        }
    }

    /// Adds one finished block sum.
    pub fn add_block(&mut self, block: R) {
        self.group = self.group + block;
        self.blocks += 1;
        if self.blocks == ACC_GROUP {
            self.total = self.total + self.group;
            self.group = R::ZERO;
            self.blocks = 0;
        }
    }

    /// The sum so far.
    #[must_use]
    pub fn total(self) -> R {
        self.total + self.group
    }

    /// The sum of `terms` in blocks of [`ACC_BLOCK`]: the order of `yolo_avgpool_f32`.
    pub fn of(terms: impl Iterator<Item = R>) -> R {
        let mut sums = Self::new();
        let mut block = R::ZERO;
        let mut in_block = 0;
        for term in terms {
            block = block + term;
            in_block += 1;
            if in_block == ACC_BLOCK {
                sums.add_block(block);
                block = R::ZERO;
                in_block = 0;
            }
        }
        if in_block > 0 {
            sums.add_block(block);
        }
        sums.total()
    }
}

impl<R: Real> Default for BlockedSum<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// A dense convolution (`conv_nhwc_f32`): `act(sum + bias) + residual`, dense NHWC output. The sum
/// is blocked as [`BlockedSum`] says.
///
/// # Panics
///
/// On a degenerate shape or operands shorter than the shape reads (the launcher checks both).
pub fn conv<R: Real>(shape: &ConvShape, op: &ConvOperands<'_, R>) -> Vec<R> {
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|e| panic!("conv shape: {e}"));
    (0..shape.output_len().unwrap_or(0))
        .map(|i| {
            let (o, x, y, n) = split(i, shape.c_out, ow, oh);
            let mut sums = BlockedSum::new();
            for (pixel, tap) in taps(shape, y, x) {
                let s = op.src_layout.at(n, pixel, 0);
                let w = (o * shape.k * shape.k + tap) * op.wc;
                for c0 in (0..shape.c_in).step_by(ACC_BLOCK) {
                    let end = (c0 + ACC_BLOCK).min(shape.c_in);
                    let mut block = R::ZERO;
                    for c in c0..end {
                        block = block + op.src[s + c] * op.weight[w + c];
                    }
                    sums.add_block(block);
                }
            }
            finish(sums.total(), op.bias[o], op, n, y * ow + x, o)
        })
        .collect()
}

/// The first layer from planar NCHW `uint8` (`conv_first_u8_f32`): every pixel value divided by
/// 255 (one division), then the convolution of 3 input channels; no residual. With `centred` the
/// value is `(v - 127.5) / 255` (`(2 v - 255) / 510`, one rounded division), the pixel in
/// `[-0.5, 0.5]`: the zero padding then stands for the mid-grey a network normalised with a mean of
/// 127.5 sees at its border.
///
/// # Panics
///
/// As [`conv`]; `shape.c_in` must be 3.
pub fn conv_first_u8<R: Real>(
    shape: &ConvShape,
    src: &[u8],
    weight: &[R],
    wc: usize,
    bias: &[R],
    act: Activation,
    centred: bool,
) -> Vec<R> {
    assert_eq!(shape.c_in, 3, "the first layer reads 3 planes");
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|e| panic!("conv shape: {e}"));
    let plane = shape.h * shape.w;
    let none = ConvOperands {
        src: &[],
        src_layout: Layout { pix: 0, img: 0 },
        weight,
        wc,
        bias,
        act,
        residual: None,
    };
    (0..shape.output_len().unwrap_or(0))
        .map(|i| {
            let (o, x, y, n) = split(i, shape.c_out, ow, oh);
            let mut acc = R::ZERO;
            for (pixel, tap) in taps(shape, y, x) {
                let w = (o * shape.k * shape.k + tap) * wc;
                for c in 0..3 {
                    let byte = R::from_f32(f32::from(src[n * 3 * plane + c * plane + pixel]));
                    let v = if centred {
                        (byte * R::from_f32(2.0) - R::from_f32(255.0)) / R::from_f32(510.0)
                    } else {
                        byte / R::from_f32(255.0)
                    };
                    acc = acc + v * weight[w + c];
                }
            }
            finish(acc, bias[o], &none, n, y * ow + x, o)
        })
        .collect()
}

/// The 256 pixel values of the first layer as the device holds them: byte `b` divided by 255, or
/// with `centred` `(2 b - 255) / 510`, each one correctly rounded FP32 division (`div.rn.f32`).
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn first_u8_table(centred: bool) -> [f32; 256] {
    let mut table = [0.0f32; 256];
    for (byte, slot) in table.iter_mut().enumerate() {
        let b = byte as f32;
        *slot = if centred {
            (b * 2.0 - 255.0) / 510.0
        } else {
            b / 255.0
        };
    }
    table
}

/// The first layer as the device writes it (`conv_first_u8_f32`, `convmma_first_u8_f16` before the
/// store): the pixel value from [`first_u8_table`], the 27 products of a tap row added in the
/// order kernel row, kernel column, channel with one fused multiply-add each (`fma.rn.f32`: the
/// product is not rounded before the add), a tap outside the image adding nothing at all (not a
/// product with zero: a NaN or infinite weight there must not reach the sum), then `act(sum + bias)`.
/// Unlike [`conv_first_u8`], which rounds every product, this matches the device bit for bit for
/// every activation whose host form is exact (none, `ReLU`, hard sigmoid; `SiLU` and sigmoid call `exp`,
/// which differs between the host library and the device's). Dense output `[batch][oh][ow][oc]`.
///
/// # Panics
///
/// As [`conv`]; `shape.c_in` must be 3.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn first_u8_fused(
    shape: &ConvShape,
    src: &[u8],
    (weight, wc): (&[f32], usize),
    bias: &[f32],
    (act, centred): (Activation, bool),
) -> Vec<f32> {
    assert_eq!(shape.c_in, 3, "the first layer reads 3 planes");
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|e| panic!("conv shape: {e}"));
    let plane = shape.h * shape.w;
    let table = first_u8_table(centred);
    (0..shape.output_len().unwrap_or(0))
        .map(|i| {
            let (o, x, y, n) = split(i, shape.c_out, ow, oh);
            let mut acc = 0.0f32;
            for (pixel, tap) in taps(shape, y, x) {
                let w = (o * shape.k * shape.k + tap) * wc;
                for c in 0..3 {
                    let v = table[usize::from(src[n * 3 * plane + c * plane + pixel])];
                    acc = v.mul_add(weight[w + c], acc);
                }
            }
            let sum = acc + bias[o];
            match act {
                Activation::HardSigmoid => {
                    let y = sum.mul_add(HARD_SIGMOID_SLOPE, 0.5);
                    y.clamp(0.0, 1.0)
                }
                other => activate(sum, other),
            }
        })
        .collect()
}

/// A depthwise convolution (`conv_dw_f32`): output channel `o` reads input channel
/// `o / (c_out / c_in)`; weights `[k * k][wc]` over the output channels. With equal channel counts
/// each channel reads itself.
///
/// # Panics
///
/// As [`conv`]; `c_out` must be a whole multiple of `c_in`.
pub fn dwconv<R: Real>(shape: &ConvShape, op: &ConvOperands<'_, R>) -> Vec<R> {
    assert!(
        shape.c_out.is_multiple_of(shape.c_in),
        "a depthwise convolution's output channels are a multiple of its input channels"
    );
    let mult = shape.c_out / shape.c_in;
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|e| panic!("conv shape: {e}"));
    (0..shape.output_len().unwrap_or(0))
        .map(|i| {
            let (ch, x, y, n) = split(i, shape.c_out, ow, oh);
            let mut acc = R::ZERO;
            for (pixel, tap) in taps(shape, y, x) {
                acc = acc
                    + op.src[op.src_layout.at(n, pixel, ch / mult)] * op.weight[tap * op.wc + ch];
            }
            finish(acc, op.bias[ch], op, n, y * ow + x, ch)
        })
        .collect()
}

/// The max-blur pool (`conv_maxblur_f32`): a 2 x 2 max pool at stride 1 and a depthwise 3 x 3
/// convolution at stride 2 of the pooled map with `weight` `[9][c]`, both padded by one at the end,
/// no bias; a NaN is kept by the pool. Dense output `[batch][oh][ow][c]`.
///
/// # Panics
///
/// On a degenerate shape or operands shorter than the shape reads (the launcher checks both).
pub fn max_blur<R: Real>(shape: &MapShape, src: &[R], layout: Layout, weight: &[R]) -> Vec<R> {
    let MapShape { batch, h, w, c } = *shape;
    let (oh, ow) = shape
        .max_blur_size()
        .unwrap_or_else(|e| panic!("max blur shape: {e}"));
    let mut out = Vec::with_capacity(batch * oh * ow * c);
    for n in 0..batch {
        for y in 0..oh {
            for x in 0..ow {
                for ch in 0..c {
                    let mut acc = R::ZERO;
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (py, px) = (2 * y + ky, 2 * x + kx);
                            if py < h && px < w {
                                let mut best = R::NEG_INFINITY;
                                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                                    if py + dy < h && px + dx < w {
                                        let v = src[layout.at(n, (py + dy) * w + px + dx, ch)];
                                        if v > best || v.is_nan() {
                                            best = v;
                                        }
                                    }
                                }
                                acc = acc + best * weight[(ky * 3 + kx) * c + ch];
                            }
                        }
                    }
                    out.push(acc);
                }
            }
        }
    }
    out
}

/// The window pool (`conv_window_f32`): the largest value (a NaN is kept) or the mean of the
/// positions of each window that lie inside the map. Dense output `[batch][oh][ow][c]`.
///
/// # Panics
///
/// On a degenerate shape or operands shorter than the shape reads (the launcher checks both).
pub fn window<R: Real>(shape: &WindowShape, mode: WindowMode, src: &[R], layout: Layout) -> Vec<R> {
    let WindowShape { batch, h, w, c, .. } = *shape;
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|e| panic!("window shape: {e}"));
    let mut out = Vec::with_capacity(batch * oh * ow * c);
    for n in 0..batch {
        for y in 0..oh {
            for x in 0..ow {
                for ch in 0..c {
                    let mut best = R::NEG_INFINITY;
                    let mut sum = R::ZERO;
                    let mut count = 0usize;
                    for dy in 0..shape.window.0 {
                        for dx in 0..shape.window.1 {
                            let (iy, ix) = (y * shape.stride.0 + dy, x * shape.stride.1 + dx);
                            if iy < h && ix < w {
                                let v = src[layout.at(n, iy * w + ix, ch)];
                                if v > best || v.is_nan() {
                                    best = v;
                                }
                                sum = sum + v;
                                count += 1;
                            }
                        }
                    }
                    out.push(match mode {
                        WindowMode::Max => best,
                        WindowMode::Mean => sum / R::from_f32(count as f32),
                    });
                }
            }
        }
    }
    out
}

/// `PReLU` with one slope per channel (`conv_prelu_f32`): `x` where it is not negative, `x * slope`
/// where it is. Dense output `[batch][h * w][c]`; `x` is read through its layout.
///
/// # Panics
///
/// When a view is shorter than the shape reads.
pub fn prelu<R: Real>(shape: &MapShape, x: (&[R], Layout), slope: &[R]) -> Vec<R> {
    let MapShape { batch, h, w, c } = *shape;
    let mut out = Vec::with_capacity(batch * h * w * c);
    for n in 0..batch {
        for p in 0..h * w {
            for ch in 0..c {
                let v = x.0[x.1.at(n, p, ch)];
                out.push(if v < R::ZERO { v * slope[ch] } else { v });
            }
        }
    }
    out
}
