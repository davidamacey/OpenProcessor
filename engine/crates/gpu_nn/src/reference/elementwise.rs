//! Oracles of the element-wise, layout and im2col kernels.
//!
//! The scalar functions are the textbook definitions in f64. The layout and im2col functions move
//! elements without arithmetic, so they are also the kernels' emulation.

use crate::shape::Im2colShape;

/// `max(x, 0)`, keeping a NaN.
pub fn relu(x: f64) -> f64 {
    if x < 0.0 { 0.0 } else { x }
}

/// `x / (1 + e^-x)`.
pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// `x` where it is not negative, `x * slope` where it is.
pub fn prelu(x: f64, slope: f64) -> f64 {
    if x < 0.0 { x * slope } else { x }
}

/// `x * 0.5 * (1 + erf(x / sqrt(2)))`.
pub fn gelu_erf(x: f64) -> f64 {
    x * 0.5 * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2))
}

/// The channel of element `index` in a buffer of `plane`-element planes and `channels` channels:
/// `(index / plane) % channels`. `plane` is `H * W` for NCHW and 1 for a channels-last layout or a
/// matrix whose columns are the channels.
///
/// # Panics
///
/// When `plane` or `channels` is zero.
pub fn channel_of(index: usize, plane: usize, channels: usize) -> usize {
    (index / plane) % channels
}

/// `dst[n][h][w][c] = src[n][c][h][w]`; the batch follows from the length.
pub fn nchw_to_nhwc<T: Copy>(src: &[T], c: usize, h: usize, w: usize) -> Vec<T> {
    let image = c * h * w;
    (0..src.len())
        .map(|i| {
            let (channel, rest) = (i % c, i / c);
            let (x, rest) = (rest % w, rest / w);
            let (y, n) = (rest % h, rest / h);
            src[n * image + (channel * h + y) * w + x]
        })
        .collect()
}

/// `dst[n][c][h][w] = src[n][h][w][c]`; the batch follows from the length.
pub fn nhwc_to_nchw<T: Copy>(src: &[T], c: usize, h: usize, w: usize) -> Vec<T> {
    let image = c * h * w;
    (0..src.len())
        .map(|i| {
            let (x, rest) = (i % w, i / w);
            let (y, rest) = (rest % h, rest / h);
            let (channel, n) = (rest % c, rest / c);
            src[n * image + (y * w + x) * c + channel]
        })
        .collect()
}

/// The tap-major im2col matrix of an NHWC input, `zero` where a tap falls outside the image.
///
/// # Panics
///
/// When `shape` is degenerate ([`Im2colShape::out_size`] fails) or `src` is shorter than the input.
pub fn im2col<T: Copy>(src: &[T], shape: &Im2colShape, zero: T) -> Vec<T> {
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|error| panic!("im2col shape: {error}"));
    let (h, w, c) = (shape.h, shape.w, shape.c);
    let (kh, kw) = shape.kernel;
    let columns = kh * kw * c;
    (0..shape.output_len().unwrap_or(0))
        .map(|i| {
            let (row, column) = (i / columns, i % columns);
            let (channel, tap) = (column % c, column / c);
            let (ky, kx) = (tap / kw, tap % kw);
            let (x_out, rest) = (row % ow, row / ow);
            let (y_out, n) = (rest % oh, rest / oh);
            let y = (y_out * shape.stride.0 + ky * shape.dilation.0).checked_sub(shape.pad.0);
            let x = (x_out * shape.stride.1 + kx * shape.dilation.1).checked_sub(shape.pad.1);
            match (y, x) {
                (Some(y), Some(x)) if y < h && x < w => src[((n * h + y) * w + x) * c + channel],
                _ => zero,
            }
        })
        .collect()
}
