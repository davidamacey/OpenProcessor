// SPDX-License-Identifier: AGPL-3.0-or-later
//! FP32 convolutions over NHWC views: the reference path of the YOLO family (kernels K2, K3 and K4
//! of `docs/design/v080_rust/01_lane_cards.md`, phase 2).
//!
//! - [`conv_nhwc_f32`]: a dense convolution (any square kernel, stride and padding) with the
//!   epilogue `bias`, an activation, then an optional residual add.
//! - [`conv_first_u8_f32`]: the first layer of a network that takes uint8 pixels: it reads the
//!   engine's planar NCHW `uint8` input, divides each value by 255 (one correctly rounded FP32
//!   division, as `x / 255` of PyTorch) and convolves it.
//! - [`conv_dw_f32`]: a depthwise convolution (one filter per output channel; with a channel
//!   multiplier `m`, output channel `o` reads input channel `o / m`, PyTorch's `groups = c_in`).
//!
//! One thread per output element and a fixed accumulation order (kernel row, kernel column, input
//! channel, ascending), so an output element is the same bits whatever the batch size or the
//! launch shape holds (plan section 7, rung 3, BI-1). Plain multiplies and adds, no TF32: this is
//! the `fp32` precision mode that judges the others. A fixed-order SIMT convolution on NHWC,
//! without tiling: the tiled and tensor-core paths (yolo.cu's `k_conv_mma`, speakrs' conv) are a
//! later card (P2.3).
//!
//! Tensors are views of NHWC buffers: pixel `(y, x)` of image `n` is at element
//! `n * img + (y * width + x) * pix`, channel `c` at `+ c`, where the launcher has already
//! advanced the slice to the view's first channel and first row. Weights are `[oc][ky][kx][wc]`
//! (`wc` the input-channel stride, the channel count rounded up to a multiple of 8, the padding
//! zero); depthwise weights are `[ky * k + kx][wc]` over the output channels. The activation code
//! is the host's `Epilogue`: 0 none, 1 SiLU, 2 sigmoid, 3 ReLU, 4 hard sigmoid. The host reference and emulation are in
//! `gpu_nn::reference::conv`; the launchers in `gpu_nn::kernels::conv`.

use cuda_device::{DisjointSlice, kernel, thread};

/// No activation.
pub const ACT_NONE: u32 = 0;
/// `x / (1 + e^-x)`.
pub const ACT_SILU: u32 = 1;
/// `1 / (1 + e^-x)`.
pub const ACT_SIGMOID: u32 = 2;
/// `max(x, 0)`; a NaN stays a NaN, as `torch.relu`.
pub const ACT_RELU: u32 = 3;
/// `min(max(x * 0.166_666_7 + 0.5, 0), 1)`: ONNX `HardSigmoid` with the exporter's `alpha` (the FP32
/// value of 0.166_666_7, not 1/6) and `beta`; a NaN stays a NaN.
pub const ACT_HARD_SIGMOID: u32 = 4;
/// The slope of [`ACT_HARD_SIGMOID`].
const HARD_SIGMOID_SLOPE: f32 = 0.166_666_7;

/// The epilogue after the sum and the bias: the activation, the same expressions as PyTorch's
/// `SiLU` and `sigmoid` in FP32.
#[inline(always)]
fn activate(value: f32, act: u32) -> f32 {
    match act {
        ACT_SILU => value / (1.0 + (-value).exp()),
        ACT_SIGMOID => 1.0 / (1.0 + (-value).exp()),
        ACT_RELU => {
            if value < 0.0 {
                0.0
            } else {
                value
            }
        }
        ACT_HARD_SIGMOID => {
            let y = value * HARD_SIGMOID_SLOPE + 0.5;
            if y < 0.0 {
                0.0
            } else if y > 1.0 {
                1.0
            } else {
                y
            }
        }
        _ => value,
    }
}

/// The input coordinate of output coordinate `o`, tap `t`: `o * stride + t - pad`, negative or
/// past `size` when the tap falls outside the image (the caller tests with [`inside`]).
#[inline(always)]
fn tap(o: usize, t: usize, stride: usize, pad: usize) -> i64 {
    (o * stride + t) as i64 - pad as i64
}

/// Whether input coordinate `v` is inside `0..size`.
#[inline(always)]
fn inside(v: i64, size: usize) -> bool {
    v >= 0 && (v as usize) < size
}

/// `(channel, x, y, image)` of output element `i` of `oc`-channel, `ow`-wide, `oh`-high images.
#[inline(always)]
fn split(i: usize, oc: usize, ow: usize, oh: usize) -> (usize, usize, usize, usize) {
    let (c, rest) = (i % oc, i / oc);
    let (x, rest) = (rest % ow, rest / ow);
    (c, x, rest % oh, rest / oh)
}

/// The output element this thread owns, `(channel, x, y, image)`, or `None` past the last of
/// `batch` images of `oh * ow` pixels of `c` channels.
#[inline(always)]
fn thread_output(batch: u32, (oh, ow, c): (u32, u32, u32)) -> Option<(usize, usize, usize, usize)> {
    let i = thread::index_1d().get();
    let (c, ow, oh) = (c as usize, ow as usize, oh as usize);
    if i >= batch as usize * oh * ow * c {
        return None;
    }
    Some(split(i, c, ow, oh))
}

/// Writes `value` to the destination element.
///
/// # Safety
///
/// `at` must be in bounds of `dst`, and no other thread may write it.
#[inline(always)]
unsafe fn store(dst: &mut DisjointSlice<f32>, at: usize, value: f32) {
    // SAFETY: the caller guarantees `at` is this thread's own in-bounds element.
    unsafe { *dst.as_mut_ptr().add(at) = value };
}

/// Dense FP32 convolution of an NHWC view with the epilogue `act(sum + bias) + residual`.
///
/// Launch: one thread per output element over a 1-D grid covering
/// `batch * oh * ow * oc` threads. The launcher checks every view against its shape.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn conv_nhwc_f32(
    src: &[f32],
    weight: &[f32],
    bias: &[f32],
    residual: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    c_in: u32,
    wc: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    k: u32,
    stride: u32,
    pad: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
    res_pix: u32,
    res_img: u32,
    act: u32,
    has_res: u32,
) {
    let i = thread::index_1d().get();
    let (oc, ow, oh) = (oc as usize, ow as usize, oh as usize);
    if i >= batch as usize * oh * ow * oc {
        return;
    }
    let (o, x, y, n) = split(i, oc, ow, oh);
    let (k, stride, pad) = (k as usize, stride as usize, pad as usize);
    let (h, width, c_in, wc) = (h as usize, width as usize, c_in as usize, wc as usize);
    let base = o * k * k * wc;
    let mut acc = 0.0f32;
    let mut ky = 0;
    while ky < k {
        let mut kx = 0;
        while kx < k {
            let (iy, ix) = (tap(y, ky, stride, pad), tap(x, kx, stride, pad));
            if inside(iy, h) && inside(ix, width) {
                let s =
                    n * src_img as usize + (iy as usize * width + ix as usize) * src_pix as usize;
                let wt = base + (ky * k + kx) * wc;
                let mut c = 0;
                while c < c_in {
                    acc += src[s + c] * weight[wt + c];
                    c += 1;
                }
            }
            kx += 1;
        }
        ky += 1;
    }
    let mut value = activate(acc + bias[o], act);
    let pixel = y * ow + x;
    if has_res != 0 {
        value += residual[n * res_img as usize + pixel * res_pix as usize + o];
    }
    // SAFETY: `i` is below the output count the launcher sized `dst` for; this thread owns the
    // element `(n, y, x, o)` of the view.
    unsafe {
        store(
            &mut dst,
            n * dst_img as usize + pixel * dst_pix as usize + o,
            value,
        )
    };
}

/// The first convolution of a uint8 network: planar NCHW input of 3 channels, each value divided
/// by 255, then `act(sum + bias)`.
///
/// `src` is `[batch][3][h][width]` bytes. Launch as [`conv_nhwc_f32`].
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn conv_first_u8_f32(
    src: &[u8],
    weight: &[f32],
    bias: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    wc: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    k: u32,
    stride: u32,
    pad: u32,
    dst_pix: u32,
    dst_img: u32,
    act: u32,
) {
    let i = thread::index_1d().get();
    let (oc, ow, oh) = (oc as usize, ow as usize, oh as usize);
    if i >= batch as usize * oh * ow * oc {
        return;
    }
    let (o, x, y, n) = split(i, oc, ow, oh);
    let (k, stride, pad) = (k as usize, stride as usize, pad as usize);
    let (h, width, wc) = (h as usize, width as usize, wc as usize);
    let plane = h * width;
    let base = o * k * k * wc;
    let mut acc = 0.0f32;
    let mut ky = 0;
    while ky < k {
        let mut kx = 0;
        while kx < k {
            let (iy, ix) = (tap(y, ky, stride, pad), tap(x, kx, stride, pad));
            if inside(iy, h) && inside(ix, width) {
                let s = n * 3 * plane + iy as usize * width + ix as usize;
                let wt = base + (ky * k + kx) * wc;
                let mut c = 0;
                while c < 3 {
                    acc += (src[s + c * plane] as f32 / 255.0) * weight[wt + c];
                    c += 1;
                }
            }
            kx += 1;
        }
        ky += 1;
    }
    let value = activate(acc + bias[o], act);
    // SAFETY: as in `conv_nhwc_f32`.
    unsafe {
        store(
            &mut dst,
            n * dst_img as usize + (y * ow + x) * dst_pix as usize + o,
            value,
        )
    };
}

/// Depthwise FP32 convolution of an NHWC view: output channel `ch` reads input channel
/// `ch / mult` only (`mult` is 1 for a plain depthwise convolution, 2 where a stage doubles its
/// width), with the epilogue `act(sum + bias) + residual`.
///
/// `weight` is `[k * k][wc]` over the `c` output channels. Launch as [`conv_nhwc_f32`] with
/// `oc = c` threads per pixel; the source view holds `c / mult` channels.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn conv_dw_f32(
    src: &[f32],
    weight: &[f32],
    bias: &[f32],
    residual: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    wc: u32,
    oh: u32,
    ow: u32,
    c: u32,
    mult: u32,
    k: u32,
    stride: u32,
    pad: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
    res_pix: u32,
    res_img: u32,
    act: u32,
    has_res: u32,
) {
    let i = thread::index_1d().get();
    let (c, ow, oh) = (c as usize, ow as usize, oh as usize);
    if i >= batch as usize * oh * ow * c {
        return;
    }
    let (ch, x, y, n) = split(i, c, ow, oh);
    let (k, stride, pad) = (k as usize, stride as usize, pad as usize);
    let (h, width, wc) = (h as usize, width as usize, wc as usize);
    let src_ch = ch / mult as usize;
    let mut acc = 0.0f32;
    let mut ky = 0;
    while ky < k {
        let mut kx = 0;
        while kx < k {
            let (iy, ix) = (tap(y, ky, stride, pad), tap(x, kx, stride, pad));
            if inside(iy, h) && inside(ix, width) {
                let s = n * src_img as usize
                    + (iy as usize * width + ix as usize) * src_pix as usize
                    + src_ch;
                acc += src[s] * weight[(ky * k + kx) * wc + ch];
            }
            kx += 1;
        }
        ky += 1;
    }
    let mut value = activate(acc + bias[ch], act);
    let pixel = y * ow + x;
    if has_res != 0 {
        value += residual[n * res_img as usize + pixel * res_pix as usize + ch];
    }
    // SAFETY: as in `conv_nhwc_f32`.
    unsafe {
        store(
            &mut dst,
            n * dst_img as usize + pixel * dst_pix as usize + ch,
            value,
        )
    };
}

/// The max-blur pool of an anti-aliased stem (`MaxBlurPooling2D`): a 2 x 2 max pool at stride 1
/// padded by one at the end (padding is minus infinity; a NaN is kept), then a depthwise 3 x 3
/// convolution at stride 2 of the pooled map, padded by one at the end (zeros), no bias and no
/// activation. The pooled value of a tap is computed where the tap reads it, so no intermediate
/// map exists; the sum is in the order of [`conv_dw_f32`] (kernel row, kernel column).
///
/// `weight` is `[9][c]` (`[ky * 3 + kx][c]`). The output is `oh = (h - 2) / 2 + 1` by
/// `ow = (width - 2) / 2 + 1`. Launch as [`conv_nhwc_f32`] with `c` threads per output pixel.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn conv_maxblur_f32(
    src: &[f32],
    weight: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    c: u32,
    oh: u32,
    ow: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
) {
    let Some((ch, x, y, n)) = thread_output(batch, (oh, ow, c)) else {
        return;
    };
    let (h, width, c, ow) = (h as usize, width as usize, c as usize, ow as usize);
    let mut acc = 0.0f32;
    let mut ky = 0;
    while ky < 3 {
        let mut kx = 0;
        while kx < 3 {
            let (py, px) = (2 * y + ky, 2 * x + kx);
            if py < h && px < width {
                let mut best = f32::NEG_INFINITY;
                let mut dy = 0;
                while dy < 2 {
                    let mut dx = 0;
                    while dx < 2 {
                        if py + dy < h && px + dx < width {
                            let v = src[n * src_img as usize
                                + ((py + dy) * width + px + dx) * src_pix as usize
                                + ch];
                            if v > best || v.is_nan() {
                                best = v;
                            }
                        }
                        dx += 1;
                    }
                    dy += 1;
                }
                acc += best * weight[(ky * 3 + kx) * c + ch];
            }
            kx += 1;
        }
        ky += 1;
    }
    // SAFETY: the thread index is below the output count the launcher sized `dst` for; this thread
    // owns the element `(n, y, x, ch)` of the view.
    unsafe {
        store(
            &mut dst,
            n * dst_img as usize + (y * ow + x) * dst_pix as usize + ch,
            acc,
        )
    };
}

/// The pooling of the OCR networks' stems and heads: a `kh x kw` window moved by `(sy, sx)`, its
/// maximum (`mode` 0, the pad is minus infinity: a position past the end is skipped; a NaN is kept)
/// or its mean (`mode` 1, over the positions inside the map, as `count_include_pad = 0`). A window of
/// 1 x 1 is a strided pick, so a stride of `(2, 1)` is the same kernel. The output is
/// `oh = (h + pad_y - kh) / sy + 1` by `ow = (width + pad_x - kw) / sx + 1` where `pad_y`, `pad_x`
/// (below `kh`, `kw`) are the positions the last windows may reach past the end; the launcher
/// passes `oh` and `ow`. Launch as [`conv_nhwc_f32`] with `c` threads per output pixel.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn conv_window_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    h: u32,
    width: u32,
    c: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    oh: u32,
    ow: u32,
    mode: u32,
    src_pix: u32,
    src_img: u32,
    dst_pix: u32,
    dst_img: u32,
) {
    let Some((ch, x, y, n)) = thread_output(batch, (oh, ow, c)) else {
        return;
    };
    let (h, width, ow) = (h as usize, width as usize, ow as usize);
    let mut best = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    let mut count = 0u32;
    let mut dy = 0;
    while dy < kh as usize {
        let mut dx = 0;
        while dx < kw as usize {
            let (iy, ix) = (y * sy as usize + dy, x * sx as usize + dx);
            if iy < h && ix < width {
                let v = src[n * src_img as usize + (iy * width + ix) * src_pix as usize + ch];
                if v > best || v.is_nan() {
                    best = v;
                }
                sum += v;
                count += 1;
            }
            dx += 1;
        }
        dy += 1;
    }
    let value = if mode == 0 { best } else { sum / count as f32 };
    // SAFETY: the thread index is below the output count the launcher sized `dst` for; this thread
    // owns the element `(n, y, x, ch)` of the view.
    unsafe {
        store(
            &mut dst,
            n * dst_img as usize + (y * ow + x) * dst_pix as usize + ch,
            value,
        )
    };
}
