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
//! A fixed accumulation order per output element (kernel row, kernel column, input channel,
//! ascending; the dense kernel sums in blocks, see [`conv_nhwc_f32`]), so an output element is the
//! same bits whatever the batch size or the launch shape holds (plan section 7, rung 3, BI-1). Plain
//! multiplies and adds, no TF32: this is the `fp32` precision mode that judges the others. The dense
//! kernel stages tiles of weights and inputs in shared memory and each thread owns several outputs;
//! the other kernels use one thread per output element. The tensor-core paths are the `convmma` area.
//!
//! Tensors are views of NHWC buffers: pixel `(y, x)` of image `n` is at element
//! `n * img + (y * width + x) * pix`, channel `c` at `+ c`, where the launcher has already
//! advanced the slice to the view's first channel and first row. Weights are `[oc][ky][kx][wc]`
//! (`wc` the input-channel stride, the channel count rounded up to a multiple of 8, the padding
//! zero); depthwise weights are `[ky * k + kx][wc]` over the output channels. The activation code
//! is the host's `Epilogue`: 0 none, 1 SiLU, 2 sigmoid, 3 ReLU, 4 ReLU after the residual, 5 hard sigmoid.
//! The host reference and emulation are in
//! `gpu_nn::reference::conv`; the launchers in `gpu_nn::kernels::conv`.

use cuda_device::{DisjointSlice, SharedArray, device, kernel, thread};

use crate::common::{
    coordinate, dw_entry, epilogue, first_u8_entry, maxblur_entry, prelu_entry, split,
};

/// No activation.
pub const ACT_NONE: u32 = 0;
/// `x / (1 + e^-x)`.
pub const ACT_SILU: u32 = 1;
/// `1 / (1 + e^-x)`.
pub const ACT_SIGMOID: u32 = 2;
/// `max(x, 0)`; a NaN stays a NaN, as `torch.relu`.
pub const ACT_RELU: u32 = 3;
/// `max(sum + bias + residual, 0)`: the ReLU of a `ResNet` basic block, after the shortcut is added
/// (the launcher refuses it without a residual).
pub const ACT_RELU_AFTER_RESIDUAL: u32 = 4;
/// `min(max(x * 0.166_666_7 + 0.5, 0), 1)`: ONNX `HardSigmoid` with the exporter's `alpha` (the FP32
/// value of 0.166_666_7, not 1/6) and `beta`; a NaN stays a NaN.
pub const ACT_HARD_SIGMOID: u32 = 5;

/// Input channels of one tap summed in sequence before the block sum is added on (see
/// [`conv_nhwc_f32`]); `gpu_nn::reference::conv::ACC_BLOCK` is the host's copy.
const ACC_BLOCK: usize = 16;

/// Block sums added in sequence into a group sum before it is added to the total;
/// `gpu_nn::reference::conv::ACC_GROUP` is the host's copy.
const ACC_GROUP: usize = 16;

/// The output element this thread owns, `(channel, x, y, image)`, or `None` past the last of
/// `batch` images of `oh * ow` pixels of `c` channels.
#[device]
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

/// Threads per block of [`conv_nhwc_f32`] (four warps); the launcher mirrors this value
/// (`tests/kernel_abi.rs` keeps the two equal).
pub const DENSE_THREADS: usize = 128;
/// Output pixels one block of [`conv_nhwc_f32`] covers (counted over the whole batch).
pub const DENSE_PIXELS: usize = 64;
/// Output channels one block of [`conv_nhwc_f32`] covers.
pub const DENSE_CHANNELS: usize = 32;
/// Output channels one thread sums: `DENSE_CHANNELS / CHANNEL_LANES`.
const THREAD_CHANNELS: usize = 4;
/// Output pixels one thread sums: `DENSE_PIXELS / PIXEL_LANES`.
const THREAD_PIXELS: usize = 4;
/// Threads across the channels of a tile; channel `to + CHANNEL_LANES * r` is a thread's `r`-th.
const CHANNEL_LANES: usize = DENSE_CHANNELS / THREAD_CHANNELS;
/// Threads across the pixels of a tile; pixel `tp + PIXEL_LANES * q` is a thread's `q`-th.
const PIXEL_LANES: usize = DENSE_PIXELS / THREAD_PIXELS;
/// Floats between two rows of a shared tile: one block of channels plus one, so the rows a warp
/// reads at once start in different banks.
const ROW: usize = ACC_BLOCK + 1;
/// Floats of the shared weight tile: [`DENSE_CHANNELS`] rows of one block of channels.
const WEIGHT_TILE: usize = DENSE_CHANNELS * ROW;
/// Floats of the shared input tile: [`DENSE_PIXELS`] rows of one block of channels.
const SOURCE_TILE: usize = DENSE_PIXELS * ROW;
/// A tile row's image index when its pixel is past the batch: every tap of it is outside.
const NO_IMAGE: u32 = u32::MAX;

/// Dense FP32 convolution of an NHWC view with the epilogue `act(sum + bias) + residual`.
///
/// The sum is blocked: up to `ACC_BLOCK` consecutive input channels of a tap add into a block sum
/// (one fused multiply-add each, from `+0.0`), `ACC_GROUP` block sums add into a group sum, and the
/// group sums add into the total. The rounding error of n terms then grows as
/// `ACC_BLOCK + ACC_GROUP + n / (ACC_BLOCK * ACC_GROUP)` rather than n, the tiled reduction of
/// production libraries (CUTLASS's split-K partial sums, NumPy's pairwise sum). A tap outside the
/// image adds no block, and the blocks are counted in order, so an output element is the same bits
/// whatever the batch size or launch shape. The host copy of this order is
/// `gpu_nn::reference::conv::conv`.
///
/// Tiled: a block of [`DENSE_THREADS`] threads owns [`DENSE_CHANNELS`] output channels of
/// [`DENSE_PIXELS`] output pixels, and a thread sums [`THREAD_CHANNELS`] x [`THREAD_PIXELS`] of them.
/// For each tap and each block of input channels, the block first stages the tile's weights
/// (`[channel][block channel]`) and inputs (`[pixel][block channel]`) in shared memory, each row a
/// run of consecutive floats in global memory, so the loads coalesce (CUDA C++ Best Practices
/// Guide, "Coalesced Access to Global Memory"), and every thread then reads each staged value for
/// four outputs from shared memory (same guide, "Shared Memory"; rows padded by one float against
/// bank conflicts). Each output keeps its own block, group and total in the order above, so the
/// tiling changes which thread loads a value, never what an output adds or in which order.
///
/// Launch: blocks of [`DENSE_THREADS`] over a grid of `ceil(batch * oh * ow / DENSE_PIXELS)` by
/// `ceil(oc / DENSE_CHANNELS)`. The launcher checks every view against its shape and refuses
/// coordinates past `i32`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one function because shared-memory pointers do not cross a call"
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
    static mut WEIGHTS: SharedArray<f32, WEIGHT_TILE> = SharedArray::UNINIT;
    static mut SOURCES: SharedArray<f32, SOURCE_TILE> = SharedArray::UNINIT;
    static mut PIX_IMAGE: SharedArray<u32, DENSE_PIXELS> = SharedArray::UNINIT;
    static mut PIX_Y: SharedArray<u32, DENSE_PIXELS> = SharedArray::UNINIT;
    static mut PIX_X: SharedArray<u32, DENSE_PIXELS> = SharedArray::UNINIT;
    // SAFETY: raw pointers to this block's shared arrays, written and read behind the barriers
    // below, each slot written by one thread between two barriers.
    let (w_tile, s_tile, pix_image, pix_y, pix_x) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut WEIGHTS),
            SharedArray::as_raw_mut_ptr(&raw mut SOURCES),
            SharedArray::as_raw_mut_ptr(&raw mut PIX_IMAGE),
            SharedArray::as_raw_mut_ptr(&raw mut PIX_Y),
            SharedArray::as_raw_mut_ptr(&raw mut PIX_X),
        )
    };
    let tid = thread::threadIdx_x() as usize;
    let p0 = thread::blockIdx_x() as usize * DENSE_PIXELS;
    let o0 = thread::blockIdx_y() as usize * DENSE_CHANNELS;
    let (oc, ow, oh) = (oc as usize, ow as usize, oh as usize);
    let (k, c_in, wc) = (k as usize, c_in as usize, wc as usize);
    let pixels = oh * ow;
    let total = batch as usize * pixels;

    // The tile's pixels: image, and the output coordinates; a tap's input coordinate is
    // `coordinate`, the one 32-bit form.
    if tid < DENSE_PIXELS {
        let p = p0 + tid;
        let (n, y, x) = if p < total {
            let (n, rest) = (p / pixels, p % pixels);
            (n as u32, (rest / ow) as u32, (rest % ow) as u32)
        } else {
            (NO_IMAGE, 0, 0)
        };
        // SAFETY: `tid < DENSE_PIXELS`, the tables' length; one writer per slot.
        unsafe {
            *pix_image.add(tid) = n;
            *pix_y.add(tid) = y;
            *pix_x.add(tid) = x;
        }
    }
    thread::sync_threads();

    let (to, tp) = (tid % CHANNEL_LANES, tid / CHANNEL_LANES);
    // The loaders: thread `tid` stages column `tid % ACC_BLOCK` of rows `tid / ACC_BLOCK + 8 j`.
    let (load_col, load_row) = (tid % ACC_BLOCK, tid / ACC_BLOCK);
    let load_step = DENSE_THREADS / ACC_BLOCK;
    let mut acc = [0.0f32; THREAD_CHANNELS * THREAD_PIXELS];
    let mut group = [0.0f32; THREAD_CHANNELS * THREAD_PIXELS];
    let mut blocks = [0usize; THREAD_PIXELS];
    let mut ky = 0;
    while ky < k {
        let mut kx = 0;
        while kx < k {
            let tap = ky * k + kx;
            let mut hit = [false; THREAD_PIXELS];
            let mut q = 0;
            while q < THREAD_PIXELS {
                // SAFETY: `tp + PIXEL_LANES * q < DENSE_PIXELS`; the tables were filled before the
                // first barrier and are not written again.
                let (n, y, x) = unsafe {
                    (
                        *pix_image.add(tp + PIXEL_LANES * q),
                        *pix_y.add(tp + PIXEL_LANES * q) as usize,
                        *pix_x.add(tp + PIXEL_LANES * q) as usize,
                    )
                };
                let at = (
                    coordinate(y, ky, stride as usize, (pad as usize, h as usize)),
                    coordinate(x, kx, stride as usize, (pad as usize, width as usize)),
                );
                hit[q] = n != NO_IMAGE && at.0.is_some() && at.1.is_some();
                q += 1;
            }
            let mut c0 = 0;
            while c0 < c_in {
                let count = if c_in - c0 < ACC_BLOCK {
                    c_in - c0
                } else {
                    ACC_BLOCK
                };
                let live = load_col < count;
                let mut row = load_row;
                while row < DENSE_CHANNELS {
                    let o = o0 + row;
                    let value = if live && o < oc {
                        weight[(o * k * k + tap) * wc + c0 + load_col]
                    } else {
                        0.0
                    };
                    // SAFETY: `row < DENSE_CHANNELS` and `load_col < ACC_BLOCK < ROW`; one writer.
                    unsafe { *w_tile.add(row * ROW + load_col) = value };
                    row += load_step;
                }
                let mut row = load_row;
                while row < DENSE_PIXELS {
                    // SAFETY: `row < DENSE_PIXELS`, filled before the first barrier.
                    let (n, y, x) = unsafe {
                        (
                            *pix_image.add(row),
                            *pix_y.add(row) as usize,
                            *pix_x.add(row) as usize,
                        )
                    };
                    let at = (
                        coordinate(y, ky, stride as usize, (pad as usize, h as usize)),
                        coordinate(x, kx, stride as usize, (pad as usize, width as usize)),
                    );
                    let value = match at {
                        (Some(iy), Some(ix)) if live && n != NO_IMAGE => {
                            src[n as usize * src_img as usize
                                + (iy * width as usize + ix) * src_pix as usize
                                + c0
                                + load_col]
                        }
                        _ => 0.0,
                    };
                    // SAFETY: `row < DENSE_PIXELS` and `load_col < ROW`; one writer.
                    unsafe { *s_tile.add(row * ROW + load_col) = value };
                    row += load_step;
                }
                thread::sync_threads();

                let mut block = [0.0f32; THREAD_CHANNELS * THREAD_PIXELS];
                let mut c = 0;
                while c < count {
                    let mut w = [0.0f32; THREAD_CHANNELS];
                    let mut r = 0;
                    while r < THREAD_CHANNELS {
                        // SAFETY: `to + CHANNEL_LANES * r < DENSE_CHANNELS`, `c < ROW`; staged
                        // before the barrier above.
                        w[r] = unsafe { *w_tile.add((to + CHANNEL_LANES * r) * ROW + c) };
                        r += 1;
                    }
                    let mut q = 0;
                    while q < THREAD_PIXELS {
                        // SAFETY: `tp + PIXEL_LANES * q < DENSE_PIXELS`, `c < ROW`; staged before
                        // the barrier above.
                        let s = unsafe { *s_tile.add((tp + PIXEL_LANES * q) * ROW + c) };
                        let mut r = 0;
                        while r < THREAD_CHANNELS {
                            let at = q * THREAD_CHANNELS + r;
                            block[at] = s.mul_add(w[r], block[at]);
                            r += 1;
                        }
                        q += 1;
                    }
                    c += 1;
                }
                let mut q = 0;
                while q < THREAD_PIXELS {
                    if hit[q] {
                        let mut r = 0;
                        while r < THREAD_CHANNELS {
                            group[q * THREAD_CHANNELS + r] += block[q * THREAD_CHANNELS + r];
                            r += 1;
                        }
                        blocks[q] += 1;
                        if blocks[q] == ACC_GROUP {
                            let mut r = 0;
                            while r < THREAD_CHANNELS {
                                let at = q * THREAD_CHANNELS + r;
                                acc[at] += group[at];
                                group[at] = 0.0;
                                r += 1;
                            }
                            blocks[q] = 0;
                        }
                    }
                    q += 1;
                }
                // The next block of channels overwrites the tiles.
                thread::sync_threads();
                c0 += ACC_BLOCK;
            }
            kx += 1;
        }
        ky += 1;
    }

    // The totals in an array of their own, filled at constant indices: the store loop below is
    // not unrolled (its epilogue is long), and indexing `acc` and `group` there at run time would
    // move them, and every fold above, into local memory.
    let mut sums = [0.0f32; THREAD_CHANNELS * THREAD_PIXELS];
    let mut at = 0;
    while at < THREAD_CHANNELS * THREAD_PIXELS {
        sums[at] = acc[at] + group[at];
        at += 1;
    }
    let mut q = 0;
    while q < THREAD_PIXELS {
        let p = p0 + tp + PIXEL_LANES * q;
        if p < total {
            let (n, pixel) = (p / pixels, p % pixels);
            let mut r = 0;
            while r < THREAD_CHANNELS {
                let o = o0 + to + CHANNEL_LANES * r;
                if o < oc {
                    let at = q * THREAD_CHANNELS + r;
                    let res = if has_res != 0 {
                        residual[n * res_img as usize + pixel * res_pix as usize + o]
                    } else {
                        0.0
                    };
                    let value = epilogue(sums[at] + bias[o], act, res, has_res != 0);
                    // SAFETY: `p < total` and `o < oc`, so `(n, pixel, o)` is an output element the
                    // launcher sized `dst` for, and this thread is the only one of the grid that owns it.
                    unsafe {
                        store(
                            &mut dst,
                            n * dst_img as usize + pixel * dst_pix as usize + o,
                            value,
                        )
                    };
                }
                r += 1;
            }
        }
        q += 1;
    }
}

first_u8_entry!(conv_first_u8_f32, f32, f32);

dw_entry!(conv_dw_f32, f32, f32);

maxblur_entry!(conv_maxblur_f32, f32);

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

prelu_entry!(conv_prelu_f32, f32);
