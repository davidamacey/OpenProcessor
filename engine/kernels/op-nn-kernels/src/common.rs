// SPDX-License-Identifier: Apache-2.0
//! FP16 conversions, the two activation precisions and block reductions shared by the areas.
//!
//! Source: `engine/kernels/ot-nn-kernels/src/common.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`, Apache-2.0), without its libdevice reciprocal square
//! root and FP16 pair helpers. Repeated rather than shared because cudakit-build gives each kernel
//! crate its own workspace and allows no path dependency (each area's source hash covers its own
//! crate only). Storage is FP16 or FP32, arithmetic FP32, and every FP16 store rounds to nearest
//! even.

use cuda_device::{thread, warp};

/// Most warps a block may have (1024 threads); the size of a reduction's scratch.
pub const MAX_WARPS: usize = 32;

/// The index a selection (`norm_argmax_*`, `norm_topk_select`) answers for a rank with nothing
/// selectable: an empty row, or one that holds only NaN, which is what an FP16 pass that overflowed
/// leaves behind. A kernel that indexes with a selection's ids must test for it first, because the
/// value is far outside every buffer.
pub const NO_INDEX: u32 = u32::MAX;

/// The FP32 value of FP16 bits (exact).
#[inline(always)]
pub fn f32_of(bits: u16) -> f32 {
    f16::from_bits(bits) as f32
}

/// `value` rounded to the nearest FP16, as bits; past 65504 it overflows to infinity.
#[inline(always)]
pub fn f16_of(value: f32) -> u16 {
    (value as f16).to_bits()
}

/// An activation element of a kernel that runs in either precision: FP16 bits (`u16`) or FP32.
/// Arithmetic is FP32 either way; [`Act::store`] rounds once to FP16 or keeps the value.
pub trait Act: Copy {
    /// The FP32 value.
    fn load(self) -> f32;
    /// `value` as stored: rounded to the nearest FP16, or kept.
    fn store(value: f32) -> Self;
}

impl Act for u16 {
    #[inline(always)]
    fn load(self) -> f32 {
        f32_of(self)
    }

    #[inline(always)]
    fn store(value: f32) -> Self {
        f16_of(value)
    }
}

impl Act for f32 {
    #[inline(always)]
    fn load(self) -> f32 {
        self
    }

    #[inline(always)]
    fn store(value: f32) -> Self {
        value
    }
}

/// Combines `value` over the whole block with `combine` and returns the result to every thread.
///
/// Each warp reduces with an xor butterfly, then every warp reduces the partials the same way, so
/// every thread gets the same bits (IEEE addition and `max` are commutative). Missing warps
/// contribute `identity`. The leading barrier lets one scratch serve consecutive reductions.
/// `gpu_nn::reference::emulate::block_sum` is the host's copy of this order.
///
/// # Safety
///
/// Every thread of the block must call it (it has barriers), the block must have a multiple of
/// 32 threads, and `scratch` must point at [`MAX_WARPS`] slots of shared memory that nothing else
/// uses meanwhile.
#[inline(always)]
pub unsafe fn block_reduce(
    value: f32,
    identity: f32,
    scratch: *mut f32,
    combine: impl Fn(f32, f32) -> f32,
) -> f32 {
    let mut v = value;
    let mut offset = 16u32;
    while offset > 0 {
        v = combine(v, warp::shuffle_xor_f32(v, offset));
        offset >>= 1;
    }
    let warp_index = thread::threadIdx_x() as usize / 32;
    let lane = warp::lane_id() as usize;
    let warps = thread::blockDim_x() as usize / 32;
    thread::sync_threads();
    if lane == 0 {
        // SAFETY: `warp_index < MAX_WARPS` because a block has at most 1024 threads.
        unsafe { *scratch.add(warp_index) = v };
    }
    thread::sync_threads();
    v = if lane < warps {
        // SAFETY: every warp wrote its slot before the barrier above; `lane < 32 = MAX_WARPS`.
        unsafe { *scratch.add(lane) }
    } else {
        identity
    };
    let mut offset = 16u32;
    while offset > 0 {
        v = combine(v, warp::shuffle_xor_f32(v, offset));
        offset >>= 1;
    }
    v
}

/// The sum of `value` over the block.
///
/// # Safety
///
/// As [`block_reduce`].
#[inline(always)]
pub unsafe fn block_sum(value: f32, scratch: *mut f32) -> f32 {
    // SAFETY: the caller upholds `block_reduce`'s contract.
    unsafe { block_reduce(value, 0.0, scratch, |a, b| a + b) }
}

/// The maximum of `value` over the block.
///
/// # Safety
///
/// As [`block_reduce`].
#[inline(always)]
pub unsafe fn block_max(value: f32, scratch: *mut f32) -> f32 {
    // SAFETY: the caller upholds `block_reduce`'s contract.
    unsafe { block_reduce(value, f32::NEG_INFINITY, scratch, f32::max) }
}

/// Feature levels of a detection head (P3, P4, P5).
pub const LEVELS: usize = 3;

/// The level of anchor `a` and its cell: `(stride, x, y)` from the three levels' widths and the
/// anchor offsets of levels 1 and 2. Shared by the `yolo` and `obb` areas' decodes.
#[inline(always)]
pub fn cell(
    a: usize,
    widths: [usize; LEVELS],
    offsets: [usize; LEVELS],
    strides: [f32; LEVELS],
) -> (f32, usize, usize) {
    let level = if a >= offsets[2] {
        2
    } else if a >= offsets[1] {
        1
    } else {
        0
    };
    let local = a - offsets[level];
    (strides[level], local % widths[level], local / widths[level])
}

/// The epilogue after the sum and the bias: the activation (the codes of `conv::ACT_*`: 1 SiLU, 2
/// sigmoid, 3 ReLU, 5 hard sigmoid with the exporter's slope, the FP32 value of 0.166_666_7; anything
/// else none), the same expressions as PyTorch's in FP32. Code 4 is [`epilogue`]'s.
#[inline(always)]
pub fn activate(value: f32, act: u32) -> f32 {
    match act {
        1 => value / (1.0 + (-value).exp()),
        2 => 1.0 / (1.0 + (-value).exp()),
        3 => {
            if value < 0.0 {
                0.0
            } else {
                value
            }
        }
        5 => {
            let y = value * 0.166_666_7 + 0.5;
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

/// The value of an element after the sum and the bias: the activation, then the residual when
/// `has_res`; with act 4 (`conv::ACT_RELU_AFTER_RESIDUAL`) the residual is added first and the ReLU
/// follows, as the shortcut of a `ResNet` basic block.
#[inline(always)]
pub fn epilogue(sum_bias: f32, act: u32, residual: f32, has_res: bool) -> f32 {
    if act == 4 {
        let total = if has_res {
            sum_bias + residual
        } else {
            sum_bias
        };
        return activate(total, 3);
    }
    let value = activate(sum_bias, act);
    if has_res { value + residual } else { value }
}

/// The input coordinate of output coordinate `o` at tap offset `t` (the kernel row or column,
/// times the dilation): `o * stride + t - pad` when it lies in `0..size`, `None` outside (padding).
///
/// The one implementation of this arithmetic, in 32 bits on purpose. The 64-bit `a - b` of two
/// `u32` widened to 64 bits (`(o * stride + t) as i64 - pad as i64`, or the same in `usize`) came
/// out of both ptxas versions tried (the builder's 13.0.88 and the driver's JIT) with a high word of
/// all ones whenever `b` was zero, so every tap of a layer without padding fell outside the image
/// and the layer summed to 0. Narrowing to `u32` first keeps the subtraction a 32-bit one, which
/// ptxas gets right. The same shape in any other `usize` or `i64` subtraction of values that
/// started as `u32` is the same hazard; `cargo xtask kernels check` fails on the PTX it makes.
///
/// Range: `size`, `pad` and `o * stride + t` stay below `i32::MAX`; the launchers refuse a shape
/// whose padded side is larger (`MAX_PADDED_SIDE` of `gpu_nn::shape`).
#[inline(always)]
pub fn coordinate(o: usize, t: usize, stride: usize, (pad, size): (usize, usize)) -> Option<usize> {
    let v = (o as u32 * stride as u32 + t as u32) as i32 - pad as i32;
    if v >= 0 && (v as u32) < size as u32 {
        Some(v as usize)
    } else {
        None
    }
}

/// `(channel, x, y, image)` of output element `i` of `oc`-channel, `ow`-wide, `oh`-high images.
#[inline(always)]
pub fn split(i: usize, oc: usize, ow: usize, oh: usize) -> (usize, usize, usize, usize) {
    let (c, rest) = (i % oc, i / oc);
    let (x, rest) = (rest % ow, rest / ow);
    (c, x, rest % oh, rest / oh)
}

/// The geometry of a convolution's taps: the input size, the weights' channel stride and the
/// kernel's side, stride and padding.
#[derive(Clone, Copy)]
pub struct Taps {
    /// Input height.
    pub h: usize,
    /// Input width.
    pub width: usize,
    /// The weights' input-channel stride.
    pub wc: usize,
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Padding.
    pub pad: usize,
}

/// The sum of a depthwise convolution at output `(y, x)` of image `n`, channel `ch` (reading input
/// channel `ch / mult`): activations in either storage, FP32 weights `[k * k][wc]`, products added in
/// the order kernel row, kernel column. `pix` and `img` are the input view's strides.
#[inline(always)]
pub fn dw_sum<A: Act>(
    src: &[A],
    weight: &[f32],
    t: Taps,
    (pix, img, mult): (usize, usize, usize),
    (ch, x, y, n): (usize, usize, usize, usize),
) -> f32 {
    let src_ch = ch / mult;
    let mut acc = 0.0f32;
    let mut ky = 0;
    while ky < t.k {
        let mut kx = 0;
        while kx < t.k {
            let at = (
                coordinate(y, ky, t.stride, (t.pad, t.h)),
                coordinate(x, kx, t.stride, (t.pad, t.width)),
            );
            if let (Some(iy), Some(ix)) = at {
                let s = n * img + (iy * t.width + ix) * pix + src_ch;
                acc += src[s].load() * weight[(ky * t.k + kx) * t.wc + ch];
            }
            kx += 1;
        }
        ky += 1;
    }
    acc
}

/// Defines a first-layer kernel (`conv_first_u8_f32`, `convmma_first_u8_f16`): planar `uint8` input
/// of 3 channels over 255 (or centred), weights of storage `$w`, output of storage `$out`,
/// `act(sum + bias)`. One signature for both precisions, so they cannot drift; the body is
/// [`crate::first::run`], which also says how the launch is shaped. The call site imports `kernel`
/// and `DisjointSlice`.
#[cfg(any(feature = "conv", feature = "convmma"))]
macro_rules! first_u8_entry {
    ($name:ident, $w:ty, $out:ty) => {
        /// The first layer from `uint8` planes. Launch: [`crate::first`].
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            src: &[u8],
            weight: &[$w],
            bias: &[f32],
            mut dst: DisjointSlice<$out>,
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
            centred: u32,
        ) {
            static mut TABLE: cuda_device::SharedArray<f32, { $crate::first::TABLE }> =
                cuda_device::SharedArray::UNINIT;
            static mut TILE: cuda_device::SharedArray<f32, { $crate::first::TILE }> =
                cuda_device::SharedArray::UNINIT;
            // SAFETY: raw pointers to this block's two shared arrays, which `first::run` fills and
            // reads behind its barriers.
            let shared = unsafe {
                (
                    cuda_device::SharedArray::as_raw_mut_ptr(&raw mut TABLE),
                    cuda_device::SharedArray::as_raw_mut_ptr(&raw mut TILE),
                )
            };
            $crate::first::run(
                src,
                weight,
                bias,
                &mut dst,
                $crate::first::First {
                    batch,
                    h,
                    width,
                    wc,
                    oh,
                    ow,
                    oc,
                    k,
                    stride,
                    pad,
                    dst_pix,
                    dst_img,
                    act,
                    centred,
                },
                shared,
            );
        }
    };
}
#[cfg(any(feature = "conv", feature = "convmma"))]
pub(crate) use first_u8_entry;

/// Defines a depthwise kernel (`conv_dw_f32`, `convmma_dw_f16`): activations of storage `$a`, FP32
/// weights and bias, output of storage `$out`, `act(sum + bias) + residual` rounded once on the
/// store. See [`dw_sum`].
#[cfg(any(feature = "conv", feature = "convmma"))]
macro_rules! dw_entry {
    ($name:ident, $a:ty, $out:ty) => {
        /// A depthwise convolution of an NHWC view, output channel `ch` reading input channel
        /// `ch / mult`. Launch: one thread per output element.
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            src: &[$a],
            weight: &[f32],
            bias: &[f32],
            residual: &[$a],
            mut dst: DisjointSlice<$out>,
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
            let i = cuda_device::thread::index_1d().get();
            let (c, ow, oh) = (c as usize, ow as usize, oh as usize);
            if i >= batch as usize * oh * ow * c {
                return;
            }
            let (ch, x, y, n) = $crate::common::split(i, c, ow, oh);
            let taps = $crate::common::Taps {
                h: h as usize,
                width: width as usize,
                wc: wc as usize,
                k: k as usize,
                stride: stride as usize,
                pad: pad as usize,
            };
            let strides = (src_pix as usize, src_img as usize, mult as usize);
            let acc = $crate::common::dw_sum(src, weight, taps, strides, (ch, x, y, n));
            let pixel = y * ow + x;
            let res = if has_res != 0 {
                <$a as $crate::common::Act>::load(
                    residual[n * res_img as usize + pixel * res_pix as usize + ch],
                )
            } else {
                0.0
            };
            let value = $crate::common::epilogue(acc + bias[ch], act, res, has_res != 0);
            // SAFETY: as in the first-layer kernel.
            unsafe {
                *dst.as_mut_ptr()
                    .add(n * dst_img as usize + pixel * dst_pix as usize + ch) =
                    <$out as $crate::common::Act>::store(value);
            }
        }
    };
}
#[cfg(any(feature = "conv", feature = "convmma"))]
pub(crate) use dw_entry;

/// Defines the max-blur pool kernel (`conv_maxblur_f32`, `convmma_maxblur_f16`) over activations of
/// storage `$e` with FP32 weights: a 2 x 2 max pool at stride 1 padded by one at the end (padding is
/// minus infinity; a NaN is kept), then a depthwise 3 x 3 convolution at stride 2 of the pooled map,
/// padded by one at the end (zeros), no bias and no activation. The pooled value of a tap is computed
/// where the tap reads it, so no intermediate map exists; the sum is in the order of the depthwise
/// kernel (kernel row, kernel column), in FP32, and rounded once on the store.
///
/// `weight` is `[9][c]` (`[ky * 3 + kx][c]`). The output is `oh = (h - 2) / 2 + 1` by
/// `ow = (width - 2) / 2 + 1`. Launch: one thread per output element over a 1-D grid covering
/// `batch * oh * ow * c` threads.
#[cfg(any(feature = "conv", feature = "convmma"))]
macro_rules! maxblur_entry {
    ($name:ident, $e:ty) => {
        #[doc = "The max-blur pool (see the `maxblur_entry` macro of the `common` module)."]
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            src: &[$e],
            weight: &[f32],
            mut dst: DisjointSlice<$e>,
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
            let i = cuda_device::thread::index_1d().get();
            let (c, ow, oh) = (c as usize, ow as usize, oh as usize);
            if i >= batch as usize * oh * ow * c {
                return;
            }
            let (ch, x, y, n) = $crate::common::split(i, c, ow, oh);
            let (h, width) = (h as usize, width as usize);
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
                                    let v = <$e as $crate::common::Act>::load(
                                        src[n * src_img as usize
                                            + ((py + dy) * width + px + dx) * src_pix as usize
                                            + ch],
                                    );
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
            // SAFETY: the thread index is below the output count the launcher sized `dst` for;
            // this thread owns the element `(n, y, x, ch)` of the view.
            unsafe {
                *dst.as_mut_ptr()
                    .add(n * dst_img as usize + (y * ow + x) * dst_pix as usize + ch) =
                    <$e as $crate::common::Act>::store(acc);
            }
        }
    };
}
#[cfg(any(feature = "conv", feature = "convmma"))]
pub(crate) use maxblur_entry;

/// Defines the per-channel `PReLU` kernel in place (`conv_prelu_f32`, `convmma_prelu_f16`) over
/// elements of storage `$e` with FP32 slopes: `x` where it is not negative, `x * slope[c]` (FP32,
/// rounded once on the store) where it is; a NaN stays a NaN. `x` is a strided view of an NHWC
/// buffer: element `(image, pixel, channel)` is at `image * img + pixel * pix + channel`. One
/// thread per element over a 1-D grid covering `batch * pixels * c` threads.
#[cfg(any(feature = "conv", feature = "convmma"))]
macro_rules! prelu_entry {
    ($name:ident, $e:ty) => {
        #[doc = "The per-channel `PReLU` in place (see the `prelu_entry` macro of the `common` module)."]
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            mut x: DisjointSlice<$e>,
            slope: &[f32],
            batch: u32,
            pixels: u32,
            c: u32,
            pix: u32,
            img: u32,
        ) {
            let i = cuda_device::thread::index_1d().get();
            let (c, pixels) = (c as usize, pixels as usize);
            if i >= batch as usize * pixels * c {
                return;
            }
            let (channel, rest) = (i % c, i / c);
            let (pixel, image) = (rest % pixels, rest / pixels);
            // SAFETY: the launcher checks `x` covers `batch` images of `pixels` pixels of `c`
            // channels at these strides; this thread owns the element it reads and writes.
            unsafe {
                let element = x
                    .as_mut_ptr()
                    .add(image * img as usize + pixel * pix as usize + channel);
                let value = <$e as $crate::common::Act>::load(*element);
                if value < 0.0 {
                    *element = <$e as $crate::common::Act>::store(value * slope[channel]);
                }
            }
        }
    };
}
#[cfg(any(feature = "conv", feature = "convmma"))]
pub(crate) use prelu_entry;

/// Defines a 5x5 max-pool kernel (`yolo_maxpool5_f32`, `convmma_maxpool5_f16`) over elements of
/// storage `$e`: `-inf` outside the image, a NaN propagated, the winning element copied.
#[cfg(any(feature = "yolo", feature = "convmma"))]
macro_rules! maxpool5_entry {
    ($name:ident, $e:ty) => {
        /// The 5x5 max pool, stride 1, padding 2. Launch: one thread per output element.
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            src: &[$e],
            mut dst: DisjointSlice<$e>,
            batch: u32,
            h: u32,
            width: u32,
            c: u32,
            src_pix: u32,
            src_img: u32,
            dst_pix: u32,
            dst_img: u32,
        ) {
            let i = cuda_device::thread::index_1d().get();
            let (h, width, c) = (h as usize, width as usize, c as usize);
            if i >= batch as usize * h * width * c {
                return;
            }
            let (ch, x, y, n) = $crate::common::split(i, c, width, h);
            let mut best = f32::NEG_INFINITY;
            let mut winner = <$e as $crate::common::Act>::store(f32::NEG_INFINITY);
            let mut dy = 0;
            while dy < 5 {
                let mut dx = 0;
                while dx < 5 {
                    let at = (
                        $crate::common::coordinate(y, dy, 1, (2, h)),
                        $crate::common::coordinate(x, dx, 1, (2, width)),
                    );
                    if let (Some(iy), Some(ix)) = at {
                        let e = src[n * src_img as usize
                            + (iy * width + ix) * src_pix as usize
                            + ch];
                        let v = <$e as $crate::common::Act>::load(e);
                        if v > best || v.is_nan() {
                            best = v;
                            winner = e;
                        }
                    }
                    dx += 1;
                }
                dy += 1;
            }
            let at = n * dst_img as usize + (y * width + x) * dst_pix as usize + ch;
            // SAFETY: `i` is below the output count the launcher sized `dst` for, so `at` is in
            // bounds; this thread owns that element.
            unsafe { *dst.as_mut_ptr().add(at) = winner };
        }
    };
}
#[cfg(any(feature = "yolo", feature = "convmma"))]
pub(crate) use maxpool5_entry;

/// Defines the nearest upsample by 2 (`yolo_upsample2_f32`, `convmma_upsample2_f16`) over elements
/// of storage `$e`; `h` and `width` are the input size.
#[cfg(any(feature = "yolo", feature = "convmma"))]
macro_rules! upsample2_entry {
    ($name:ident, $e:ty) => {
        /// `dst[2y + a][2x + b] = src[y][x]`. Launch: one thread per output element.
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            src: &[$e],
            mut dst: DisjointSlice<$e>,
            batch: u32,
            h: u32,
            width: u32,
            c: u32,
            src_pix: u32,
            src_img: u32,
            dst_pix: u32,
            dst_img: u32,
        ) {
            let i = cuda_device::thread::index_1d().get();
            let (oh, ow, c) = (2 * h as usize, 2 * width as usize, c as usize);
            if i >= batch as usize * oh * ow * c {
                return;
            }
            let (ch, x, y, n) = $crate::common::split(i, c, ow, oh);
            let v = src[n * src_img as usize
                + ((y / 2) * width as usize + x / 2) * src_pix as usize
                + ch];
            let at = n * dst_img as usize + (y * ow + x) * dst_pix as usize + ch;
            // SAFETY: as in the pool kernel.
            unsafe { *dst.as_mut_ptr().add(at) = v };
        }
    };
}
#[cfg(any(feature = "yolo", feature = "convmma"))]
pub(crate) use upsample2_entry;

/// Threads per block of the global average pool (eight warps); the launchers mirror this value
/// (`tests/kernel_abi.rs`).
#[cfg(any(feature = "yolo", feature = "ocr16", feature = "convmma"))]
pub const AVGPOOL_THREADS: usize = 256;
/// Channels one block of the global average pool covers, one per lane.
#[cfg(any(feature = "yolo", feature = "ocr16", feature = "convmma"))]
pub const AVGPOOL_CHANNELS: usize = 32;
/// Groups the global average pool sums at once: one per row of [`AVGPOOL_CHANNELS`] threads.
#[cfg(any(feature = "yolo", feature = "ocr16", feature = "convmma"))]
pub const AVGPOOL_ROWS: usize = AVGPOOL_THREADS / AVGPOOL_CHANNELS;
/// Pixels summed in sequence into a block sum.
#[cfg(any(feature = "yolo", feature = "ocr16", feature = "convmma"))]
pub const AVGPOOL_ACC_BLOCK: usize = 16;
/// Block sums added in sequence into a group sum.
#[cfg(any(feature = "yolo", feature = "ocr16", feature = "convmma"))]
pub const AVGPOOL_ACC_GROUP: usize = 16;

/// The sum of the pixels of channel `$ch` of image `$n` for one thread of a block of [`AVGPOOL_THREADS`]
/// threads that all run it (it has barriers), in the order [`avgpool_entry`] documents: the value of the
/// threads of the first row of [`AVGPOOL_CHANNELS`] lanes is the channel's sum, the other rows' is 0.
/// `$groups` is a pointer to `AVGPOOL_THREADS` FP32 slots of shared memory nothing else uses meanwhile.
/// A macro because a shared-memory pointer cannot cross a function.
#[cfg(any(feature = "yolo", feature = "ocr16", feature = "convmma"))]
macro_rules! avgpool_sum {
    ($e:ty, $src:ident, $groups:expr, ($n:expr, $ch:expr, $live:expr), ($pixels:expr, $src_pix:expr, $src_img:expr)) => {{
        let groups: *mut f32 = $groups;
        let tid = cuda_device::thread::threadIdx_x() as usize;
        let row = tid / $crate::common::AVGPOOL_CHANNELS;
        let lane = tid % $crate::common::AVGPOOL_CHANNELS;
        let (n, ch, live, pixels) = ($n, $ch, $live, $pixels);
        let span = $crate::common::AVGPOOL_ACC_BLOCK * $crate::common::AVGPOOL_ACC_GROUP;
        let count = pixels.div_ceil(span);
        // `gpu_nn::reference::yolo::avgpool` is the host copy of this order.
        let mut sum = 0.0f32;
        let mut first = 0;
        while first < count {
            let g = first + row;
            let mut group = 0.0f32;
            if live && g < count {
                let mut p = g * span;
                let end = if p + span < pixels { p + span } else { pixels };
                while p < end {
                    let stop = if p + $crate::common::AVGPOOL_ACC_BLOCK < end {
                        p + $crate::common::AVGPOOL_ACC_BLOCK
                    } else {
                        end
                    };
                    let mut block = 0.0f32;
                    while p < stop {
                        block += <$e as $crate::common::Act>::load(
                            $src[n * $src_img as usize + p * $src_pix as usize + ch],
                        );
                        p += 1;
                    }
                    group += block;
                }
            }
            // SAFETY: `tid < AVGPOOL_THREADS`, the array's length; one writer per slot.
            unsafe { *groups.add(tid) = group };
            cuda_device::thread::sync_threads();
            if row == 0 {
                let mut j = 0;
                while j < $crate::common::AVGPOOL_ROWS && first + j < count {
                    // SAFETY: `j * AVGPOOL_CHANNELS + lane < AVGPOOL_THREADS`, written before the barrier.
                    sum += unsafe { *groups.add(j * $crate::common::AVGPOOL_CHANNELS + lane) };
                    j += 1;
                }
            }
            // The next round overwrites the group sums.
            cuda_device::thread::sync_threads();
            first += $crate::common::AVGPOOL_ROWS;
        }
        sum
    }};
}
#[cfg(any(feature = "yolo", feature = "ocr16", feature = "convmma"))]
pub(crate) use avgpool_sum;

/// Defines the global average pool (`yolo_avgpool_f32`, `ocr16_gpool_f16`) over elements of storage `$e`:
/// sums in FP32, one rounding on the store. See `yolo::avgpool` for the order of the sums.
#[cfg(any(feature = "yolo", feature = "ocr16"))]
macro_rules! avgpool_entry {
    ($name:ident, $e:ty) => {
        /// `dst[n][0][c] = mean over the pixels of src[n][pixel][c]`.
        ///
        /// Launch: blocks of `AVGPOOL_THREADS` over a grid of `ceil(c / AVGPOOL_CHANNELS)` by `batch`.
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            src: &[$e],
            mut dst: DisjointSlice<$e>,
            batch: u32,
            pixels: u32,
            c: u32,
            src_pix: u32,
            src_img: u32,
            dst_img: u32,
        ) {
            static mut GROUPS: cuda_device::SharedArray<f32, { $crate::common::AVGPOOL_THREADS }> =
                cuda_device::SharedArray::UNINIT;
            // SAFETY: a raw pointer to this block's shared group sums, written and read behind
            // barriers.
            let groups = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut GROUPS) };
            let tid = thread::threadIdx_x() as usize;
            let lane = tid % $crate::common::AVGPOOL_CHANNELS;
            let ch = thread::blockIdx_x() as usize * $crate::common::AVGPOOL_CHANNELS + lane;
            let n = thread::blockIdx_y() as usize;
            let (pixels, c) = (pixels as usize, c as usize);
            let live = ch < c && n < batch as usize;
            let sum = $crate::common::avgpool_sum!(
                $e,
                src,
                groups,
                (n, ch, live),
                (pixels, src_pix, src_img)
            );
            if tid / $crate::common::AVGPOOL_CHANNELS == 0 && live {
                // SAFETY: `ch < c` and `n < batch`: an output the launcher sized `dst` for, owned by
                // this thread alone (the first row of the one block of its channel and image).
                unsafe {
                    *dst.as_mut_ptr().add(n * dst_img as usize + ch) =
                        <$e as $crate::common::Act>::store(sum / pixels as f32)
                };
            }
        }
    };
}
#[cfg(any(feature = "yolo", feature = "ocr16"))]
pub(crate) use avgpool_entry;

/// Defines the per-channel gate product in place (`clip_scale_f32`, `ocr16_scale_f16`) over
/// elements of storage `$e`: the product is FP32 and rounds once to `$e`.
#[cfg(any(feature = "clip", feature = "ocr16"))]
macro_rules! scale_entry {
    ($name:ident, $e:ty) => {
        /// `x[image][pixel][channel] *= gate[image][channel]`, in place. One thread per element over
        /// a 1-D grid covering `batch * pixels * c` threads.
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            mut x: DisjointSlice<$e>,
            gate: &[$e],
            batch: u32,
            pixels: u32,
            c: u32,
            pix: u32,
            img: u32,
            gate_img: u32,
        ) {
            let i = thread::index_1d().get();
            let (c, pixels) = (c as usize, pixels as usize);
            if i >= batch as usize * pixels * c {
                return;
            }
            let (channel, rest) = (i % c, i / c);
            let (pixel, image) = (rest % pixels, rest / pixels);
            let wanted = <$e as $crate::common::Act>::load(gate[image * gate_img as usize + channel]);
            // SAFETY: the launcher checks `x` covers `batch` images of `pixels` pixels of `c`
            // channels at these strides; this thread owns element `at`.
            unsafe {
                let slot = x
                    .as_mut_ptr()
                    .add(image * img as usize + pixel * pix as usize + channel);
                *slot = <$e as $crate::common::Act>::store(
                    <$e as $crate::common::Act>::load(*slot) * wanted,
                );
            }
        }
    };
}
#[cfg(any(feature = "clip", feature = "ocr16"))]
pub(crate) use scale_entry;

/// Queues 16-byte `cp.async` copies of `rows` rows of `$width` halves into a staged tile of
/// row stride `$width + 8`: tile row `r` takes `src[(first + r) * pix ..]` when
/// `first + r < limit`, zeros otherwise. A macro because cuda-oxide types the shared pointer in
/// the shared address space, which a function parameter does not accept.
#[cfg(all(any(feature = "convmma", feature = "vit16"), feature = "tier-sm80"))]
macro_rules! stage_tile {
    ($width:expr, $dst:expr, $src:expr, $pix:expr, $first:expr, $rows:expr, $limit:expr) => {{
        let (width, dst, src, pix): (usize, *mut u16, *const u16, usize) =
            ($width, $dst, $src, $pix);
        let (first, rows, limit): (usize, usize, usize) = ($first, $rows, $limit);
        let threads = thread::blockDim_x() as usize;
        let mut chunk = thread::threadIdx_x() as usize;
        while chunk < rows * (width / 8) {
            let (r, part) = (chunk / (width / 8), chunk % (width / 8));
            let valid = first + r < limit;
            let source = if valid {
                src.add((first + r) * pix + part * 8)
            } else {
                src
            };
            cp_async_cg_zfill_16(
                dst.add(r * (width + 8) + part * 8).cast::<u32>(),
                source.cast::<u8>(),
                if valid { 16 } else { 0 },
            );
            chunk += threads;
        }
    }};
}
#[cfg(all(any(feature = "convmma", feature = "vit16"), feature = "tier-sm80"))]
pub(crate) use stage_tile;
