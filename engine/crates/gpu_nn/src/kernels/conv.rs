//! Launchers of the `conv` area: the FP32 dense, first-layer and depthwise convolutions.
//! Host references and emulations: [`crate::reference::conv`]; device code:
//! `engine/kernels/op-nn-kernels/src/conv.rs`.
//!
//! A convolution reads and writes *views* of NHWC buffers ([`Layout`]): the caller slices the
//! device buffer at the view's first channel and row, and the launcher checks that every element
//! the shape touches is inside the slice, because the kernels index unchecked. One thread per
//! output element, except the dense convolution (tiles of [`DENSE_PIXELS`] by [`DENSE_CHANNELS`]
//! outputs per block) and the first layer of a 3 x 3 kernel (a lane per channel, see
//! [`FIRST_STRIP`]); an empty batch launches nothing.

use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, DeviceRepr, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, check_len};

use super::launch::{elements, u32_of, unsupported};
use super::{NnKernels, NnRuntime};
use crate::shape::{Activation, ConvShape, Layout, MapShape, WindowMode, WindowShape};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "conv_nhwc_f32",
    "conv_first_u8_f32",
    "conv_dw_f32",
    "conv_maxblur_f32",
    "conv_window_f32",
    "conv_prelu_f32",
];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "conv_nhwc_f32",
        "src: &[f32], weight: &[f32], bias: &[f32], residual: &[f32], dst: DisjointSlice<f32>, \
         batch: u32, h: u32, width: u32, c_in: u32, wc: u32, oh: u32, ow: u32, oc: u32, k: u32, \
         stride: u32, pad: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32, \
         res_pix: u32, res_img: u32, act: u32, has_res: u32",
    ),
    (
        "conv_first_u8_f32",
        "src: &[u8], weight: &[f32], bias: &[f32], dst: DisjointSlice<f32>, batch: u32, h: u32, \
         width: u32, wc: u32, oh: u32, ow: u32, oc: u32, k: u32, stride: u32, pad: u32, \
         dst_pix: u32, dst_img: u32, act: u32, centred: u32",
    ),
    (
        "conv_dw_f32",
        "src: &[f32], weight: &[f32], bias: &[f32], residual: &[f32], dst: DisjointSlice<f32>, \
         batch: u32, h: u32, width: u32, wc: u32, oh: u32, ow: u32, c: u32, mult: u32, k: u32, \
         stride: u32, pad: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32, res_pix: u32, \
         res_img: u32, act: u32, has_res: u32",
    ),
    (
        "conv_maxblur_f32",
        "src: &[f32], weight: &[f32], dst: DisjointSlice<f32>, batch: u32, h: u32, width: u32, \
         c: u32, oh: u32, ow: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "conv_window_f32",
        "src: &[f32], dst: DisjointSlice<f32>, batch: u32, h: u32, width: u32, c: u32, kh: u32, \
         kw: u32, sy: u32, sx: u32, oh: u32, ow: u32, mode: u32, src_pix: u32, src_img: u32, \
         dst_pix: u32, dst_img: u32",
    ),
    (
        "conv_prelu_f32",
        "x: DisjointSlice<f32>, slope: &[f32], batch: u32, pixels: u32, c: u32, pix: u32, \
         img: u32",
    ),
];

/// A view of an FP32 NHWC buffer: the slice from the view's first element and its strides.
#[derive(Debug, Clone, Copy)]
pub struct Operand<'a> {
    /// Device elements from the view's first channel and row on.
    pub data: &'a CudaView<'a, f32>,
    /// Its strides.
    pub layout: Layout,
}

/// What a convolution reads beyond its shape.
#[derive(Debug, Clone, Copy)]
pub struct ConvArgs<'a> {
    /// The geometry.
    pub shape: ConvShape,
    /// The input view.
    pub src: Operand<'a>,
    /// Weights `[oc][ky][kx][wc]` (depthwise: `[ky * k + kx][wc]`).
    pub weight: &'a CudaView<'a, f32>,
    /// The weights' input-channel stride, at least the channel count.
    pub wc: usize,
    /// One bias per output channel.
    pub bias: &'a CudaView<'a, f32>,
    /// The activation after the bias.
    pub act: Activation,
    /// A residual added after the activation (before it with `Activation::ReluAfterResidual`).
    pub residual: Option<Operand<'a>>,
}

/// Elements a view must hold for `batch` images of `pixels` pixels and `channels` channels.
pub(super) fn view_len(layout: Layout, batch: usize, pixels: usize, channels: usize) -> usize {
    if batch == 0 || pixels == 0 || channels == 0 {
        return 0;
    }
    layout.at(batch - 1, pixels - 1, channels - 1) + 1
}

/// Fails unless `have` holds at least `need` elements.
pub(super) fn check_holds(context: &'static str, need: usize, have: usize) -> Result<(), Error> {
    if have < need {
        return Err(Error::BufferLength {
            context,
            expected: need,
            actual: have,
        });
    }
    Ok(())
}

/// Threads per block of the dense convolution (`conv::DENSE_THREADS` of the device crate;
/// `tests/kernel_abi.rs` keeps the two equal).
pub const DENSE_THREADS: u32 = 128;
/// Output pixels (over the whole batch) one block of the dense convolution covers (`conv::DENSE_PIXELS`).
pub const DENSE_PIXELS: usize = 64;
/// Output channels one block of the dense convolution covers (`conv::DENSE_CHANNELS`).
pub const DENSE_CHANNELS: usize = 32;

/// The launch shape of a dense convolution: a tile of [`DENSE_PIXELS`] output pixels by
/// [`DENSE_CHANNELS`] output channels per block, the pixel tiles on the x axis and the channel tiles
/// on the y axis.
fn dense_grid(
    context: &'static str,
    pixels: usize,
    channels: usize,
) -> Result<LaunchConfig, Error> {
    Ok(LaunchConfig {
        grid_dim: (
            u32_of(context, pixels.div_ceil(DENSE_PIXELS).max(1))?,
            u32_of(context, channels.div_ceil(DENSE_CHANNELS).max(1))?,
            1,
        ),
        block_dim: (DENSE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Threads per block of the first layer's 3 x 3 path: four warps (`first::STRIP_THREADS` of the
/// device crate; `tests/kernel_abi.rs` keeps the two equal).
pub const FIRST_STRIP_THREADS: u32 = 128;
/// Pixels one warp of that path takes in a row (`first::STRIP`).
pub const FIRST_STRIP: usize = 32;
/// Output channels one block of that path covers, one per lane (`first::CHANNELS`).
pub const FIRST_CHANNELS: usize = 32;
/// The kernel side served by the 3 x 3 path (`first`'s `g.k == 3`).
const FIRST_STRIP_KERNEL: usize = 3;

/// The launch shape of a first layer: for a 3 x 3 kernel one warp per [`FIRST_STRIP`] output pixels
/// of [`FIRST_CHANNELS`] channels (a lane per channel), four warps to a block, with the channel
/// groups on the y axis; for any other kernel one thread per output element.
fn first_u8_grid(
    context: &'static str,
    shape: &ConvShape,
    (oh, ow): (usize, usize),
) -> Result<LaunchConfig, Error> {
    if shape.k != FIRST_STRIP_KERNEL {
        return elements(context, shape.batch * oh * ow * shape.c_out);
    }
    let warps = (shape.batch * oh * ow).div_ceil(FIRST_STRIP);
    let blocks = warps.div_ceil(FIRST_STRIP_THREADS as usize / 32).max(1);
    Ok(LaunchConfig {
        grid_dim: (
            u32_of(context, blocks)?,
            u32_of(context, shape.c_out.div_ceil(FIRST_CHANNELS))?,
            1,
        ),
        block_dim: (FIRST_STRIP_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Refuses a padded input past the `i32` coordinates of the first-layer and dense kernels
/// (`first::coordinate` says why they are 32-bit).
fn check_reach(context: &'static str, shape: &ConvShape) -> Result<(), Error> {
    let reach = i32::MAX as usize;
    if shape.h.saturating_add(2 * shape.pad) > reach
        || shape.w.saturating_add(2 * shape.pad) > reach
    {
        return Err(unsupported(
            context,
            "the padded input is wider than the kernel's 32-bit coordinates",
        ));
    }
    Ok(())
}

/// Checks a first-layer launch (`conv_first_u8_f32`, `convmma_first_u8_f16`): 3 planes, and the
/// source, weights, bias and destination lengths (in that order) against the shape; the output size.
pub(super) fn check_first_u8(
    context: &'static str,
    (shape, wc): (&ConvShape, usize),
    [src, weight, bias, dst]: [usize; 4],
    dst_layout: Layout,
) -> Result<(usize, usize), Error> {
    let (oh, ow) = shape.out_size().map_err(|e| unsupported(context, e))?;
    if shape.c_in != 3 || wc < 3 {
        return Err(unsupported(
            context,
            "the first layer reads 3 planes with wc >= 3",
        ));
    }
    check_reach(context, shape)?;
    check_len(context, shape.batch * 3 * shape.h * shape.w, src)?;
    check_holds(context, shape.c_out * shape.k * shape.k * wc, weight)?;
    check_holds(context, shape.c_out, bias)?;
    check_holds(
        context,
        view_len(dst_layout, shape.batch, oh * ow, shape.c_out),
        dst,
    )?;
    Ok((oh, ow))
}

/// Launches a first-layer kernel (`conv_first_u8_f32` or `convmma_first_u8_f16`): the checks of
/// [`check_first_u8`], then the four slices and fourteen scalars both kernels share, over weights of
/// element type `W` and an output of element type `D`.
pub(super) fn launch_first_u8<W: DeviceRepr, D: DeviceRepr>(
    (function, context): (&CudaFunction, &'static str),
    stream: &CudaStream,
    shape: &ConvShape,
    src: &CudaView<'_, u8>,
    weights: (&CudaView<'_, W>, usize, &CudaView<'_, f32>),
    (act, centred): (Activation, bool),
    (dst, dst_layout): (&mut CudaViewMut<'_, D>, Layout),
) -> Result<(), Error> {
    let (weight, wc, bias) = weights;
    let (oh, ow) = check_first_u8(
        context,
        (shape, wc),
        [src.len(), weight.len(), bias.len(), dst.len()],
        dst_layout,
    )?;
    let scalars = [
        shape.batch,
        shape.h,
        shape.w,
        wc,
        oh,
        ow,
        shape.c_out,
        shape.k,
        shape.stride,
        shape.pad,
        dst_layout.pix,
        dst_layout.img,
        act.code() as usize,
        usize::from(centred),
    ];
    let words = scalars_of(context, &scalars)?;
    let grid = first_u8_grid(context, shape, (oh, ow))?;
    let lens = [
        src.len() as u64,
        weight.len() as u64,
        bias.len() as u64,
        dst.len() as u64,
    ];
    let mut launch = stream.launch_builder(function);
    launch
        .arg(src)
        .arg(&lens[0])
        .arg(weight)
        .arg(&lens[1])
        .arg(bias)
        .arg(&lens[2])
        .arg(&mut *dst)
        .arg(&lens[3]);
    for word in &words {
        launch.arg(word);
    }
    // SAFETY: the kernel is a first-layer entry of `ABI`: four slices (pointer, `u64` length) then
    // fourteen `u32` in the order of `scalars`. `src` is exactly `batch * 3 * h * w` bytes and the
    // other views were checked against the shape; the grid is the shape `first_u8_grid` names.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

/// The `conv` kernels, loaded for one device.
#[derive(Debug)]
pub struct Conv {
    dense: CudaFunction,
    first: CudaFunction,
    depthwise: CudaFunction,
    max_blur: CudaFunction,
    window: CudaFunction,
    prelu: CudaFunction,
}

impl Conv {
    /// Loads the `conv` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Conv)?;
        Ok(Self {
            dense: kernels.function("conv_nhwc_f32")?,
            first: kernels.function("conv_first_u8_f32")?,
            depthwise: kernels.function("conv_dw_f32")?,
            max_blur: kernels.function("conv_maxblur_f32")?,
            window: kernels.function("conv_window_f32")?,
            prelu: kernels.function("conv_prelu_f32")?,
        })
    }

    /// A dense convolution: `dst = act(conv(src) + bias) + residual`, written through `dst_layout`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a degenerate shape or a weight stride below the channel count;
    /// [`Error::BufferLength`] when a view or the weights do not cover what the shape touches;
    /// a launch error.
    pub fn conv(
        &self,
        stream: &CudaStream,
        args: &ConvArgs<'_>,
        dst: &mut CudaViewMut<'_, f32>,
        dst_layout: Layout,
    ) -> Result<(), Error> {
        let context = "conv";
        let s = &args.shape;
        if args.wc < s.c_in {
            return Err(unsupported(
                context,
                "the weight channel stride is below c_in",
            ));
        }
        check_reach(context, s)?;
        let views = checked_views(
            context,
            args,
            (dst, dst_layout),
            s.c_out * s.k * s.k * args.wc,
        )?;
        let (oh, ow) = views.out;
        let head = [
            s.batch, s.h, s.w, s.c_in, args.wc, oh, ow, s.c_out, s.k, s.stride, s.pad,
        ];
        let words = scalars_of(
            context,
            &[&head[..], &views.tail(args, dst_layout)].concat(),
        )?;
        let grid = dense_grid(context, s.batch * oh * ow, s.c_out)?;
        launch_epilogue(&self.dense, stream, (args, views.res), (dst, grid), &words)
    }

    /// The first layer from planar NCHW `uint8` pixels: each value divided by 255 (with `centred`,
    /// `(v - 127.5) / 255`), then `dst = act(conv + bias)`; `src` holds `batch * 3 * h * w` bytes.
    ///
    /// # Errors
    ///
    /// As [`Self::conv`]; `shape.c_in` must be 3.
    pub fn conv_first_u8(
        &self,
        stream: &CudaStream,
        shape: &ConvShape,
        src: &CudaView<'_, u8>,
        weights: (&CudaView<'_, f32>, usize, &CudaView<'_, f32>),
        (act, centred): (Activation, bool),
        dst: (&mut CudaViewMut<'_, f32>, Layout),
    ) -> Result<(), Error> {
        launch_first_u8(
            (&self.first, "conv_first_u8"),
            stream,
            shape,
            src,
            weights,
            (act, centred),
            dst,
        )
    }

    /// A depthwise convolution, weights `[k * k][wc]` over the output channels: output channel `o`
    /// reads input channel `o / (c_out / c_in)`, so `shape.c_out` is a whole multiple of
    /// `shape.c_in` (equal counts for the plain form, twice for a stage that doubles its width).
    ///
    /// # Errors
    ///
    /// As [`Self::conv`]; `c_out` must be a whole multiple of `c_in`.
    pub fn conv_dw(
        &self,
        stream: &CudaStream,
        args: &ConvArgs<'_>,
        dst: &mut CudaViewMut<'_, f32>,
        dst_layout: Layout,
    ) -> Result<(), Error> {
        let context = "conv_dw";
        let s = &args.shape;
        if s.c_in == 0 || !s.c_out.is_multiple_of(s.c_in) {
            return Err(unsupported(
                context,
                "a depthwise convolution's output channels are a multiple of its input channels",
            ));
        }
        if args.wc < s.c_out {
            return Err(unsupported(
                context,
                "the weight channel stride is below the channels",
            ));
        }
        let views = checked_views(context, args, (dst, dst_layout), s.k * s.k * args.wc)?;
        let (oh, ow) = views.out;
        let head = [
            s.batch,
            s.h,
            s.w,
            args.wc,
            oh,
            ow,
            s.c_out,
            s.c_out / s.c_in,
            s.k,
            s.stride,
            s.pad,
        ];
        let words = scalars_of(
            context,
            &[&head[..], &views.tail(args, dst_layout)].concat(),
        )?;
        let grid = elements(context, s.batch * oh * ow * s.c_out)?;
        launch_epilogue(
            &self.depthwise,
            stream,
            (args, views.res),
            (dst, grid),
            &words,
        )
    }

    /// `PReLU` in place: every negative value of `x` times its channel's slope (`slope` holds the
    /// map's `c` slopes).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map; [`Error::BufferLength`] when the view or the slopes
    /// do not cover the shape; a launch error.
    pub fn prelu(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        x: (&mut CudaViewMut<'_, f32>, Layout),
        slope: &CudaView<'_, f32>,
    ) -> Result<(), Error> {
        let context = "prelu";
        let MapShape { batch, h, w, c } = *shape;
        let pixels = h * w;
        if batch == 0 || pixels == 0 || c == 0 {
            return Err(unsupported(context, "empty shape"));
        }
        let (x, layout) = x;
        check_holds(context, view_len(layout, batch, pixels, c), x.len())?;
        check_holds(context, c, slope.len())?;
        let words = scalars_of(context, &[batch, pixels, c, layout.pix, layout.img])?;
        let grid = elements(context, batch * pixels * c)?;
        let lens = [x.len() as u64, slope.len() as u64];
        let mut launch = stream.launch_builder(&self.prelu);
        launch.arg(&mut *x).arg(&lens[0]).arg(slope).arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `conv_prelu_f32` of `ABI`: two slices (pointer, `u64` length) then
        // five `u32` in the order of `words`; the view and the slopes were checked against the
        // shape; one thread per element, each touching only its own.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The max-blur pool of `shape`'s map: a 2 x 2 max pool and a depthwise 3 x 3 blur at stride 2
    /// with `weight` `[9][c]`, both padded at the end, written through `dst_layout`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map or one under two pixels a side;
    /// [`Error::BufferLength`] when a view or the weights do not cover what the shape touches; a
    /// launch error.
    pub fn max_blur(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        weight: &CudaView<'_, f32>,
        (dst, dst_layout): (&mut CudaViewMut<'_, f32>, Layout),
    ) -> Result<(), Error> {
        launch_max_blur(
            (&self.max_blur, "max_blur"),
            stream,
            shape,
            (src.data, src.layout),
            weight,
            (dst, dst_layout),
        )
    }
}

/// Launches a max-blur kernel (`conv_maxblur_f32` or `convmma_maxblur_f16`): the checks, then the
/// three slices and ten scalars both share, over activations of element type `E`.
pub(super) fn launch_max_blur<E: DeviceRepr>(
    (function, context): (&CudaFunction, &'static str),
    stream: &CudaStream,
    shape: &MapShape,
    (src, src_layout): (&CudaView<'_, E>, Layout),
    weight: &CudaView<'_, f32>,
    (dst, dst_layout): (&mut CudaViewMut<'_, E>, Layout),
) -> Result<(), Error> {
    let (oh, ow) = shape.max_blur_size().map_err(|e| unsupported(context, e))?;
    let MapShape { batch, h, w, c } = *shape;
    check_holds(context, view_len(src_layout, batch, h * w, c), src.len())?;
    check_holds(context, 9 * c, weight.len())?;
    check_holds(context, view_len(dst_layout, batch, oh * ow, c), dst.len())?;
    let words = scalars_of(
        context,
        &[
            batch,
            h,
            w,
            c,
            oh,
            ow,
            src_layout.pix,
            src_layout.img,
            dst_layout.pix,
            dst_layout.img,
        ],
    )?;
    let grid = elements(context, batch * oh * ow * c)?;
    let lens = [src.len() as u64, weight.len() as u64, dst.len() as u64];
    let mut launch = stream.launch_builder(function);
    launch
        .arg(src)
        .arg(&lens[0])
        .arg(weight)
        .arg(&lens[1])
        .arg(&mut *dst)
        .arg(&lens[2]);
    for word in &words {
        launch.arg(word);
    }
    // SAFETY: the kernel is `conv_maxblur_f32` or `convmma_maxblur_f16` of `ABI`: three slices
    // (pointer, `u64` length) then ten `u32` in the order of `words`; the source, the weights
    // (`9 * c`) and the destination were checked against the shape; one thread per output element,
    // each writing only its own.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

impl Conv {
    /// The window pool of `shape`'s map (`conv_window_f32`): the largest value or the mean of each
    /// window, written through `dst_layout`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a degenerate shape; [`Error::BufferLength`] when a view does not
    /// cover what the shape touches; a launch error.
    pub fn window(
        &self,
        stream: &CudaStream,
        (shape, mode): (&WindowShape, WindowMode),
        src: Operand<'_>,
        (dst, dst_layout): (&mut CudaViewMut<'_, f32>, Layout),
    ) -> Result<(), Error> {
        launch_window(
            (&self.window, "window"),
            stream,
            (shape, mode),
            (src.data, src.layout),
            (dst, dst_layout),
        )
    }
}

/// Launches a window-pool kernel (`conv_window_f32` or `ocr16_window_f16`): the checks, then the two
/// slices and fifteen scalars both share, over activations of element type `E`.
pub(super) fn launch_window<E: DeviceRepr>(
    (function, context): (&CudaFunction, &'static str),
    stream: &CudaStream,
    (shape, mode): (&WindowShape, WindowMode),
    (src, src_layout): (&CudaView<'_, E>, Layout),
    (dst, dst_layout): (&mut CudaViewMut<'_, E>, Layout),
) -> Result<(), Error> {
    let (oh, ow) = shape.out_size().map_err(|e| unsupported(context, e))?;
    let WindowShape { batch, h, w, c, .. } = *shape;
    check_holds(context, view_len(src_layout, batch, h * w, c), src.len())?;
    check_holds(context, view_len(dst_layout, batch, oh * ow, c), dst.len())?;
    let words = scalars_of(
        context,
        &[
            batch,
            h,
            w,
            c,
            shape.window.0,
            shape.window.1,
            shape.stride.0,
            shape.stride.1,
            oh,
            ow,
            mode.code() as usize,
            src_layout.pix,
            src_layout.img,
            dst_layout.pix,
            dst_layout.img,
        ],
    )?;
    let grid = elements(context, batch * oh * ow * c)?;
    let lens = [src.len() as u64, dst.len() as u64];
    let mut launch = stream.launch_builder(function);
    launch.arg(src).arg(&lens[0]).arg(&mut *dst).arg(&lens[1]);
    for word in &words {
        launch.arg(word);
    }
    // SAFETY: the kernel is `conv_window_f32` or `ocr16_window_f16` of `ABI`: two slices (pointer,
    // `u64` length) then fifteen `u32` in the order of `words`; the source and the destination were
    // checked against the shape; one thread per output element, each writing only its own; every
    // window has a position inside the map (`out_size` keeps the end padding below the window).
    unsafe { launch.launch(grid) }?;
    Ok(())
}

/// What the checks of a convolution with an epilogue found.
struct Views<'a> {
    /// The output height and width.
    out: (usize, usize),
    /// The residual operand to push (a stand-in, never read, when there is none).
    res: Operand<'a>,
    /// The kernel's `has_res` flag.
    has_res: usize,
}

impl Views<'_> {
    /// The scalars every epilogue kernel ends with: the strides of the source, destination and
    /// residual, the activation and the residual flag.
    fn tail(&self, args: &ConvArgs<'_>, dst: Layout) -> [usize; 8] {
        [
            args.src.layout.pix,
            args.src.layout.img,
            dst.pix,
            dst.img,
            self.res.layout.pix,
            self.res.layout.img,
            args.act.code() as usize,
            self.has_res,
        ]
    }
}

/// The checks every convolution with an epilogue shares: the shape, the weights (`weight_len`
/// elements), the bias and the three views.
fn checked_views<'a>(
    context: &'static str,
    args: &ConvArgs<'a>,
    (dst, dst_layout): (&CudaViewMut<'_, f32>, Layout),
    weight_len: usize,
) -> Result<Views<'a>, Error> {
    let s = &args.shape;
    let (oh, ow) = s.out_size().map_err(|e| unsupported(context, e))?;
    let src_len = view_len(args.src.layout, s.batch, s.h * s.w, s.c_in);
    check_holds(context, src_len, args.src.data.len())?;
    check_holds(context, weight_len, args.weight.len())?;
    check_holds(context, s.c_out, args.bias.len())?;
    check_holds(
        context,
        view_len(dst_layout, s.batch, oh * ow, s.c_out),
        dst.len(),
    )?;
    let (res, has_res) = residual_of(context, args, (oh, ow))?;
    Ok(Views {
        out: (oh, ow),
        res,
        has_res,
    })
}

/// Queues `function` (`conv_nhwc_f32` or `conv_dw_f32`: five slices then the scalars `words`)
/// over `grid`.
fn launch_epilogue(
    function: &CudaFunction,
    stream: &CudaStream,
    (args, res): (&ConvArgs<'_>, Operand<'_>),
    (dst, grid): (&mut CudaViewMut<'_, f32>, LaunchConfig),
    words: &[u32],
) -> Result<(), Error> {
    let lens = [
        args.src.data.len() as u64,
        args.weight.len() as u64,
        args.bias.len() as u64,
        res.data.len() as u64,
        dst.len() as u64,
    ];
    let mut launch = stream.launch_builder(function);
    launch
        .arg(args.src.data)
        .arg(&lens[0])
        .arg(args.weight)
        .arg(&lens[1])
        .arg(args.bias)
        .arg(&lens[2])
        .arg(res.data)
        .arg(&lens[3])
        .arg(&mut *dst)
        .arg(&lens[4]);
    for word in words {
        launch.arg(word);
    }
    // SAFETY: the kernels are `conv_nhwc_f32` and `conv_dw_f32` of `ABI`: five slices, each a
    // pointer then a `u64` length (pushed above), then the `u32` scalars in the order of their
    // signature, which the callers build. The callers' checks make every source, weight, bias,
    // residual and destination element a thread computes lie inside its slice; each output
    // element is written by one thread only.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

/// The residual operand to push (the bias view stands in, never read, when there is none) and the
/// kernel's `has_res` flag; a residual must cover the output.
fn residual_of<'a>(
    context: &'static str,
    args: &ConvArgs<'a>,
    (oh, ow): (usize, usize),
) -> Result<(Operand<'a>, usize), Error> {
    match args.residual {
        Some(r) => {
            let s = &args.shape;
            check_holds(
                context,
                view_len(r.layout, s.batch, oh * ow, s.c_out),
                r.data.len(),
            )?;
            Ok((r, 1))
        }
        None => Ok((
            Operand {
                data: args.bias,
                layout: Layout { pix: 0, img: 0 },
            },
            0,
        )),
    }
}

/// `scalars` as 32-bit launch arguments.
pub(super) fn scalars_of(context: &'static str, scalars: &[usize]) -> Result<Vec<u32>, Error> {
    scalars.iter().map(|v| u32_of(context, *v)).collect()
}
