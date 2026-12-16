//! Launchers of the FP16 layers of the `convmma` area (card P2.3, the FP16 lowering): the first
//! layer from `uint8` pixels, the depthwise convolution, the 5x5 max pool, the upsample by 2 and
//! the two casts between an FP16 view and the FP32 island of the heads. Host emulations:
//! [`crate::reference::convmma`]; device code:
//! `engine/kernels/op-nn-kernels/src/convmma/layers.rs`.
//!
//! These kernels use no `mma` and no `cp.async`, so [`Layers::load`] serves a card of any
//! supported tier. As everywhere, a launcher checks every view against the shape because the
//! kernels index unchecked.

use cudakit::Error;
use cudakit::cudarc::driver::{CudaFunction, CudaStream, CudaView, CudaViewMut, PushKernelArg};

use super::conv::{check_holds, launch_first_u8, launch_max_blur, scalars_of, view_len};
use super::convmma::Operand;
use super::launch::{elements, unsupported};
use super::{NnKernels, NnRuntime};
use crate::shape::{Activation, ConvShape, Layout, MapShape, POOL5_PAD};

/// The entry points of this file; the area's list in [`super::convmma::ENTRIES`] holds them too.
#[cfg(any(test, feature = "test-support"))]
pub const LAYER_ENTRIES: &[&str] = &[
    "convmma_first_u8_f16",
    "convmma_dw_f16",
    "convmma_maxpool5_f16",
    "convmma_upsample2_f16",
    "convmma_maxblur_f16",
    "convmma_prelu_f16",
    "convmma_dwpair_f16",
    "convmma_cast_f16_f32",
    "convmma_cast_f32_f16",
];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "convmma_first_u8_f16",
        "src: &[u8], weight: &[u16], bias: &[f32], dst: DisjointSlice<u16>, batch: u32, h: u32, \
         width: u32, wc: u32, oh: u32, ow: u32, oc: u32, k: u32, stride: u32, pad: u32, \
         dst_pix: u32, dst_img: u32, act: u32, centred: u32",
    ),
    (
        "convmma_dw_f16",
        "src: &[u16], weight: &[f32], bias: &[f32], residual: &[u16], dst: DisjointSlice<u16>, \
         batch: u32, h: u32, width: u32, wc: u32, oh: u32, ow: u32, c: u32, mult: u32, k: u32, \
         stride: u32, pad: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32, \
         res_pix: u32, res_img: u32, act: u32, has_res: u32",
    ),
    (
        "convmma_maxpool5_f16",
        "src: &[u16], dst: DisjointSlice<u16>, batch: u32, h: u32, width: u32, c: u32, \
         src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "convmma_upsample2_f16",
        "src: &[u16], dst: DisjointSlice<u16>, batch: u32, h: u32, width: u32, c: u32, \
         src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "convmma_maxblur_f16",
        "src: &[u16], weight: &[f32], dst: DisjointSlice<u16>, batch: u32, h: u32, width: u32, \
         c: u32, oh: u32, ow: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "convmma_prelu_f16",
        "x: DisjointSlice<u16>, slope: &[f32], batch: u32, pixels: u32, c: u32, pix: u32, img: u32",
    ),
    (
        "convmma_dwpair_f16",
        "src: &[u16], w1: &[f32], b1: &[f32], w2: &[f32], b2: &[f32], dst: DisjointSlice<u16>, \
         batch: u32, pixels: u32, c: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32, \
         act1: u32, act2: u32",
    ),
    (
        "convmma_cast_f16_f32",
        "src: &[u16], dst: DisjointSlice<f32>, flag: DisjointSlice<u32>, batch: u32, pixels: u32, \
         c: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "convmma_cast_f32_f16",
        "src: &[f32], dst: DisjointSlice<u16>, flag: DisjointSlice<u32>, batch: u32, pixels: u32, \
         c: u32, src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
];

/// A depthwise convolution of an FP16 view: FP32 weights `[k * k][wc]` over the output channels.
#[derive(Debug, Clone, Copy)]
pub struct DwArgs<'a> {
    /// The geometry (`c_out` a whole multiple of `c_in`).
    pub shape: ConvShape,
    /// The input view.
    pub src: Operand<'a>,
    /// FP32 weights.
    pub weight: &'a CudaView<'a, f32>,
    /// The weights' channel stride, at least `c_out`.
    pub wc: usize,
    /// One FP32 bias per output channel.
    pub bias: &'a CudaView<'a, f32>,
    /// The activation after the bias.
    pub act: Activation,
    /// A residual added after the activation.
    pub residual: Option<Operand<'a>>,
}

/// One pointwise depthwise convolution of a [`DwPairArgs`]: a weight and a bias per channel.
#[derive(Debug, Clone, Copy)]
pub struct Pointwise<'a> {
    /// One FP32 weight per channel.
    pub weight: &'a CudaView<'a, f32>,
    /// One FP32 bias per channel.
    pub bias: &'a CudaView<'a, f32>,
    /// The activation after the bias.
    pub act: Activation,
}

/// Two pointwise depthwise convolutions in a row over an FP16 map, the first one's FP16 result the
/// second one's input.
#[derive(Debug, Clone, Copy)]
pub struct DwPairArgs<'a> {
    /// The map: `batch` images of `h * w` pixels of `c` channels.
    pub shape: MapShape,
    /// The input view.
    pub src: Operand<'a>,
    /// The first convolution.
    pub first: Pointwise<'a>,
    /// The second convolution.
    pub second: Pointwise<'a>,
}

/// The FP16 layer kernels, loaded for one device.
#[derive(Debug)]
pub struct Layers {
    first: CudaFunction,
    depthwise: CudaFunction,
    maxpool: CudaFunction,
    upsample: CudaFunction,
    max_blur: CudaFunction,
    prelu: CudaFunction,
    dwpair: CudaFunction,
    to_f32: CudaFunction,
    to_f16: CudaFunction,
}

/// One launch's checked scalars as words.
fn words(context: &'static str, scalars: &[usize]) -> Result<Vec<u32>, Error> {
    scalars_of(context, scalars)
}

fn map_op(
    function: &CudaFunction,
    (context, out_scale): (&'static str, usize),
    stream: &CudaStream,
    shape: &MapShape,
    src: Operand<'_>,
    (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
) -> Result<(), Error> {
    let MapShape { batch, h, w, c } = *shape;
    shape
        .check_reach(POOL5_PAD)
        .map_err(|e| unsupported(context, e))?;
    check_holds(
        context,
        view_len(src.layout, batch, h * w, c),
        src.data.len(),
    )?;
    check_holds(
        context,
        view_len(dst_layout, batch, out_scale * out_scale * h * w, c),
        dst.len(),
    )?;
    let v = words(
        context,
        &[
            batch,
            h,
            w,
            c,
            src.layout.pix,
            src.layout.img,
            dst_layout.pix,
            dst_layout.img,
        ],
    )?;
    let grid = elements(context, batch * out_scale * out_scale * h * w * c)?;
    let lens = [src.data.len() as u64, dst.len() as u64];
    let mut launch = stream.launch_builder(function);
    launch
        .arg(src.data)
        .arg(&lens[0])
        .arg(&mut *dst)
        .arg(&lens[1]);
    for word in &v {
        launch.arg(word);
    }
    // SAFETY: the kernel is `convmma_maxpool5_f16` or `convmma_upsample2_f16` of `ABI`: two
    // slices then eight `u32`; both views were checked against the shape; one thread per
    // output element.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

impl Layers {
    /// Loads the `convmma` area's layer kernels; any tier serves them.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Convmma)?;
        Ok(Self {
            first: kernels.function("convmma_first_u8_f16")?,
            depthwise: kernels.function("convmma_dw_f16")?,
            maxpool: kernels.function("convmma_maxpool5_f16")?,
            upsample: kernels.function("convmma_upsample2_f16")?,
            max_blur: kernels.function("convmma_maxblur_f16")?,
            prelu: kernels.function("convmma_prelu_f16")?,
            dwpair: kernels.function("convmma_dwpair_f16")?,
            to_f32: kernels.function("convmma_cast_f16_f32")?,
            to_f16: kernels.function("convmma_cast_f32_f16")?,
        })
    }

    /// The first layer from planar NCHW `uint8` pixels: `dst = act(conv(src / 255) + bias)` (with
    /// `centred`, over `(src - 127.5) / 255`), FP16 weights `[oc][ky][kx][wc]` over 3 channels, FP32 bias; `src` holds `batch * 3 * h * w` bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a shape that is not 3 input channels; [`Error::BufferLength`]
    /// when a view or the weights do not cover what the shape touches; a launch error.
    pub fn first_u8(
        &self,
        stream: &CudaStream,
        shape: &ConvShape,
        src: &CudaView<'_, u8>,
        weights: (&CudaView<'_, u16>, usize, &CudaView<'_, f32>),
        act: (Activation, bool),
        (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        launch_first_u8(
            (&self.first, "convmma_first_u8"),
            stream,
            shape,
            src,
            weights,
            act,
            (dst, dst_layout),
        )
    }

    /// A depthwise convolution (see [`DwArgs`]), written through `dst_layout`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a channel count that is not a multiple or a weight stride below
    /// the channels; [`Error::BufferLength`] for a short view; a launch error.
    pub fn depthwise(
        &self,
        stream: &CudaStream,
        args: &DwArgs<'_>,
        (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "convmma_dw";
        let s = &args.shape;
        let (oh, ow) = s.out_size().map_err(|e| unsupported(context, e))?;
        if s.c_in == 0 || !s.c_out.is_multiple_of(s.c_in) || args.wc < s.c_out {
            return Err(unsupported(
                context,
                "output channels must be a multiple of the input's and the weight stride cover them",
            ));
        }
        check_holds(
            context,
            view_len(args.src.layout, s.batch, s.h * s.w, s.c_in),
            args.src.data.len(),
        )?;
        check_holds(context, s.k * s.k * args.wc, args.weight.len())?;
        check_holds(context, s.c_out, args.bias.len())?;
        check_holds(
            context,
            view_len(dst_layout, s.batch, oh * ow, s.c_out),
            dst.len(),
        )?;
        let (res, has_res) = match args.residual {
            Some(r) => {
                check_holds(
                    context,
                    view_len(r.layout, s.batch, oh * ow, s.c_out),
                    r.data.len(),
                )?;
                (r, 1usize)
            }
            None => (args.src, 0),
        };
        let w = words(
            context,
            &[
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
                args.src.layout.pix,
                args.src.layout.img,
                dst_layout.pix,
                dst_layout.img,
                res.layout.pix,
                res.layout.img,
                args.act.code() as usize,
                has_res,
            ],
        )?;
        let grid = elements(context, s.batch * oh * ow * s.c_out)?;
        let lens = [
            args.src.data.len() as u64,
            args.weight.len() as u64,
            args.bias.len() as u64,
            res.data.len() as u64,
            dst.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.depthwise);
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
        for word in &w {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_dw_f16` of `ABI`: five slices then nineteen `u32` in the
        // order above; the checks put every element a thread reads or writes inside its slice.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Two pointwise depthwise convolutions in one launch (see [`DwPairArgs`]), written through
    /// `dst_layout`, which may be the input's own view.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map; [`Error::BufferLength`] for a short view or weights;
    /// a launch error.
    pub fn dw_pair(
        &self,
        stream: &CudaStream,
        args: &DwPairArgs<'_>,
        (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "convmma_dwpair";
        let MapShape { batch, h, w, c } = args.shape;
        let pixels = h * w;
        if batch == 0 || pixels == 0 || c == 0 {
            return Err(unsupported(context, "empty map"));
        }
        let src = args.src;
        check_holds(
            context,
            view_len(src.layout, batch, pixels, c),
            src.data.len(),
        )?;
        check_holds(context, view_len(dst_layout, batch, pixels, c), dst.len())?;
        for stage in [args.first, args.second] {
            check_holds(context, c, stage.weight.len())?;
            check_holds(context, c, stage.bias.len())?;
        }
        let v = words(
            context,
            &[
                batch,
                pixels,
                c,
                src.layout.pix,
                src.layout.img,
                dst_layout.pix,
                dst_layout.img,
                args.first.act.code() as usize,
                args.second.act.code() as usize,
            ],
        )?;
        let grid = elements(context, batch * pixels * c)?;
        let lens = [
            src.data.len() as u64,
            args.first.weight.len() as u64,
            args.first.bias.len() as u64,
            args.second.weight.len() as u64,
            args.second.bias.len() as u64,
            dst.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.dwpair);
        launch
            .arg(src.data)
            .arg(&lens[0])
            .arg(args.first.weight)
            .arg(&lens[1])
            .arg(args.first.bias)
            .arg(&lens[2])
            .arg(args.second.weight)
            .arg(&lens[3])
            .arg(args.second.bias)
            .arg(&lens[4])
            .arg(&mut *dst)
            .arg(&lens[5]);
        for word in &v {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_dwpair_f16` of `ABI`: six slices (pointer, `u64` length) then
        // nine `u32` in the order of `v`; the views and weights were checked against the shape; one
        // thread per element, reading its own element before it writes it.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The 5x5 max pool of an FP16 view into a view of the same size.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for a short view; a launch error.
    pub fn maxpool5(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        dst: (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        map_op(
            &self.maxpool,
            ("convmma_maxpool5", 1),
            stream,
            shape,
            src,
            dst,
        )
    }

    /// The nearest upsample by 2 of an FP16 view (`shape` is the input's) into a view twice its size.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for a short view; a launch error.
    pub fn upsample2(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        dst: (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        map_op(
            &self.upsample,
            ("convmma_upsample2", 2),
            stream,
            shape,
            src,
            dst,
        )
    }

    /// The max-blur pool of an FP16 view: a 2 x 2 max pool and a depthwise 3 x 3 blur at stride 2 with
    /// FP32 `weight` `[9][c]`, both padded at the end, written through `dst_layout`.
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
        dst: (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        launch_max_blur(
            (&self.max_blur, "convmma_maxblur"),
            stream,
            shape,
            (src.data, src.layout),
            weight,
            dst,
        )
    }

    /// The per-channel `PReLU` in place on an FP16 view with FP32 `slope` (one per channel).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map; [`Error::BufferLength`] when the view or the slopes
    /// do not cover the shape; a launch error.
    pub fn prelu(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        x: (&mut CudaViewMut<'_, u16>, Layout),
        slope: &CudaView<'_, f32>,
    ) -> Result<(), Error> {
        let context = "convmma_prelu";
        let MapShape { batch, h, w, c } = *shape;
        let pixels = h * w;
        if batch == 0 || pixels == 0 || c == 0 {
            return Err(unsupported(context, "empty shape"));
        }
        let (x, layout) = x;
        check_holds(context, view_len(layout, batch, pixels, c), x.len())?;
        check_holds(context, c, slope.len())?;
        let v = words(context, &[batch, pixels, c, layout.pix, layout.img])?;
        let grid = elements(context, batch * pixels * c)?;
        let lens = [x.len() as u64, slope.len() as u64];
        let mut launch = stream.launch_builder(&self.prelu);
        launch.arg(&mut *x).arg(&lens[0]).arg(slope).arg(&lens[1]);
        for word in &v {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_prelu_f16` of `ABI`: two slices then five `u32`; the view
        // and the slopes were checked against the shape; one thread per element, each touching only
        // its own.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// FP16 view to FP32 view; `flag[0]` is set to 1 when an element is not finite. The caller
    /// zeroes `flag` before the pass and reads it after: nonzero means the batch overflowed FP16.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for a short view or a `flag` without one word; a launch error.
    pub fn cast_to_f32(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        (dst, dst_layout): (&mut CudaViewMut<'_, f32>, Layout),
        flag: &mut CudaViewMut<'_, u32>,
    ) -> Result<(), Error> {
        let context = "convmma_cast_f16_f32";
        let MapShape { batch, h, w, c } = *shape;
        check_holds(
            context,
            view_len(src.layout, batch, h * w, c),
            src.data.len(),
        )?;
        check_holds(context, view_len(dst_layout, batch, h * w, c), dst.len())?;
        check_holds(context, 1, flag.len())?;
        let v = words(
            context,
            &[
                batch,
                h * w,
                c,
                src.layout.pix,
                src.layout.img,
                dst_layout.pix,
                dst_layout.img,
            ],
        )?;
        let grid = elements(context, batch * h * w * c)?;
        let lens = [src.data.len() as u64, dst.len() as u64, flag.len() as u64];
        let mut launch = stream.launch_builder(&self.to_f32);
        launch
            .arg(src.data)
            .arg(&lens[0])
            .arg(&mut *dst)
            .arg(&lens[1])
            .arg(&mut *flag)
            .arg(&lens[2]);
        for word in &v {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_cast_f16_f32` of `ABI`: three slices then seven `u32`;
        // the views and the flag word were checked; one thread per element.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// FP32 view to FP16 view; `flag[0]` is set to 1 when an element does not fit FP16.
    ///
    /// # Errors
    ///
    /// As [`Self::cast_to_f32`].
    pub fn cast_to_f16(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: (&CudaView<'_, f32>, Layout),
        (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
        flag: &mut CudaViewMut<'_, u32>,
    ) -> Result<(), Error> {
        let context = "convmma_cast_f32_f16";
        let MapShape { batch, h, w, c } = *shape;
        let (src, src_layout) = src;
        check_holds(context, view_len(src_layout, batch, h * w, c), src.len())?;
        check_holds(context, view_len(dst_layout, batch, h * w, c), dst.len())?;
        check_holds(context, 1, flag.len())?;
        let v = words(
            context,
            &[
                batch,
                h * w,
                c,
                src_layout.pix,
                src_layout.img,
                dst_layout.pix,
                dst_layout.img,
            ],
        )?;
        let grid = elements(context, batch * h * w * c)?;
        let lens = [src.len() as u64, dst.len() as u64, flag.len() as u64];
        let mut launch = stream.launch_builder(&self.to_f16);
        launch
            .arg(src)
            .arg(&lens[0])
            .arg(&mut *dst)
            .arg(&lens[1])
            .arg(&mut *flag)
            .arg(&lens[2]);
        for word in &v {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_cast_f32_f16` of `ABI`: three slices then seven `u32`;
        // the views and the flag word were checked; one thread per element.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
