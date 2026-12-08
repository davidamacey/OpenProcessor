//! Launchers of the `elementwise` area: epilogues, layout and im2col. Host references:
//! [`crate::reference::elementwise`] and [`crate::reference::emulate`]; device code:
//! `engine/kernels/op-nn-kernels/src/elementwise/`.
//!
//! Every method queues one launch on `stream` after checking each buffer against the shape,
//! because the kernels index unchecked beyond Rust's own slice bounds. A tensor is `u16` (FP16
//! bits) or `f32` ([`Element`]); an empty tensor launches nothing.

use cudakit::cudarc::driver::{CudaFunction, CudaStream, CudaView, CudaViewMut, PushKernelArg};
use cudakit::{Error, check_len, element_count};

use super::launch::{ByPrecision, Element, elements, u32_of, unsupported};
use super::{NnKernels, NnRuntime};
use crate::shape::Im2colShape;

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "elementwise_relu_f16",
    "elementwise_relu_f32",
    "elementwise_silu_f16",
    "elementwise_silu_f32",
    "elementwise_prelu_f16",
    "elementwise_prelu_f32",
    "elementwise_bias_f16",
    "elementwise_bias_f32",
    "elementwise_residual_f16",
    "elementwise_residual_f32",
    "elementwise_nchw_to_nhwc_f16",
    "elementwise_nchw_to_nhwc_f32",
    "elementwise_nhwc_to_nchw_f16",
    "elementwise_nhwc_to_nchw_f32",
    "elementwise_im2col_f16",
    "elementwise_im2col_f32",
];

/// Each kernel's parameter list in the device source, with `{T}` for the element type: what the
/// launches below push (a slice parameter is a pointer then a `u64` length). `tests/kernel_abi.rs`
/// compares it with the source.
pub const ABI: &[(&str, &str)] = &[
    ("elementwise_relu", "x: DisjointSlice<{T}>"),
    ("elementwise_silu", "x: DisjointSlice<{T}>"),
    (
        "elementwise_prelu",
        "x: DisjointSlice<{T}>, slope: &[{T}], plane: u32, channels: u32",
    ),
    (
        "elementwise_bias",
        "x: DisjointSlice<{T}>, bias_values: &[{T}], plane: u32, channels: u32",
    ),
    ("elementwise_residual", "x: DisjointSlice<{T}>, r: &[{T}]"),
    (
        "elementwise_nchw_to_nhwc",
        "src: &[{T}], dst: DisjointSlice<{T}>, c: u32, h: u32, w: u32",
    ),
    (
        "elementwise_nhwc_to_nchw",
        "src: &[{T}], dst: DisjointSlice<{T}>, c: u32, h: u32, w: u32",
    ),
    (
        "elementwise_im2col",
        "src: &[{T}], dst: DisjointSlice<{T}>, h: u32, w: u32, c: u32, kh: u32, kw: u32, \
         stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32, dilation_h: u32, dilation_w: u32, \
         oh: u32, ow: u32",
    ),
];

/// How a per-channel parameter (`PReLU` slope, bias) lines up with a tensor: element `i` belongs to
/// channel `(i / plane) % channels`. `plane` is `H * W` for NCHW and 1 for NHWC or a matrix whose
/// columns are the channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelLayout {
    /// Elements of one channel's plane inside an image.
    pub plane: usize,
    /// Channels; the length of the per-channel parameter.
    pub channels: usize,
}

impl ChannelLayout {
    /// Checks the layout against a tensor of `len` elements and a parameter of `param_len`.
    fn check(self, context: &'static str, len: usize, param_len: usize) -> Result<(), Error> {
        if self.plane == 0 || self.channels == 0 {
            return Err(unsupported(context, "plane and channels must be positive"));
        }
        check_len(context, self.channels, param_len)?;
        let image = element_count(context, &[self.plane, self.channels])?;
        if !len.is_multiple_of(image) {
            return Err(Error::BufferLength {
                context,
                expected: len.div_ceil(image) * image,
                actual: len,
            });
        }
        Ok(())
    }
}

/// The size of one image of a feature map: `c * h * w` elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureMap {
    /// Channels.
    pub c: usize,
    /// Height.
    pub h: usize,
    /// Width.
    pub w: usize,
}

/// Queues an in-place element-wise kernel `f(x: DisjointSlice<T>)` over `x`.
///
/// Shared with the `gelu` area, whose kernel has the same parameter list.
pub(super) fn launch_unary<T: Element>(
    stream: &CudaStream,
    function: &CudaFunction,
    context: &'static str,
    x: &mut CudaViewMut<'_, T>,
) -> Result<(), Error> {
    let len = x.len();
    if len == 0 {
        return Ok(());
    }
    let x_len = len as u64;
    let grid = elements(context, len)?;
    let mut launch = stream.launch_builder(function);
    launch.arg(x).arg(&x_len);
    // SAFETY: the kernel is `(x: DisjointSlice<T>)`, a pointer and a `u64` length, which is what
    // was pushed; `T` is the type of the entry point `function` was looked up for (`ByPrecision`),
    // and the grid covers `len` threads, one element each.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

fn per_channel<T: Element>(
    kernel: &ByPrecision,
    context: &'static str,
    stream: &CudaStream,
    x: &mut CudaViewMut<'_, T>,
    param: &CudaView<'_, T>,
    layout: ChannelLayout,
) -> Result<(), Error> {
    layout.check(context, x.len(), param.len())?;
    let len = x.len();
    if len == 0 {
        return Ok(());
    }
    let (x_len, param_len) = (len as u64, param.len() as u64);
    let (plane, channels) = (
        u32_of(context, layout.plane)?,
        u32_of(context, layout.channels)?,
    );
    let grid = elements(context, len)?;
    let mut launch = stream.launch_builder(kernel.of::<T>());
    launch
        .arg(x)
        .arg(&x_len)
        .arg(param)
        .arg(&param_len)
        .arg(&plane)
        .arg(&channels);
    // SAFETY: the kernels are `(x: DisjointSlice<T>, slope or bias: &[T], plane: u32,
    // channels: u32)`, each slice a pointer and a `u64` length, as pushed. The check above
    // makes the parameter `channels` long, so every `(i / plane) % channels` read is inside
    // it; one thread per element of `x`.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

fn transpose<T: Element>(
    kernel: &ByPrecision,
    context: &'static str,
    stream: &CudaStream,
    src: &CudaView<'_, T>,
    dst: &mut CudaViewMut<'_, T>,
    map: FeatureMap,
) -> Result<(), Error> {
    let image = element_count(context, &[map.c, map.h, map.w])?;
    if image == 0 {
        return Err(unsupported(context, "an image has no elements"));
    }
    check_len(context, src.len(), dst.len())?;
    if !src.len().is_multiple_of(image) {
        return Err(Error::BufferLength {
            context,
            expected: src.len().div_ceil(image) * image,
            actual: src.len(),
        });
    }
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    let (src_len, dst_len) = (src.len() as u64, len as u64);
    let (c, h, w) = (
        u32_of(context, map.c)?,
        u32_of(context, map.h)?,
        u32_of(context, map.w)?,
    );
    let grid = elements(context, len)?;
    let mut launch = stream.launch_builder(kernel.of::<T>());
    launch
        .arg(src)
        .arg(&src_len)
        .arg(dst)
        .arg(&dst_len)
        .arg(&c)
        .arg(&h)
        .arg(&w);
    // SAFETY: the kernels are `(src: &[T], dst: DisjointSlice<T>, c: u32, h: u32, w: u32)`,
    // pointers and `u64` lengths as pushed. Both buffers hold the same whole number of
    // `c * h * w` images, so every source index a destination thread computes is inside
    // `src`; one thread per element of `dst`, each writing its own.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

/// The `elementwise` kernels, loaded for one device.
#[derive(Debug)]
pub struct Elementwise {
    relu: ByPrecision,
    silu: ByPrecision,
    prelu: ByPrecision,
    bias: ByPrecision,
    residual: ByPrecision,
    to_nhwc: ByPrecision,
    to_nchw: ByPrecision,
    im2col: ByPrecision,
}

impl Elementwise {
    /// Loads the `elementwise` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Elementwise)?;
        let pair = |base: &str| {
            ByPrecision::load(
                &kernels,
                [
                    format!("{base}_f16").as_str(),
                    format!("{base}_f32").as_str(),
                ],
            )
        };
        Ok(Self {
            relu: pair("elementwise_relu")?,
            silu: pair("elementwise_silu")?,
            prelu: pair("elementwise_prelu")?,
            bias: pair("elementwise_bias")?,
            residual: pair("elementwise_residual")?,
            to_nhwc: pair("elementwise_nchw_to_nhwc")?,
            to_nchw: pair("elementwise_nhwc_to_nchw")?,
            im2col: pair("elementwise_im2col")?,
        })
    }

    /// `x = max(x, 0)` in place; a NaN and a `-0.0` stay.
    ///
    /// # Errors
    ///
    /// [`Error::DimensionOverflow`] for a tensor past 2^32 elements; a launch error.
    pub fn relu<T: Element>(
        &self,
        stream: &CudaStream,
        x: &mut CudaViewMut<'_, T>,
    ) -> Result<(), Error> {
        launch_unary(stream, self.relu.of::<T>(), "relu", x)
    }

    /// `x = x / (1 + exp(-x))` in place.
    ///
    /// # Errors
    ///
    /// As [`Self::relu`].
    pub fn silu<T: Element>(
        &self,
        stream: &CudaStream,
        x: &mut CudaViewMut<'_, T>,
    ) -> Result<(), Error> {
        launch_unary(stream, self.silu.of::<T>(), "silu", x)
    }

    /// `PReLU` in place: a negative element is multiplied by its channel's slope.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] when `slope` is not `layout.channels` long or `x` is not whole
    /// images; [`Error::Unsupported`] for a zero plane or channel count; a launch error.
    pub fn prelu<T: Element>(
        &self,
        stream: &CudaStream,
        x: &mut CudaViewMut<'_, T>,
        slope: &CudaView<'_, T>,
        layout: ChannelLayout,
    ) -> Result<(), Error> {
        per_channel(&self.prelu, "prelu", stream, x, slope, layout)
    }

    /// `x += bias[channel]` in place.
    ///
    /// # Errors
    ///
    /// As [`Self::prelu`].
    pub fn bias<T: Element>(
        &self,
        stream: &CudaStream,
        x: &mut CudaViewMut<'_, T>,
        bias: &CudaView<'_, T>,
        layout: ChannelLayout,
    ) -> Result<(), Error> {
        per_channel(&self.bias, "bias", stream, x, bias, layout)
    }

    /// `x += r` in place.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] when `r` is not as long as `x`; a launch error.
    pub fn residual<T: Element>(
        &self,
        stream: &CudaStream,
        x: &mut CudaViewMut<'_, T>,
        r: &CudaView<'_, T>,
    ) -> Result<(), Error> {
        check_len("residual", x.len(), r.len())?;
        let len = x.len();
        if len == 0 {
            return Ok(());
        }
        let (x_len, r_len) = (len as u64, r.len() as u64);
        let grid = elements("residual", len)?;
        let mut launch = stream.launch_builder(self.residual.of::<T>());
        launch.arg(x).arg(&x_len).arg(r).arg(&r_len);
        // SAFETY: the kernel is `(x: DisjointSlice<T>, r: &[T])`, pointers and `u64` lengths as
        // pushed; `r` is as long as `x`, so the read at each thread's index is inside it.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// NCHW to NHWC: `dst[n][h][w][c] = src[n][c][h][w]`, for as many images as the buffers hold.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] when the buffers differ in length or are not whole images;
    /// [`Error::Unsupported`] for an empty image; a launch error.
    pub fn nchw_to_nhwc<T: Element>(
        &self,
        stream: &CudaStream,
        src: &CudaView<'_, T>,
        dst: &mut CudaViewMut<'_, T>,
        map: FeatureMap,
    ) -> Result<(), Error> {
        transpose(&self.to_nhwc, "nchw_to_nhwc", stream, src, dst, map)
    }

    /// NHWC to NCHW: `dst[n][c][h][w] = src[n][h][w][c]`.
    ///
    /// # Errors
    ///
    /// As [`Self::nchw_to_nhwc`].
    pub fn nhwc_to_nchw<T: Element>(
        &self,
        stream: &CudaStream,
        src: &CudaView<'_, T>,
        dst: &mut CudaViewMut<'_, T>,
        map: FeatureMap,
    ) -> Result<(), Error> {
        transpose(&self.to_nchw, "nhwc_to_nchw", stream, src, dst, map)
    }

    /// The tap-major im2col matrix of an NHWC input (`shape`), zero where a tap falls outside:
    /// `dst` is `batch * oh * ow` rows of `kh * kw * c` columns.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a degenerate shape; [`Error::BufferLength`] when a buffer does
    /// not match it; a launch error.
    pub fn im2col<T: Element>(
        &self,
        stream: &CudaStream,
        src: &CudaView<'_, T>,
        dst: &mut CudaViewMut<'_, T>,
        shape: &Im2colShape,
    ) -> Result<(), Error> {
        let context = "im2col";
        let (oh, ow) = shape
            .out_size()
            .map_err(|error| unsupported(context, error))?;
        let input = shape
            .input_len()
            .map_err(|error| unsupported(context, error))?;
        let output = shape
            .output_len()
            .map_err(|error| unsupported(context, error))?;
        check_len(context, input, src.len())?;
        check_len(context, output, dst.len())?;
        let (src_len, dst_len) = (src.len() as u64, dst.len() as u64);
        let dims = [
            shape.h,
            shape.w,
            shape.c,
            shape.kernel.0,
            shape.kernel.1,
            shape.stride.0,
            shape.stride.1,
            shape.pad.0,
            shape.pad.1,
            shape.dilation.0,
            shape.dilation.1,
            oh,
            ow,
        ];
        let mut args = [0u32; 13];
        for (slot, value) in args.iter_mut().zip(dims) {
            *slot = u32_of(context, value)?;
        }
        let grid = elements(context, dst.len())?;
        let mut launch = stream.launch_builder(self.im2col.of::<T>());
        launch.arg(src).arg(&src_len).arg(dst).arg(&dst_len);
        for value in &args {
            launch.arg(value);
        }
        // SAFETY: the kernels are `(src: &[T], dst: DisjointSlice<T>, h, w, c, kh, kw, stride_h,
        // stride_w, pad_h, pad_w, dilation_h, dilation_w, oh, ow: u32)`, pointers and `u64`
        // lengths then thirteen `u32` in that order, as pushed (`args` follows the `dims` order
        // above). `src` holds `batch * h * w * c` and `dst` the matrix of `shape`, so each
        // in-bounds tap a thread reads is inside `src`; one thread per element of `dst`.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
