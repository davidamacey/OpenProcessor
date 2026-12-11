//! Launchers of the `ocr16` area: the pooling window, the global average pool and the per-channel
//! gate product over FP16 maps, the layers the convolutional families share that no other FP16
//! area covers (lane `v8-ocr-fp16`). Host references: the f64 oracles of
//! [`crate::reference::conv::window`], [`crate::reference::yolo::avgpool`] and
//! [`crate::reference::clip::scale_channels`] over the FP16 values (exact in f64), each rounded once
//! to FP16; device code: `engine/kernels/op-nn-kernels/src/ocr16/`.
//!
//! Every method queues one launch on `stream` after checking each view against the shape, because
//! the kernels index unchecked. The views are the `convmma` layers' ([`Operand`], and a mutable
//! slice with its [`Layout`]): the slice from the view's first channel and row and its strides.
//! The kernels use no `mma` and no `cp.async`, so any supported tier serves them.

use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, element_count};

use super::conv::{check_holds, launch_window, scalars_of, view_len};
use super::convmma::Operand;
use super::launch::{elements, u32_of, unsupported};
use super::yolo::{AVGPOOL_CHANNELS, AVGPOOL_THREADS};
use super::{NnKernels, NnRuntime};
use crate::shape::{Layout, MapShape, WindowMode, WindowShape};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &["ocr16_window_f16", "ocr16_gpool_f16", "ocr16_scale_f16"];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "ocr16_window_f16",
        "src: &[u16], dst: DisjointSlice<u16>, batch: u32, h: u32, width: u32, c: u32, kh: u32, \
         kw: u32, sy: u32, sx: u32, oh: u32, ow: u32, mode: u32, src_pix: u32, src_img: u32, \
         dst_pix: u32, dst_img: u32",
    ),
    (
        "ocr16_gpool_f16",
        "src: &[u16], dst: DisjointSlice<u16>, batch: u32, pixels: u32, c: u32, src_pix: u32, \
         src_img: u32, dst_img: u32",
    ),
    (
        "ocr16_scale_f16",
        "x: DisjointSlice<u16>, gate: &[u16], batch: u32, pixels: u32, c: u32, pix: u32, \
         img: u32, gate_img: u32",
    ),
];

/// The `ocr16` kernels, loaded for one device.
#[derive(Debug)]
pub struct Ocr16 {
    window: CudaFunction,
    gpool: CudaFunction,
    scale: CudaFunction,
}

impl Ocr16 {
    /// Loads the `ocr16` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Ocr16)?;
        Ok(Self {
            window: kernels.function("ocr16_window_f16")?,
            gpool: kernels.function("ocr16_gpool_f16")?,
            scale: kernels.function("ocr16_scale_f16")?,
        })
    }

    /// The window pool of `shape`'s map: the largest value or the mean of each window, written
    /// through `dst_layout` (`conv_window_f32` with FP16 storage).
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
        (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        launch_window(
            (&self.window, "ocr16_window"),
            stream,
            (shape, mode),
            (src.data, src.layout),
            (dst, dst_layout),
        )
    }

    /// The global average pool: each image's `h * w` pixels of `shape.c` channels become one pixel
    /// of `shape.c` channels, `dst_img` elements apart per image (its pixel stride is never read).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map; [`Error::BufferLength`] when a view does not cover
    /// the map or the pooled pixels; a launch error.
    pub fn gpool(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "ocr16_gpool";
        let MapShape { batch, h, w, c } = *shape;
        let pixels = h * w;
        if batch * pixels * c == 0 {
            return Err(unsupported(context, "empty map"));
        }
        check_holds(
            context,
            view_len(src.layout, batch, pixels, c),
            src.data.len(),
        )?;
        check_holds(context, view_len(dst_layout, batch, 1, c), dst.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                pixels,
                c,
                src.layout.pix,
                src.layout.img,
                dst_layout.img,
            ],
        )?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, c.div_ceil(AVGPOOL_CHANNELS))?,
                u32_of(context, batch)?,
                1,
            ),
            block_dim: (AVGPOOL_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [src.data.len() as u64, dst.len() as u64];
        let mut launch = stream.launch_builder(&self.gpool);
        launch
            .arg(src.data)
            .arg(&lens[0])
            .arg(&mut *dst)
            .arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `ocr16_gpool_f16` of `ABI`: two slices (pointer, `u64` length) then
        // six `u32` in the order of `words`; the views were checked to cover the input map and one
        // output pixel per image; one block per `(channel tile, image)`, the first row of threads
        // writing one element each.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Multiplies every pixel of `x` in place by the per-channel `gate` of its image (one row of
    /// `shape.c` channels per image).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape; [`Error::BufferLength`] when a view does not
    /// cover the shape; a launch error.
    pub fn scale(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        (x, x_layout): (&mut CudaViewMut<'_, u16>, Layout),
        gate: (&CudaView<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "ocr16_scale";
        let MapShape { batch, h, w, c } = *shape;
        let pixels = h * w;
        if batch == 0 || pixels == 0 || c == 0 {
            return Err(unsupported(context, "empty shape"));
        }
        check_holds(context, view_len(x_layout, batch, pixels, c), x.len())?;
        check_holds(context, view_len(gate.1, batch, 1, c), gate.0.len())?;
        let words = scalars_of(
            context,
            &[batch, pixels, c, x_layout.pix, x_layout.img, gate.1.img],
        )?;
        let grid = elements(context, element_count(context, &[batch, pixels, c])?)?;
        let lens = [x.len() as u64, gate.0.len() as u64];
        let mut launch = stream.launch_builder(&self.scale);
        launch.arg(&mut *x).arg(&lens[0]).arg(gate.0).arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `ocr16_scale_f16` of `ABI`: two slices (pointer, `u64` length)
        // then six `u32` in the order of `words`; both views were checked against the shape; one
        // thread per element, each touching only its own.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
