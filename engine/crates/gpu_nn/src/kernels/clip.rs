//! Launchers of the `clip` area: the per-channel gate product, the embedding gather
//! and the end-of-text pooling of the MobileCLIP image tower and the two text towers. Host
//! references and emulations: [`crate::reference::clip`]; device code:
//! `engine/kernels/op-nn-kernels/src/clip/`.
//!
//! Every method queues one launch on `stream` after checking each view against the shape, because
//! the kernels index unchecked. The views are the `conv` area's ([`Operand`], [`Target`]): the slice
//! from the view's first channel and row and its strides. All FP32; token ids are `i32`.

use cudakit::cudarc::driver::{CudaFunction, CudaStream, CudaView, PushKernelArg};
use cudakit::{Error, element_count};

use super::conv::{Operand, check_holds, scalars_of, view_len};
use super::launch::{elements, unsupported};
use super::yolo::Target;
use super::{NnKernels, NnRuntime};
use crate::shape::{EotShape, GatherShape, MapShape};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &["clip_scale_f32", "clip_gather_f32", "clip_eot_f32"];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "clip_scale_f32",
        "x: DisjointSlice<f32>, gate: &[f32], batch: u32, pixels: u32, c: u32, pix: u32, \
         img: u32, gate_img: u32",
    ),
    (
        "clip_gather_f32",
        "ids: &[i32], table: &[f32], out: DisjointSlice<f32>, batch: u32, tokens: u32, \
         width: u32, vocab: u32, pix: u32, img: u32",
    ),
    (
        "clip_eot_f32",
        "ids: &[i32], x: &[f32], dst: DisjointSlice<f32>, batch: u32, tokens: u32, c: u32, \
         x_pix: u32, x_img: u32, dst_img: u32",
    ),
];

/// The `clip` kernels, loaded for one device.
#[derive(Debug)]
pub struct Clip {
    scale: CudaFunction,
    gather: CudaFunction,
    eot: CudaFunction,
}

impl Clip {
    /// Loads the `clip` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Clip)?;
        Ok(Self {
            scale: kernels.function("clip_scale_f32")?,
            gather: kernels.function("clip_gather_f32")?,
            eot: kernels.function("clip_eot_f32")?,
        })
    }

    /// Multiplies every pixel of `x` in place by the per-channel `gate` of its image (one row of
    /// `c` channels per image).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape; [`Error::BufferLength`] when a view does not
    /// cover the shape; a launch error.
    pub fn scale(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        x: Target<'_, '_>,
        gate: Operand<'_>,
    ) -> Result<(), Error> {
        let context = "clip_scale";
        let MapShape { batch, h, w, c } = *shape;
        let pixels = h * w;
        if batch == 0 || pixels == 0 || c == 0 {
            return Err(unsupported(context, "empty shape"));
        }
        check_holds(context, view_len(x.layout, batch, pixels, c), x.data.len())?;
        check_holds(context, view_len(gate.layout, batch, 1, c), gate.data.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                pixels,
                c,
                x.layout.pix,
                x.layout.img,
                gate.layout.img,
            ],
        )?;
        let grid = elements(context, element_count(context, &[batch, pixels, c])?)?;
        let lens = [x.data.len() as u64, gate.data.len() as u64];
        let mut launch = stream.launch_builder(&self.scale);
        launch
            .arg(&mut *x.data)
            .arg(&lens[0])
            .arg(gate.data)
            .arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `clip_scale_f32` of `ABI`: two slices (pointer, `u64` length) then
        // six `u32` in the order of `words`; both views were checked against the shape; one thread
        // per element, each touching only its own.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Writes the `table` row of every id of `ids` (`[batch][tokens]`) into `out`; an id outside
    /// `0..shape.vocab` writes zeros (the caller refuses such ids before the run).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape; [`Error::BufferLength`] when the ids, the table or
    /// the view do not cover the shape; a launch error.
    pub fn gather(
        &self,
        stream: &CudaStream,
        shape: &GatherShape,
        (ids, table): (&CudaView<'_, i32>, &CudaView<'_, f32>),
        out: Target<'_, '_>,
    ) -> Result<(), Error> {
        let context = "clip_gather";
        let GatherShape {
            batch,
            tokens,
            width,
            vocab,
        } = *shape;
        if batch == 0 || tokens == 0 || width == 0 || vocab == 0 {
            return Err(unsupported(context, "empty shape"));
        }
        check_holds(
            context,
            element_count(context, &[batch, tokens])?,
            ids.len(),
        )?;
        check_holds(
            context,
            element_count(context, &[vocab, width])?,
            table.len(),
        )?;
        check_holds(
            context,
            view_len(out.layout, batch, tokens, width),
            out.data.len(),
        )?;
        let words = scalars_of(
            context,
            &[batch, tokens, width, vocab, out.layout.pix, out.layout.img],
        )?;
        let grid = elements(context, element_count(context, &[batch, tokens, width])?)?;
        let lens = [ids.len() as u64, table.len() as u64, out.data.len() as u64];
        let mut launch = stream.launch_builder(&self.gather);
        launch
            .arg(ids)
            .arg(&lens[0])
            .arg(table)
            .arg(&lens[1])
            .arg(&mut *out.data)
            .arg(&lens[2]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `clip_gather_f32` of `ABI`: three slices (pointer, `u64` length)
        // then six `u32` in the order of `words`; the ids, the table and the view were checked
        // against the shape, and the kernel reads a table row only for an id below `vocab`; one
        // thread per output element, each writing only its own.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Writes, per image, the row of `x` at the first position of the largest of its `tokens` ids
    /// into `dst` (one row of `c` channels per image).
    ///
    /// # Errors
    ///
    /// As [`Self::gather`].
    pub fn eot(
        &self,
        stream: &CudaStream,
        shape: &EotShape,
        (ids, x): (&CudaView<'_, i32>, Operand<'_>),
        dst: Target<'_, '_>,
    ) -> Result<(), Error> {
        let context = "clip_eot";
        let EotShape { batch, tokens, c } = *shape;
        if batch == 0 || tokens == 0 || c == 0 {
            return Err(unsupported(context, "empty shape"));
        }
        check_holds(
            context,
            element_count(context, &[batch, tokens])?,
            ids.len(),
        )?;
        check_holds(context, view_len(x.layout, batch, tokens, c), x.data.len())?;
        check_holds(context, view_len(dst.layout, batch, 1, c), dst.data.len())?;
        let words = scalars_of(
            context,
            &[batch, tokens, c, x.layout.pix, x.layout.img, dst.layout.img],
        )?;
        let grid = elements(context, element_count(context, &[batch, c])?)?;
        let lens = [ids.len() as u64, x.data.len() as u64, dst.data.len() as u64];
        let mut launch = stream.launch_builder(&self.eot);
        launch
            .arg(ids)
            .arg(&lens[0])
            .arg(x.data)
            .arg(&lens[1])
            .arg(&mut *dst.data)
            .arg(&lens[2]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `clip_eot_f32` of `ABI`: three slices (pointer, `u64` length) then
        // six `u32` in the order of `words`; the ids and both views were checked against the
        // shape, and the position found is below `tokens`; one thread per `(image, channel)`, each
        // writing only its own element.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
