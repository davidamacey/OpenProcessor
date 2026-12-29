//! Launchers of the segmentation and pose kernels of the `yolo` area (card P4.1, K11): the prototype
//! head's transposed convolution, the one-to-one rows with their extras, the keypoint decode, the two
//! mask kernels and the mask grid. Host references and emulations: [`crate::reference::segpose`]; device code:
//! `engine/kernels/op-nn-kernels/src/yolo/{convt,rows_extra,kpts,masks}.rs`.

#[cfg(any(test, feature = "test-support"))]
use std::sync::Arc;

#[cfg(any(test, feature = "test-support"))]
use cudakit::cudarc::driver::CudaSlice;
use cudakit::cudarc::driver::{CudaFunction, CudaStream, CudaView, CudaViewMut, PushKernelArg};
use cudakit::{Error, check_len};

use super::Target;
use crate::kernels::conv::{Operand, check_holds, scalars_of, view_len};
use crate::kernels::launch::{elements, unsupported};
use crate::kernels::{NnKernels, NnRuntime};
#[cfg(any(test, feature = "test-support"))]
use crate::reference::segpose::MASK_GRID_BYTES;
use crate::shape::{KeypointForm, Layout, Levels, MapShape};

/// The sizes of the one-to-one rows with extras.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsDims {
    /// Images.
    pub batch: usize,
    /// Anchors per image.
    pub anchors: usize,
    /// Classes.
    pub nc: usize,
    /// Rows kept.
    pub k: usize,
    /// Extra columns.
    pub e: usize,
    /// The answer row's width: at least `6 + e`.
    pub stride: usize,
}

/// The sizes of the mask kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskDims {
    /// Images.
    pub batch: usize,
    /// Rows (masks) per image.
    pub k: usize,
    /// Prototypes per pixel and coefficients per row.
    pub nm: usize,
    /// Prototype map height and width.
    pub proto_hw: (usize, usize),
    /// Mask height and width.
    pub out_hw: (usize, usize),
    /// The answer row's width in columns.
    pub row_stride: usize,
}

/// The segmentation and pose kernels, loaded for one device.
#[derive(Debug)]
pub struct YoloTask {
    convt: CudaFunction,
    rows: CudaFunction,
    kpts: CudaFunction,
    logits: CudaFunction,
    masks: CudaFunction,
}

impl YoloTask {
    /// Loads the five entries from the `yolo` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Yolo)?;
        Ok(Self {
            convt: kernels.function("yolo_convt2_f32")?,
            rows: kernels.function("yolo_rows_extra_f32")?,
            kpts: kernels.function("yolo_kpts_f32")?,
            logits: kernels.function("yolo_mask_logits_f32")?,
            masks: kernels.function("yolo_masks_f32")?,
        })
    }

    /// `ConvTranspose2d(c, c, 2, 2)`: `shape` is the input map; the output view holds `2h` by `2w`
    /// pixels of `c_out` channels. `weight` is `[4][c_out][wc]`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map; [`Error::BufferLength`] for a view or weight that does
    /// not cover the shape; a launch error.
    pub fn convt2(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        (weight, bias): (&CudaView<'_, f32>, &CudaView<'_, f32>),
        ((c_out, wc), dst): ((usize, usize), Target<'_, '_>),
    ) -> Result<(), Error> {
        let context = "convt2";
        let MapShape { batch, h, w, c } = *shape;
        if batch * h * w * c * c_out == 0 || wc < c {
            return Err(unsupported(context, "empty map or short weight stride"));
        }
        check_holds(
            context,
            view_len(src.layout, batch, h * w, c),
            src.data.len(),
        )?;
        check_holds(
            context,
            view_len(dst.layout, batch, 4 * h * w, c_out),
            dst.data.len(),
        )?;
        check_len(context, 4 * c_out * wc, weight.len())?;
        check_len(context, c_out, bias.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                h,
                w,
                c,
                c_out,
                wc,
                src.layout.pix,
                src.layout.img,
                dst.layout.pix,
                dst.layout.img,
            ],
        )?;
        let grid = elements(context, batch * 4 * h * w * c_out)?;
        let lens = [
            src.data.len() as u64,
            weight.len() as u64,
            bias.len() as u64,
            dst.data.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.convt);
        launch
            .arg(src.data)
            .arg(&lens[0])
            .arg(weight)
            .arg(&lens[1])
            .arg(bias)
            .arg(&lens[2])
            .arg(&mut *dst.data)
            .arg(&lens[3]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_convt2_f32` of `ABI`: four slices (pointer, `u64` length) then
        // ten `u32` in the order of `words`; the views and weights were checked against the shape
        // above; one thread per output element, each writing its own.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The rows with extras: `rows6` is `[batch][k][6]`, `extra` `[batch][anchors][e]`, `sel1` and
    /// `sel2` the selections; `out` holds `batch * k` rows of `dims.stride` values and gets the first
    /// `6 + e` of each.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape or a stride below `6 + e`; [`Error::BufferLength`] for
    /// a buffer of the wrong size; a launch error.
    pub fn rows_extra(
        &self,
        stream: &CudaStream,
        inputs: (&CudaView<'_, f32>, &CudaView<'_, u32>, &CudaView<'_, u32>),
        extra: &CudaView<'_, f32>,
        (dims, out): (RowsDims, &mut CudaViewMut<'_, f32>),
    ) -> Result<(), Error> {
        let context = "rows_extra";
        let (rows6, sel1, sel2) = inputs;
        let RowsDims {
            batch,
            anchors,
            nc,
            k,
            e,
            stride,
        } = dims;
        if batch * anchors * nc * k == 0 || stride < 6 + e {
            return Err(unsupported(
                context,
                "empty shape or a row narrower than its values",
            ));
        }
        check_len(context, batch * k * 6, rows6.len())?;
        check_len(context, 2 * batch * k, sel1.len())?;
        check_len(context, 2 * batch * k, sel2.len())?;
        check_len(context, batch * anchors * e, extra.len())?;
        check_len(context, batch * k * stride, out.len())?;
        let words = scalars_of(context, &[batch, anchors, nc, k, e, stride])?;
        let grid = elements(context, batch * k * (6 + e))?;
        let lens = [
            rows6.len() as u64,
            sel1.len() as u64,
            sel2.len() as u64,
            extra.len() as u64,
            out.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.rows);
        launch
            .arg(rows6)
            .arg(&lens[0])
            .arg(sel1)
            .arg(&lens[1])
            .arg(sel2)
            .arg(&lens[2])
            .arg(extra)
            .arg(&lens[3])
            .arg(&mut *out)
            .arg(&lens[4]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_rows_extra_f32` of `ABI`: five slices (pointer, `u64` length)
        // and six `u32`; the selections' ids are below `anchors` and `k * nc` because they ranked
        // exactly those many values; the buffers are the sizes checked above; one thread per value.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The keypoint decode: `raw` and `out` are `[batch][anchors][nk]`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape or `dims` outside 2 to 3; [`Error::BufferLength`] for a
    /// buffer of the wrong size; a launch error.
    pub fn keypoints(
        &self,
        stream: &CudaStream,
        raw: &CudaView<'_, f32>,
        ((batch, anchors, nk), (dims, form), levels): (
            (usize, usize, usize),
            (usize, KeypointForm),
            Levels,
        ),
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "keypoints";
        if batch * anchors * nk == 0 || !(2..=3).contains(&dims) || nk % dims != 0 {
            return Err(unsupported(
                context,
                "empty shape or keypoints of other than 2 or 3 values",
            ));
        }
        check_len(context, batch * anchors * nk, raw.len())?;
        check_len(context, batch * anchors * nk, out.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                anchors,
                nk,
                dims,
                form.code() as usize,
                levels.widths[0],
                levels.widths[1],
                levels.widths[2],
                levels.offsets[1],
                levels.offsets[2],
            ],
        )?;
        let grid = elements(context, batch * anchors * nk)?;
        let lens = [raw.len() as u64, out.len() as u64];
        let mut launch = stream.launch_builder(&self.kpts);
        launch.arg(raw).arg(&lens[0]).arg(&mut *out).arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        for stride in &levels.strides {
            launch.arg(stride);
        }
        // SAFETY: the kernel is `yolo_kpts_f32` of `ABI`: two slices (pointer, `u64` length), ten `u32`
        // (`batch`, `anchors`, `nk`, `dims`, `form`, three widths, two offsets) and three `f32`
        // strides, as pushed; the buffers are the sizes checked above; one thread per value.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The logits of every mask: `protos` is the prototype map (`proto_hw` pixels of `nm` channels, its
    /// strides), `rows` the answer rows (`dims.row_stride` wide, coefficients at columns `6..6 + nm`),
    /// `logits` `[batch][k][proto pixels]`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape; [`Error::BufferLength`] for a buffer of the wrong
    /// size; a launch error.
    pub fn mask_logits(
        &self,
        stream: &CudaStream,
        (protos, proto_layout): (&CudaView<'_, f32>, Layout),
        rows: &CudaView<'_, f32>,
        (dims, logits): (MaskDims, &mut CudaViewMut<'_, f32>),
    ) -> Result<(), Error> {
        let context = "mask_logits";
        let MaskDims {
            batch,
            k,
            nm,
            proto_hw,
            row_stride,
            ..
        } = dims;
        let texels = proto_hw.0 * proto_hw.1;
        if batch * k * texels * nm == 0 || row_stride < 6 + nm {
            return Err(unsupported(
                context,
                "empty shape or a row narrower than its coefficients",
            ));
        }
        check_holds(
            context,
            view_len(proto_layout, batch, texels, nm),
            protos.len(),
        )?;
        check_len(context, batch * k * row_stride, rows.len())?;
        check_len(context, batch * k * texels, logits.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                k,
                texels,
                nm,
                row_stride,
                proto_layout.pix,
                proto_layout.img,
            ],
        )?;
        let grid = elements(context, batch * k * texels)?;
        let lens = [protos.len() as u64, rows.len() as u64, logits.len() as u64];
        let mut launch = stream.launch_builder(&self.logits);
        launch
            .arg(protos)
            .arg(&lens[0])
            .arg(rows)
            .arg(&lens[1])
            .arg(&mut *logits)
            .arg(&lens[2]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_mask_logits_f32` of `ABI`: three slices (pointer, `u64` length) and
        // seven `u32`; the buffers cover every element checked above; one thread per logit.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The packed masks: `logits` as [`Self::mask_logits`] wrote them, `rows` the answer rows, `out`
    /// the answer rows as words from column `word_col`.
    ///
    /// # Errors
    ///
    /// As [`Self::mask_logits`].
    pub fn masks(
        &self,
        stream: &CudaStream,
        (logits, rows): (&CudaView<'_, f32>, &CudaView<'_, f32>),
        (dims, word_col, out): (MaskDims, usize, &mut CudaViewMut<'_, u32>),
    ) -> Result<(), Error> {
        let context = "masks";
        let MaskDims {
            batch,
            k,
            proto_hw: (mh, mw),
            out_hw: (out_h, out_w),
            row_stride,
            ..
        } = dims;
        let words = (out_h * out_w).div_ceil(4);
        if batch * k * mh * mw * out_h * out_w == 0 || word_col + words > row_stride {
            return Err(unsupported(
                context,
                "empty shape or masks that do not fit the row",
            ));
        }
        check_len(context, batch * k * mh * mw, logits.len())?;
        check_len(context, batch * k * row_stride, rows.len())?;
        check_len(context, batch * k * row_stride, out.len())?;
        let scalars = scalars_of(
            context,
            &[batch, k, mh, mw, out_h, out_w, words, row_stride, word_col],
        )?;
        let grid = elements(context, batch * k * words)?;
        let lens = [logits.len() as u64, rows.len() as u64, out.len() as u64];
        let mut launch = stream.launch_builder(&self.masks);
        launch
            .arg(logits)
            .arg(&lens[0])
            .arg(rows)
            .arg(&lens[1])
            .arg(&mut *out)
            .arg(&lens[2]);
        for word in &scalars {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_masks_f32` of `ABI`: three slices (pointer, `u64` length) and nine
        // `u32`; the buffers are the sizes checked above and the words land at `word_col..word_col +
        // words` of each row; one thread per word, each writing its own.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}

/// The sizes of the mask grid kernel.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskGridDims {
    /// Images.
    pub batch: usize,
    /// Answer rows per image.
    pub k: usize,
    /// Prototypes per texel and coefficients per row.
    pub nm: usize,
    /// Prototype map height and width.
    pub proto_hw: (usize, usize),
    /// Input height and width, the pixels of the rows' boxes.
    pub input_hw: (usize, usize),
    /// The answer row's width in columns.
    pub row_stride: usize,
}

/// The mask grid kernel (`yolo_mask_grid_u8`), loaded for one device.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug)]
pub struct MaskGrid {
    grid: CudaFunction,
}

#[cfg(any(test, feature = "test-support"))]
impl MaskGrid {
    /// Loads the entry from the `yolo` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Yolo)?;
        Ok(Self {
            grid: kernels.function("yolo_mask_grid_u8")?,
        })
    }

    /// The bit grids of the `(image, rank)` pairs, [`MASK_GRID_BYTES`] bytes each, from the start of
    /// `grids` in the pairs' order. `protos` is the FP32 prototype map (`dims.proto_hw` texels of `dims.nm`
    /// channels, its strides), `rows` the answer rows `[batch][k]` (`dims.row_stride` wide, the box in input
    /// pixels in columns `0..4`, coefficients at columns `6..6 + nm`). `pair_words` is the caller's device
    /// memory for the pairs, at least two words a pair: the pairs are written there on `stream` before the
    /// launch is queued on it, so a launch queued earlier reads its own (a pageable host copy is staged
    /// before the call returns, CUDA Driver API, "API synchronization behavior"). No pair queues nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape, a row narrower than its coefficients or a pair outside
    /// `dims.batch` images of `dims.k` rows; [`Error::BufferLength`] for a buffer of the wrong size; a copy
    /// or launch error.
    pub fn launch(
        &self,
        stream: &Arc<CudaStream>,
        (protos, proto_layout): (&CudaView<'_, f32>, Layout),
        rows: &CudaView<'_, f32>,
        pairs: &[(usize, usize)],
        (dims, pair_words, grids): (MaskGridDims, &mut CudaSlice<u32>, &mut CudaViewMut<'_, u8>),
    ) -> Result<(), Error> {
        let context = "mask_grid";
        let MaskGridDims {
            batch,
            k,
            nm,
            proto_hw: (mh, mw),
            input_hw: (input_h, input_w),
            row_stride,
        } = dims;
        if [batch, k, mh, mw, nm, input_h, input_w].contains(&0) || row_stride < 6 + nm {
            return Err(unsupported(
                context,
                "empty shape or a row narrower than its coefficients",
            ));
        }
        check_holds(
            context,
            view_len(proto_layout, batch, mh * mw, nm),
            protos.len(),
        )?;
        check_len(context, batch * k * row_stride, rows.len())?;
        let mut words = Vec::with_capacity(2 * pairs.len());
        for &(image, rank) in pairs {
            if image >= batch || rank >= k {
                return Err(unsupported(
                    context,
                    format!("pair ({image}, {rank}) is outside {batch} images of {k} rows"),
                ));
            }
            words.extend([image, rank]);
        }
        let words = scalars_of(context, &words)?;
        let bytes = pairs.len() * MASK_GRID_BYTES;
        check_holds(context, words.len(), pair_words.len())?;
        check_holds(context, bytes, grids.len())?;
        if pairs.is_empty() {
            return Ok(());
        }
        let short = || Error::BufferLength {
            context,
            expected: words.len(),
            actual: 0,
        };
        let mut front = pair_words.try_slice_mut(..words.len()).ok_or_else(short)?;
        stream.memcpy_htod(&words, &mut front)?;
        let queued = pair_words.try_slice(..words.len()).ok_or_else(short)?;
        let scalars = scalars_of(
            context,
            &[
                k,
                mh,
                mw,
                input_h,
                input_w,
                nm,
                row_stride,
                proto_layout.pix,
                proto_layout.img,
            ],
        )?;
        let threads = elements(context, bytes)?;
        let lens = [
            protos.len() as u64,
            rows.len() as u64,
            queued.len() as u64,
            grids.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.grid);
        launch
            .arg(protos)
            .arg(&lens[0])
            .arg(rows)
            .arg(&lens[1])
            .arg(&queued)
            .arg(&lens[2])
            .arg(&mut *grids)
            .arg(&lens[3]);
        for word in &scalars {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_mask_grid_u8` of `ABI`: four slices (pointer, `u64` length) and nine
        // `u32`; every pair is inside `batch` images of `k` rows, whose rows and prototypes were checked
        // above; `grids` holds `MASK_GRID_BYTES` bytes per pair; one thread per byte, each writing its own.
        unsafe { launch.launch(threads) }?;
        Ok(())
    }
}
