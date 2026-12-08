//! Launchers of the `obb` area: the oriented-box decode, the rotated suppression and the two row
//! writers. Host references and emulations: [`crate::reference::obb`]; device code:
//! `engine/kernels/op-nn-kernels/src/obb/`. The selections between them (arg-max and top-k) are the
//! [`super::norm`] area's.

use cudakit::cudarc::driver::{CudaFunction, CudaStream, CudaView, CudaViewMut, PushKernelArg};
use cudakit::{Error, check_len};

use super::conv::scalars_of;
use super::launch::{elements, unsupported};
use super::{NnKernels, NnRuntime};
use crate::shape::{AngleForm, Levels, Suppress};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "obb_decode_f32",
    "obb_suppress_f32",
    "obb_rows_nms_f32",
    "obb_rows_topk_f32",
];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "obb_decode_f32",
        "dist: &[f32], angle: &[f32], out: DisjointSlice<f32>, batch: u32, anchors: u32, \
         form: u32, width0: u32, width1: u32, width2: u32, offset1: u32, offset2: u32, \
         stride0: f32, stride1: f32, stride2: f32",
    ),
    (
        "obb_suppress_f32",
        "boxes: &[f32], best: &[f32], class: &[u32], out: DisjointSlice<f32>, batch: u32, \
         anchors: u32, conf: f32, iou: f32, offset: f32",
    ),
    (
        "obb_rows_nms_f32",
        "boxes: &[f32], class: &[u32], sel: &[u32], out: DisjointSlice<f32>, batch: u32, \
         anchors: u32, k: u32",
    ),
    (
        "obb_rows_topk_f32",
        "boxes: &[f32], sel1: &[u32], sel2: &[u32], out: DisjointSlice<f32>, batch: u32, \
         anchors: u32, nc: u32, k: u32",
    ),
];

/// Images and anchors of a launch, and the rows kept where the launch writes rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    /// Images.
    pub batch: usize,
    /// Anchors per image over the three levels.
    pub anchors: usize,
    /// Classes (the one-to-one rows only).
    pub nc: usize,
    /// Rows kept: `min(300, anchors)`.
    pub k: usize,
}

/// The `obb` kernels, loaded for one device.
#[derive(Debug)]
pub struct Obb {
    decode: CudaFunction,
    suppress: CudaFunction,
    rows_nms: CudaFunction,
    rows_topk: CudaFunction,
}

impl Obb {
    /// Loads the `obb` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Obb)?;
        Ok(Self {
            decode: kernels.function("obb_decode_f32")?,
            suppress: kernels.function("obb_suppress_f32")?,
            rows_nms: kernels.function("obb_rows_nms_f32")?,
            rows_topk: kernels.function("obb_rows_topk_f32")?,
        })
    }

    /// `[x, y, w, h, angle]` per anchor: `dist` is `[batch][anchors][4]`, `angle` `[batch][anchors]`,
    /// `out` `[batch][anchors][5]`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape; [`Error::BufferLength`] for a buffer of the wrong
    /// size; a launch error.
    pub fn decode(
        &self,
        stream: &CudaStream,
        (dist, angle): (&CudaView<'_, f32>, &CudaView<'_, f32>),
        (dims, levels, form): (Dims, Levels, AngleForm),
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "obb_decode";
        let Dims { batch, anchors, .. } = dims;
        if batch * anchors == 0 {
            return Err(unsupported(context, "empty decode shape"));
        }
        check_len(context, batch * anchors * 4, dist.len())?;
        check_len(context, batch * anchors, angle.len())?;
        check_len(context, batch * anchors * 5, out.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                anchors,
                form.code() as usize,
                levels.widths[0],
                levels.widths[1],
                levels.widths[2],
                levels.offsets[1],
                levels.offsets[2],
            ],
        )?;
        let grid = elements(context, batch * anchors)?;
        let lens = [dist.len() as u64, angle.len() as u64, out.len() as u64];
        let mut launch = stream.launch_builder(&self.decode);
        launch
            .arg(dist)
            .arg(&lens[0])
            .arg(angle)
            .arg(&lens[1])
            .arg(&mut *out)
            .arg(&lens[2]);
        for word in &words {
            launch.arg(word);
        }
        for stride in &levels.strides {
            launch.arg(stride);
        }
        // SAFETY: the kernel is `obb_decode_f32` of `ABI`: three slices (pointer, `u64` length),
        // eight `u32` (`batch`, `anchors`, `form`, three widths, two offsets) and three `f32`
        // strides, as pushed; the buffers are the sizes checked above; one thread per anchor.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Each anchor's best score if it survives the rotated Fast-NMS, `0.0` if not: `boxes` is
    /// `[batch][anchors][5]`, `best` and `class` `[batch][anchors]` (`norm_argmax_f32`'s outputs).
    ///
    /// # Errors
    ///
    /// As [`Self::decode`].
    pub fn suppress(
        &self,
        stream: &CudaStream,
        (boxes, best, class): (&CudaView<'_, f32>, &CudaView<'_, f32>, &CudaView<'_, u32>),
        (dims, rule): (Dims, Suppress),
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "obb_suppress";
        let Dims { batch, anchors, .. } = dims;
        if batch * anchors == 0 {
            return Err(unsupported(context, "empty suppression shape"));
        }
        check_len(context, batch * anchors * 5, boxes.len())?;
        check_len(context, batch * anchors, best.len())?;
        check_len(context, batch * anchors, class.len())?;
        check_len(context, batch * anchors, out.len())?;
        let words = scalars_of(context, &[batch, anchors])?;
        let offset = if rule.agnostic {
            0.0
        } else {
            crate::reference::obb::CLASS_OFFSET
        };
        let grid = elements(context, batch * anchors)?;
        let lens = [
            boxes.len() as u64,
            best.len() as u64,
            class.len() as u64,
            out.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.suppress);
        launch
            .arg(boxes)
            .arg(&lens[0])
            .arg(best)
            .arg(&lens[1])
            .arg(class)
            .arg(&lens[2])
            .arg(&mut *out)
            .arg(&lens[3]);
        for word in &words {
            launch.arg(word);
        }
        launch.arg(&rule.conf).arg(&rule.iou).arg(&offset);
        // SAFETY: the kernel is `obb_suppress_f32` of `ABI`: four slices (pointer, `u64` length),
        // `batch` and `anchors` (`u32`), `conf`, `iou` and `offset` (`f32`), as pushed; the buffers
        // are the sizes checked above and every class index only scales the offset; one thread per
        // anchor, each writing its own element.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The rows `[x, y, w, h, score, class, angle]` of the survivors: `sel` is the top-`k` of
    /// [`Self::suppress`]'s output (`2 * k` words per image), `out` `[batch][k][7]`.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`].
    pub fn rows_nms(
        &self,
        stream: &CudaStream,
        (boxes, class, sel): (&CudaView<'_, f32>, &CudaView<'_, u32>, &CudaView<'_, u32>),
        dims: Dims,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "obb_rows_nms";
        let Dims {
            batch, anchors, k, ..
        } = dims;
        if batch * anchors * k == 0 {
            return Err(unsupported(context, "empty rows shape"));
        }
        check_len(context, batch * anchors * 5, boxes.len())?;
        check_len(context, batch * anchors, class.len())?;
        check_len(context, 2 * batch * k, sel.len())?;
        check_len(context, batch * k * 7, out.len())?;
        let words = scalars_of(context, &[batch, anchors, k])?;
        let grid = elements(context, batch * k)?;
        let lens = [
            boxes.len() as u64,
            class.len() as u64,
            sel.len() as u64,
            out.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.rows_nms);
        launch
            .arg(boxes)
            .arg(&lens[0])
            .arg(class)
            .arg(&lens[1])
            .arg(sel)
            .arg(&lens[2])
            .arg(&mut *out)
            .arg(&lens[3]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `obb_rows_nms_f32` of `ABI`: four slices (pointer, `u64` length) and
        // three `u32`; `sel` holds an anchor below `anchors` per rank because the selection ranked
        // exactly `anchors` values per image, and a missing rank carries a score of zero or less,
        // which the kernel never indexes with; one thread per row.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The rows of the one-to-one head from its two selections; `out` is `[batch][k][7]`.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`].
    pub fn rows_topk(
        &self,
        stream: &CudaStream,
        (boxes, sel1, sel2): (&CudaView<'_, f32>, &CudaView<'_, u32>, &CudaView<'_, u32>),
        dims: Dims,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "obb_rows_topk";
        let Dims {
            batch,
            anchors,
            nc,
            k,
        } = dims;
        if batch * anchors * nc * k == 0 {
            return Err(unsupported(context, "empty rows shape"));
        }
        check_len(context, batch * anchors * 5, boxes.len())?;
        check_len(context, 2 * batch * k, sel1.len())?;
        check_len(context, 2 * batch * k, sel2.len())?;
        check_len(context, batch * k * 7, out.len())?;
        let words = scalars_of(context, &[batch, anchors, nc, k])?;
        let grid = elements(context, batch * k)?;
        let lens = [
            boxes.len() as u64,
            sel1.len() as u64,
            sel2.len() as u64,
            out.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.rows_topk);
        launch
            .arg(boxes)
            .arg(&lens[0])
            .arg(sel1)
            .arg(&lens[1])
            .arg(sel2)
            .arg(&lens[2])
            .arg(&mut *out)
            .arg(&lens[3]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `obb_rows_topk_f32` of `ABI`: four slices (pointer, `u64` length) and
        // four `u32`; the selections' ids are below `anchors` and `k * nc` because they ranked exactly
        // those many values; one thread per row.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
