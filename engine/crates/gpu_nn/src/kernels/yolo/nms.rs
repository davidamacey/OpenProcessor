//! Launchers of the axis-aligned NMS kernels of the `yolo` area (card P4.1, K10): the box decode of every
//! anchor, the greedy suppression and the kept rows. Host references and emulations:
//! [`crate::reference::nms`]; device code: `engine/kernels/op-nn-kernels/src/yolo/nms.rs`. The per-anchor
//! arg-max in front of the suppression is the [`crate::kernels::norm`] area's.

use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, check_len};

use crate::kernels::conv::scalars_of;
use crate::kernels::launch::{elements, unsupported};
use crate::kernels::{NnKernels, NnRuntime};
use crate::shape::{AnchorLevels, Scaling, SuppressParams};

/// Threads per block of the suppression: `yolo::NMS_THREADS` of the device crate.
pub const NMS_THREADS: u32 = 256;

/// The sizes of an NMS launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmsDims {
    /// Images.
    pub batch: usize,
    /// Anchors per image over the three levels.
    pub anchors: usize,
    /// Rows kept: `min(300, anchors)`.
    pub k: usize,
    /// Extra columns after the six of a row.
    pub e: usize,
    /// The answer row's width: at least `6 + e`.
    pub stride: usize,
}

/// The axis-aligned NMS kernels, loaded for one device.
#[derive(Debug)]
pub struct YoloNms {
    boxes: CudaFunction,
    suppress: CudaFunction,
    rows: CudaFunction,
}

impl YoloNms {
    /// Loads the three entries from the `yolo` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Yolo)?;
        Ok(Self {
            boxes: kernels.function("yolo_boxes_f32")?,
            suppress: kernels.function("yolo_nms_f32")?,
            rows: kernels.function("yolo_rows_nms_f32")?,
        })
    }

    /// `[x1, y1, x2, y2]` per anchor: `dist` is `[batch][anchors][4]`, `out` the same size.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape or a level count outside one to four;
    /// [`Error::BufferLength`] for a buffer of the wrong size; a launch error.
    pub fn boxes(
        &self,
        stream: &CudaStream,
        dist: &CudaView<'_, f32>,
        ((batch, anchors), levels): ((usize, usize), AnchorLevels),
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "yolo_boxes";
        if batch * anchors == 0 {
            return Err(unsupported(context, "empty decode shape"));
        }
        if levels.count == 0 || levels.count > levels.widths.len() {
            return Err(unsupported(context, "a decode over one to four levels"));
        }
        check_len(context, batch * anchors * 4, dist.len())?;
        check_len(context, batch * anchors * 4, out.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                anchors,
                levels.count,
                levels.widths[0],
                levels.widths[1],
                levels.widths[2],
                levels.widths[3],
                levels.offsets[1],
                levels.offsets[2],
                levels.offsets[3],
            ],
        )?;
        let grid = elements(context, batch * anchors)?;
        let lens = [dist.len() as u64, out.len() as u64];
        let mut launch = stream.launch_builder(&self.boxes);
        launch.arg(dist).arg(&lens[0]).arg(&mut *out).arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        for stride in &levels.strides {
            launch.arg(stride);
        }
        // SAFETY: the kernel is `yolo_boxes_f32` of `ABI`: two slices (pointer, `u64` length), eleven
        // `u32` (`batch`, `anchors`, `levels`, four widths, three offsets) and four `f32` strides, as
        // pushed; the buffers are the sizes checked above; one thread per anchor.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The greedy suppression of every image: `boxes` is `[batch][anchors][4]`, `best` and `class`
    /// `[batch][anchors]` (`norm_argmax_f32`'s outputs), `params` the `[batch][4]` words of
    /// [`SuppressParams::words`] (the floor, threshold, class rule and row limit of each image, read by
    /// the kernel when it runs, so a captured graph replays them as last written), `work`
    /// `[batch][anchors]` scratch and `sel` `[batch][k]` pairs of `(anchor, score bits)`, best first,
    /// zero pairs for a missing rank.
    ///
    /// # Errors
    ///
    /// As [`Self::boxes`]; also [`Error::BufferLength`] for a `params` that is not four words per
    /// image.
    pub fn suppress(
        &self,
        stream: &CudaStream,
        (boxes, best, class, params): (
            &CudaView<'_, f32>,
            &CudaView<'_, f32>,
            &CudaView<'_, u32>,
            &CudaView<'_, f32>,
        ),
        (dims, scaling): (NmsDims, Scaling),
        (work, sel): (&mut CudaViewMut<'_, f32>, &mut CudaViewMut<'_, u32>),
    ) -> Result<(), Error> {
        let context = "yolo_nms";
        let NmsDims {
            batch, anchors, k, ..
        } = dims;
        if batch * anchors * k == 0 {
            return Err(unsupported(context, "empty suppression shape"));
        }
        check_len(context, batch * anchors * 4, boxes.len())?;
        check_len(context, batch * anchors, best.len())?;
        check_len(context, batch * anchors, class.len())?;
        check_len(context, batch * SuppressParams::WORDS, params.len())?;
        check_len(context, batch * anchors, work.len())?;
        check_len(context, 2 * batch * k, sel.len())?;
        let words = scalars_of(context, &[batch, anchors, k])?;
        let grid = LaunchConfig {
            grid_dim: (words[0], 1, 1),
            block_dim: (NMS_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [
            boxes.len() as u64,
            best.len() as u64,
            class.len() as u64,
            params.len() as u64,
            work.len() as u64,
            sel.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.suppress);
        launch
            .arg(boxes)
            .arg(&lens[0])
            .arg(best)
            .arg(&lens[1])
            .arg(class)
            .arg(&lens[2])
            .arg(params)
            .arg(&lens[3])
            .arg(&mut *work)
            .arg(&lens[4])
            .arg(&mut *sel)
            .arg(&lens[5]);
        for word in &words {
            launch.arg(word);
        }
        launch.arg(&scaling.multiplier).arg(&scaling.size);
        // SAFETY: the kernel is `yolo_nms_f32` of `ABI`: six slices (pointer, `u64` length), `batch`,
        // `anchors` and `k` (`u32`), `multiplier` and `size` (`f32`), as pushed; the buffers are the
        // sizes checked above and a class index only shifts a box; one block of `NMS_THREADS` (a
        // multiple of 32) per image, each writing only its image's `work` and `sel` and reading its
        // four `params` words.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The rows `[x1, y1, x2, y2, score, class, extras..]` of the kept anchors: `extra` is
    /// `[batch][anchors][e]` (the boxes when `e` is 0), `sel` [`Self::suppress`]'s selection, `out`
    /// `[batch][k][stride]`.
    ///
    /// # Errors
    ///
    /// As [`Self::boxes`]; also [`Error::Unsupported`] for a row narrower than its values.
    pub fn rows(
        &self,
        stream: &CudaStream,
        (boxes, class, extra, sel): (
            &CudaView<'_, f32>,
            &CudaView<'_, u32>,
            &CudaView<'_, f32>,
            &CudaView<'_, u32>,
        ),
        dims: NmsDims,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "yolo_rows_nms";
        let NmsDims {
            batch,
            anchors,
            k,
            e,
            stride,
        } = dims;
        if batch * anchors * k == 0 || stride < 6 + e {
            return Err(unsupported(
                context,
                "empty shape or a row narrower than its values",
            ));
        }
        check_len(context, batch * anchors * 4, boxes.len())?;
        check_len(context, batch * anchors, class.len())?;
        if e > 0 {
            check_len(context, batch * anchors * e, extra.len())?;
        }
        check_len(context, 2 * batch * k, sel.len())?;
        check_len(context, batch * k * stride, out.len())?;
        let words = scalars_of(context, &[batch, anchors, k, e, stride])?;
        let grid = elements(context, batch * k * (6 + e))?;
        let lens = [
            boxes.len() as u64,
            class.len() as u64,
            extra.len() as u64,
            sel.len() as u64,
            out.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.rows);
        launch
            .arg(boxes)
            .arg(&lens[0])
            .arg(class)
            .arg(&lens[1])
            .arg(extra)
            .arg(&lens[2])
            .arg(sel)
            .arg(&lens[3])
            .arg(&mut *out)
            .arg(&lens[4]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_rows_nms_f32` of `ABI`: five slices (pointer, `u64` length) and
        // five `u32`; `sel` holds an anchor below `anchors` per rank with a score above zero (the
        // suppression ranked only anchors of its image) and a zero score for a missing rank, which the
        // kernel never indexes with; `extra` is only read when `e > 0`, where it holds `e` values per
        // anchor; one thread per value.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
