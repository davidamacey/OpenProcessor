//! The ops of the segmentation and pose heads and their lowering and launches: a program's
//! [`ConvT2`], [`RowsExtra`], [`Keypoints`] and [`Masks`] steps as the launches the device runner makes
//! (see [`super::lower`] for the spans and operands they share with the other ops).

use cudakit::cudarc::driver::CudaView;

use super::lower::{Operand, Places, Pools, Rw, operand};
use super::run::{CudaRunError, Runner};
use super::views::Table;
use crate::kernels::conv::Operand as ConvOperand;
use crate::kernels::yolo::{MaskDims, RowsDims, Target};
use crate::net::WeightId;
use crate::net::segpose::{ConvT2, Keypoints, Masks, RowsExtra};
use crate::shape::{KeypointForm, Levels, MapShape};

/// The 2x transposed convolution of the prototype head: `yolo_convt2_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvT2Op {
    /// The input map.
    pub shape: MapShape,
    /// Output channels.
    pub c_out: usize,
    /// The weights' input-channel stride.
    pub wc: usize,
    /// The input view.
    pub src: Operand,
    /// The output view.
    pub dst: Operand,
    /// The weights `[4][oc][wc]`.
    pub weight: WeightId,
    /// The bias.
    pub bias: WeightId,
}

/// The one-to-one rows with their extras: `yolo_rows_extra_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsExtraOp {
    /// Images, anchors, classes, rows, extras and the answer row's width.
    pub dims: RowsDims,
    /// The decode's rows (`f32` read pool).
    pub rows6: usize,
    /// The first selection (`u32` read pool).
    pub sel1: usize,
    /// The second selection (`u32` read pool).
    pub sel2: usize,
    /// The extras per anchor (`f32` read pool).
    pub extra: usize,
    /// The answer's rows, from their first column (`f32` write pool).
    pub out: usize,
}

/// The keypoint decode: `yolo_kpts_f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeypointsOp {
    /// Images, anchors and values per anchor.
    pub dims: (usize, usize, usize),
    /// Values per keypoint and the decode of the family.
    pub form: (usize, KeypointForm),
    /// The three levels.
    pub levels: Levels,
    /// The raw values (`f32` read pool).
    pub raw: usize,
    /// The decoded values (`f32` write pool).
    pub out: usize,
}

/// The masks of the answer's rows: `yolo_mask_logits_f32`, then `yolo_masks_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasksOp {
    /// Images, rows, prototypes, the two sizes and the answer row's width.
    pub dims: MaskDims,
    /// The prototypes (`f32` read pool).
    pub protos: Operand,
    /// The answer's rows from their first column (`f32` read pool).
    pub rows: usize,
    /// The logits, written then read (`f32` pools).
    pub logits: Rw,
    /// The answer's rows as words, from their first column (`u32` write pool).
    pub out: usize,
    /// The column the mask words start at.
    pub word_col: usize,
}

pub(super) fn convt2(at: &Places<'_>, pools: &mut Pools, t: &ConvT2) -> ConvT2Op {
    ConvT2Op {
        shape: MapShape {
            batch: at.batch,
            h: t.in_hw.0,
            w: t.in_hw.1,
            c: t.src.c,
        },
        c_out: t.dst.c,
        wc: t.wc,
        src: operand(at, &mut pools.f32_read, t.src),
        dst: operand(at, &mut pools.f32_write, t.dst),
        weight: t.weight,
        bias: t.bias,
    }
}

pub(super) fn rows_extra(at: &Places<'_>, pools: &mut Pools, r: &RowsExtra) -> RowsExtraOp {
    RowsExtraOp {
        dims: RowsDims {
            batch: at.batch,
            anchors: r.anchors,
            nc: r.nc,
            k: r.k,
            e: r.e,
            stride: at.desc(r.out.buf).c,
        },
        rows6: pools.f32_read.slot(at.whole(r.rows6)),
        sel1: pools.u32_read.slot(at.whole(r.sel1)),
        sel2: pools.u32_read.slot(at.whole(r.sel2)),
        extra: pools.f32_read.slot(at.whole(r.extra)),
        out: pools.f32_write.slot(at.whole(r.out.buf)),
    }
}

pub(super) fn keypoints(at: &Places<'_>, pools: &mut Pools, k: &Keypoints) -> KeypointsOp {
    KeypointsOp {
        dims: (at.batch, k.anchors, k.nk),
        form: (k.dims, k.form),
        levels: k.levels,
        raw: pools.f32_read.slot(at.whole(k.raw)),
        out: pools.f32_write.slot(at.whole(k.out)),
    }
}

pub(super) fn masks(at: &Places<'_>, pools: &mut Pools, m: &Masks) -> MasksOp {
    let logits = at.whole(m.logits);
    MasksOp {
        dims: MaskDims {
            batch: at.batch,
            k: m.k,
            nm: m.nm,
            proto_hw: m.proto_hw,
            out_hw: m.out_hw,
            row_stride: at.desc(m.rows.buf).c,
        },
        protos: operand(at, &mut pools.f32_read, m.protos),
        rows: pools.f32_read.slot(at.whole(m.rows.buf)),
        logits: Rw {
            write: pools.f32_write.slot(logits),
            read: pools.f32_read.slot(logits),
        },
        out: pools.u32_write.slot(at.whole(m.out.buf)),
        word_col: m.out.c_off,
    }
}

pub(super) fn run_convt2(
    runner: &Runner,
    table: &mut Table,
    t: &ConvT2Op,
    weights: &[CudaView<'_, f32>],
) -> Result<(), CudaRunError> {
    let src = table.f32_read[t.src.slot].view();
    let mut dst = table.f32_write[t.dst.slot].view_mut();
    runner.yolo_task().convt2(
        runner.stream(),
        &t.shape,
        ConvOperand {
            data: &src,
            layout: t.src.layout,
        },
        (&weights[t.weight.0 as usize], &weights[t.bias.0 as usize]),
        (
            (t.c_out, t.wc),
            Target {
                data: &mut dst,
                layout: t.dst.layout,
            },
        ),
    )?;
    Ok(())
}

pub(super) fn run_rows_extra(
    runner: &Runner,
    table: &mut Table,
    r: &RowsExtraOp,
) -> Result<(), CudaRunError> {
    let rows6 = table.f32_read[r.rows6].view();
    let sel1 = table.u32_read[r.sel1].view();
    let sel2 = table.u32_read[r.sel2].view();
    let extra = table.f32_read[r.extra].view();
    let mut out = table.f32_write[r.out].view_mut();
    runner.yolo_task().rows_extra(
        runner.stream(),
        (&rows6, &sel1, &sel2),
        &extra,
        (r.dims, &mut out),
    )?;
    Ok(())
}

pub(super) fn run_keypoints(
    runner: &Runner,
    table: &mut Table,
    k: &KeypointsOp,
) -> Result<(), CudaRunError> {
    let raw = table.f32_read[k.raw].view();
    let mut out = table.f32_write[k.out].view_mut();
    runner
        .yolo_task()
        .keypoints(runner.stream(), &raw, (k.dims, k.form, k.levels), &mut out)?;
    Ok(())
}

pub(super) fn run_masks(
    runner: &Runner,
    table: &mut Table,
    m: &MasksOp,
) -> Result<(), CudaRunError> {
    {
        let protos = table.f32_read[m.protos.slot].view();
        let rows = table.f32_read[m.rows].view();
        let mut logits = table.f32_write[m.logits.write].view_mut();
        runner.yolo_task().mask_logits(
            runner.stream(),
            (&protos, m.protos.layout),
            &rows,
            (m.dims, &mut logits),
        )?;
    }
    let logits = table.f32_read[m.logits.read].view();
    let rows = table.f32_read[m.rows].view();
    let mut out = table.u32_write[m.out].view_mut();
    runner.yolo_task().masks(
        runner.stream(),
        (&logits, &rows),
        (m.dims, m.word_col, &mut out),
    )?;
    Ok(())
}
