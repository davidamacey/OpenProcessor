//! The launches of the heads' island ops (decode, pooling, softmax, DFL, oriented-box and
//! axis-aligned suppression): split from `run` by concern, same rules.

use std::sync::PoisonError;

use super::anchor::AnchorOp;
use super::heads::{AvgPoolOp, DflOp, ObbDecodeOp, ObbNmsOp, SoftmaxOp};
use super::lower::DecodeOp;
use super::nms::{BoxDecodeOp, NmsOp};
use super::run::{CudaRunError, Runner};
use super::views::Table;
use crate::kernels::anchor::AnchorDims;
use crate::kernels::conv::Operand as ConvOperand;
use crate::kernels::obb;
use crate::kernels::yolo::{self, DecodeInputs, Target};
use crate::net::RowForm;
use crate::shape::SuppressParams;

/// The decode, in the order the host runner computes it.
pub(super) fn decode(runner: &Runner, table: &mut Table, d: &DecodeOp) -> Result<(), CudaRunError> {
    let stream = &runner.stream;
    let yolo::Decode { anchors, nc, k, .. } = d.dims;
    if !d.one_class() {
        let cls = table.f32_read[d.cls].view();
        let mut index = table.u32_write[d.best_index].view_mut();
        let mut best = table.f32_write[d.best.write].view_mut();
        runner
            .norm
            .argmax::<f32>(stream, &cls, nc, &mut index, &mut best)?;
    }
    {
        let best = if d.one_class() { d.cls } else { d.best.read };
        let scores = table.f32_read[best].view();
        let mut partial = table.u64_write[d.partial_first].view_mut();
        let mut out = table.u32_write[d.sel1.write].view_mut();
        runner
            .norm
            .topk(stream, &scores, anchors, k, &mut partial, &mut out)?;
    }
    {
        let cls = table.f32_read[d.cls].view();
        let sel1 = table.u32_read[d.sel1.read].view();
        let mut cand = table.f32_write[d.cand.write].view_mut();
        runner
            .yolo
            .gather_scores(stream, (&cls, &sel1), &mut cand, d.dims)?;
    }
    {
        let scores = table.f32_read[d.cand.read].view();
        let mut partial = table.u64_write[d.partial_second].view_mut();
        let mut out = table.u32_write[d.sel2.write].view_mut();
        runner
            .norm
            .topk(stream, &scores, k * nc, k, &mut partial, &mut out)?;
    }
    let boxes = table.f32_read[d.boxes].view();
    let sel1 = table.u32_read[d.sel1.read].view();
    let sel2 = table.u32_read[d.sel2.read].view();
    let mut rows = table.f32_write[d.rows].view_mut();
    if d.form == RowForm::Oriented {
        let dims = obb::Dims {
            batch: d.dims.batch,
            anchors,
            nc,
            k,
        };
        runner
            .obb()?
            .rows_topk(stream, (&boxes, &sel1, &sel2), dims, &mut rows)?;
        return Ok(());
    }
    runner.yolo.decode_rows(
        stream,
        DecodeInputs {
            boxes: &boxes,
            sel1: &sel1,
            sel2: &sel2,
            levels: d.levels,
        },
        d.dims,
        &mut rows,
    )?;
    Ok(())
}

pub(super) fn avg_pool(
    runner: &Runner,
    table: &mut Table,
    p: &AvgPoolOp,
) -> Result<(), CudaRunError> {
    let src = table.f32_read[p.src.slot].view();
    let mut dst = table.f32_write[p.dst.slot].view_mut();
    runner.yolo.avgpool(
        &runner.stream,
        &p.shape,
        ConvOperand {
            data: &src,
            layout: p.src.layout,
        },
        Target {
            data: &mut dst,
            layout: p.dst.layout,
        },
    )?;
    Ok(())
}

pub(super) fn softmax(
    runner: &Runner,
    table: &mut Table,
    s: &SoftmaxOp,
) -> Result<(), CudaRunError> {
    let x = table.f32_read[s.src].view();
    let mut out = table.f32_write[s.dst].view_mut();
    runner
        .norm
        .softmax::<f32>(&runner.stream, &x, s.d, &mut out)?;
    Ok(())
}

pub(super) fn distribution(
    runner: &Runner,
    table: &mut Table,
    d: &DflOp,
) -> Result<(), CudaRunError> {
    let src = table.f32_read[d.src.slot].view();
    let mut dst = table.f32_write[d.dst.slot].view_mut();
    runner.yolo.dfl(
        &runner.stream,
        &d.shape,
        d.reg_max,
        (
            ConvOperand {
                data: &src,
                layout: d.src.layout,
            },
            Target {
                data: &mut dst,
                layout: d.dst.layout,
            },
        ),
    )?;
    Ok(())
}

pub(super) fn obb_decode(
    runner: &Runner,
    table: &mut Table,
    d: &ObbDecodeOp,
) -> Result<(), CudaRunError> {
    let (dist, angle) = (
        table.f32_read[d.dist].view(),
        table.f32_read[d.angle].view(),
    );
    let mut out = table.f32_write[d.out].view_mut();
    runner.obb()?.decode(
        &runner.stream,
        (&dist, &angle),
        (d.dims, d.levels, d.form),
        &mut out,
    )?;
    Ok(())
}

/// Argmax, suppression, top-k and rows, in the order the host runner computes them.
pub(super) fn obb_nms(
    runner: &Runner,
    table: &mut Table,
    n: &ObbNmsOp,
) -> Result<(), CudaRunError> {
    let (stream, dims) = (&runner.stream, n.dims);
    let obb = runner.obb()?;
    {
        let cls = table.f32_read[n.cls].view();
        let mut index = table.u32_write[n.best_index.write].view_mut();
        let mut best = table.f32_write[n.best.write].view_mut();
        runner
            .norm
            .argmax::<f32>(stream, &cls, dims.nc, &mut index, &mut best)?;
    }
    {
        let boxes = table.f32_read[n.boxes].view();
        let best = table.f32_read[n.best.read].view();
        let class = table.u32_read[n.best_index.read].view();
        let mut masked = table.f32_write[n.masked.write].view_mut();
        obb.suppress(stream, (&boxes, &best, &class), (dims, n.rule), &mut masked)?;
    }
    {
        let scores = table.f32_read[n.masked.read].view();
        let mut partial = table.u64_write[n.partial].view_mut();
        let mut sel = table.u32_write[n.sel.write].view_mut();
        runner.norm.topk(
            stream,
            &scores,
            dims.anchors,
            dims.k,
            &mut partial,
            &mut sel,
        )?;
    }
    let boxes = table.f32_read[n.boxes].view();
    let class = table.u32_read[n.best_index.read].view();
    let sel = table.u32_read[n.sel.read].view();
    let mut rows = table.f32_write[n.rows].view_mut();
    obb.rows_nms(stream, (&boxes, &class, &sel), dims, &mut rows)?;
    Ok(())
}

pub(super) fn box_decode(
    runner: &Runner,
    table: &mut Table,
    d: &BoxDecodeOp,
) -> Result<(), CudaRunError> {
    let dist = table.f32_read[d.dist].view();
    let mut out = table.f32_write[d.out].view_mut();
    runner
        .yolo_nms
        .boxes(&runner.stream, &dist, (d.dims, d.levels), &mut out)?;
    Ok(())
}

pub(super) fn anchor_decode(
    runner: &Runner,
    table: &mut Table,
    a: &AnchorOp,
    weights: &[cudakit::cudarc::driver::CudaView<'_, f32>],
) -> Result<(), CudaRunError> {
    let raw = table.f32_read[a.raw].view();
    // Two outputs of one pool: the buffers differ, so their slots do, and splitting at the larger one
    // hands out both.
    let (low, high) = (a.boxes.min(a.scores), a.boxes.max(a.scores));
    let (head, tail) = table.f32_write.split_at_mut(high);
    let (first, second) = (head[low].view_mut(), tail[0].view_mut());
    let (mut boxes, mut scores) = if a.boxes < a.scores {
        (first, second)
    } else {
        (second, first)
    };
    let (batch, pixels, na, nc) = a.dims;
    runner.anchor()?.decode(
        &runner.stream,
        (&raw, &weights[a.anchors.0 as usize]),
        AnchorDims {
            batch,
            pixels,
            na,
            nc,
            levels: a.levels,
        },
        (&mut boxes, &mut scores),
    )?;
    Ok(())
}

/// Argmax, greedy suppression and rows, in the order the host runner computes them.
pub(super) fn nms(runner: &Runner, table: &mut Table, n: &NmsOp) -> Result<(), CudaRunError> {
    let (stream, dims) = (&runner.stream, n.dims);
    {
        let cls = table.f32_read[n.cls].view();
        let mut index = table.u32_write[n.best_index.write].view_mut();
        let mut best = table.f32_write[n.best.write].view_mut();
        runner
            .norm
            .argmax::<f32>(stream, &cls, n.nc, &mut index, &mut best)?;
    }
    {
        let boxes = table.f32_read[n.boxes].view();
        let best = table.f32_read[n.best.read].view();
        let class = table.u32_read[n.best_index.read].view();
        let mut work = table.f32_write[n.work].view_mut();
        let mut sel = table.u32_write[n.sel.write].view_mut();
        let guard = runner
            .suppression
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let params = guard.slice(0..dims.batch * SuppressParams::WORDS);
        runner.yolo_nms.suppress(
            stream,
            (&boxes, &best, &class, &params),
            (dims, n.scaling),
            (&mut work, &mut sel),
        )?;
    }
    let boxes = table.f32_read[n.boxes].view();
    let class = table.u32_read[n.best_index.read].view();
    let extra = table.f32_read[n.extra].view();
    let sel = table.u32_read[n.sel.read].view();
    let mut out = table.f32_write[n.out].view_mut();
    runner
        .yolo_nms
        .rows(stream, (&boxes, &class, &extra, &sel), dims, &mut out)?;
    Ok(())
}
