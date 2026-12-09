//! The ops of the classification tail and the oriented-box head, and their lowering: a program's
//! [`GlobalPool`], [`Softmax`], [`Dfl`], [`ObbDecode`] and [`ObbNms`] steps as the launches the
//! device runner makes (see [`super::lower`] for the spans and operands they share with the other ops).

use super::lower::{LowerError, Operand, Places, Pools, Rw, Span, operand, whole_buffer};
use crate::kernels::norm::TopkSizes;
use crate::kernels::obb::Dims as ObbDims;
use crate::net::heads::{Dfl, GlobalPool, ObbDecode, ObbNms, Softmax};
use crate::shape::{AngleForm, Levels, MapShape, Suppress};

/// The mean of a map's pixels per channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvgPoolOp {
    /// The input map.
    pub shape: MapShape,
    /// The input view.
    pub src: Operand,
    /// The output view, one pixel.
    pub dst: Operand,
}

/// Softmax over the rows of two whole buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftmaxOp {
    /// Channels of a row.
    pub d: usize,
    /// The input, index into the `f32` read pool.
    pub src: usize,
    /// The output, index into the `f32` write pool.
    pub dst: usize,
}

/// The distribution-focal decode of the box channels of `shape.h` anchors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DflOp {
    /// Anchors as `h` pixels of `4 * reg_max` channels.
    pub shape: MapShape,
    /// Bins per side.
    pub reg_max: usize,
    /// The input view.
    pub src: Operand,
    /// The output view, four channels.
    pub dst: Operand,
}

/// The oriented-box decode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObbDecodeOp {
    /// Images and anchors.
    pub dims: ObbDims,
    /// The three levels.
    pub levels: Levels,
    /// The angle's form.
    pub form: AngleForm,
    /// The side distances (`f32` read pool).
    pub dist: usize,
    /// The raw angles (`f32` read pool).
    pub angle: usize,
    /// The boxes (`f32` write pool).
    pub out: usize,
}

/// Rotated Fast-NMS: argmax, suppression, top-k, rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObbNmsOp {
    /// Images, anchors, classes and rows kept.
    pub dims: ObbDims,
    /// The score floor, overlap threshold and class rule.
    pub rule: Suppress,
    /// The class probabilities (`f32` read pool).
    pub cls: usize,
    /// The decoded boxes (`f32` read pool).
    pub boxes: usize,
    /// The best probability per anchor (`f32` pools).
    pub best: Rw,
    /// The best class per anchor (`u32` pools).
    pub best_index: Rw,
    /// The suppression's output (`f32` pools).
    pub masked: Rw,
    /// The top-k's keys (`u64` write pool).
    pub partial: usize,
    /// The selection (`u32` pools).
    pub sel: Rw,
    /// The rows (`f32` write pool).
    pub rows: usize,
}

pub(super) fn avg_pool(at: &Places<'_>, pools: &mut Pools, p: &GlobalPool) -> AvgPoolOp {
    AvgPoolOp {
        shape: MapShape {
            batch: at.batch,
            h: p.in_hw.0,
            w: p.in_hw.1,
            c: p.src.c,
        },
        src: operand(at, &mut pools.f32_read, p.src),
        dst: operand(at, &mut pools.f32_write, p.dst),
    }
}

pub(super) fn softmax(
    at: &Places<'_>,
    pools: &mut Pools,
    step: usize,
    s: &Softmax,
) -> Result<SoftmaxOp, LowerError> {
    whole_buffer(at, step, s.src, s.rows)?;
    whole_buffer(at, step, s.dst, s.rows)?;
    Ok(SoftmaxOp {
        d: s.src.c,
        src: pools.f32_read.slot(at.view(s.src)),
        dst: pools.f32_write.slot(at.view(s.dst)),
    })
}

pub(super) fn dfl(at: &Places<'_>, pools: &mut Pools, d: &Dfl) -> DflOp {
    DflOp {
        shape: MapShape {
            batch: at.batch,
            h: d.pixels,
            w: 1,
            c: d.src.c,
        },
        reg_max: d.reg_max,
        src: operand(at, &mut pools.f32_read, d.src),
        dst: operand(at, &mut pools.f32_write, d.dst),
    }
}

pub(super) fn obb_decode(at: &Places<'_>, pools: &mut Pools, d: &ObbDecode) -> ObbDecodeOp {
    ObbDecodeOp {
        dims: ObbDims {
            batch: at.batch,
            anchors: d.anchors,
            nc: 0,
            k: 0,
        },
        levels: d.levels,
        form: d.form,
        dist: pools.f32_read.slot(at.whole(d.dist)),
        angle: pools.f32_read.slot(at.whole(d.angle)),
        out: pools.f32_write.slot(at.whole(d.out)),
    }
}

pub(super) fn obb_nms(
    at: &Places<'_>,
    pools: &mut Pools,
    n: &ObbNms,
) -> Result<ObbNmsOp, LowerError> {
    let b = &n.buffers;
    let keys = TopkSizes::new(at.batch, n.anchors, n.k)
        .map_err(|e| LowerError::Plan(e.to_string()))?
        .partial;
    let scratch = at.whole(b.scratch);
    if keys as u64 * 8 > scratch.len as u64 * 4 {
        return Err(LowerError::Plan(format!(
            "the suppression's scratch buffer holds {} bytes, its top-k keys need {}",
            scratch.len * 4,
            keys * 8
        )));
    }
    let rw_f32 = |pools: &mut Pools, id| Rw {
        write: pools.f32_write.slot(at.whole(id)),
        read: pools.f32_read.slot(at.whole(id)),
    };
    let rw_u32 = |pools: &mut Pools, id| Rw {
        write: pools.u32_write.slot(at.whole(id)),
        read: pools.u32_read.slot(at.whole(id)),
    };
    Ok(ObbNmsOp {
        dims: ObbDims {
            batch: at.batch,
            anchors: n.anchors,
            nc: n.nc,
            k: n.k,
        },
        rule: n.rule,
        cls: pools.f32_read.slot(at.whole(n.cls)),
        boxes: pools.f32_read.slot(at.whole(n.boxes)),
        best: rw_f32(pools, b.best),
        best_index: rw_u32(pools, b.best_index),
        masked: rw_f32(pools, b.masked),
        partial: pools.u64_write.slot(Span {
            byte: scratch.byte,
            len: keys,
        }),
        sel: rw_u32(pools, b.sel),
        rows: pools.f32_write.slot(at.whole(b.rows)),
    })
}
