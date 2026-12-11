//! The ops of the axis-aligned NMS (card P4.1, K10) and their lowering: a program's [`BoxDecode`] and
//! [`Nms`] steps as the launches the device runner makes (see [`super::lower`] for the spans and
//! operands they share with the other ops).

use super::lower::{Places, Pools, Rw};
use crate::kernels::yolo::NmsDims;
use crate::net::nms::{BoxDecode, Nms};
use crate::shape::{AnchorLevels, Scaling};

/// The box decode of every anchor: `yolo_boxes_f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxDecodeOp {
    /// Images and anchors.
    pub dims: (usize, usize),
    /// The three or four levels.
    pub levels: AnchorLevels,
    /// The side distances (`f32` read pool).
    pub dist: usize,
    /// The boxes (`f32` write pool).
    pub out: usize,
}

/// Greedy NMS: arg-max, `yolo_nms_f32`, `yolo_rows_nms_f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NmsOp {
    /// Images, anchors, classes, rows kept, extras and the answer row's width.
    pub dims: NmsDims,
    /// Classes (the arg-max's row width).
    pub nc: usize,
    /// How a box is scaled for the overlap. The score floor, overlap threshold, class rule and row
    /// limit are not part of the op: the kernel reads them per image from the runner's suppression
    /// buffer ([`super::Runner::set_suppression`]), whose defaults are the program's own
    /// ([`crate::net::Program::suppression`]).
    pub scaling: Scaling,
    /// The class probabilities (`f32` read pool).
    pub cls: usize,
    /// The decoded boxes (`f32` read pool).
    pub boxes: usize,
    /// The extras (`f32` read pool); the boxes' slot when there are none, which the rows kernel never reads.
    pub extra: usize,
    /// The best probability per anchor (`f32` pools).
    pub best: Rw,
    /// The best class per anchor (`u32` pools).
    pub best_index: Rw,
    /// The suppression's working scores (`f32` write pool).
    pub work: usize,
    /// The selection (`u32` pools).
    pub sel: Rw,
    /// The answer's rows from their first column (`f32` write pool).
    pub out: usize,
}

pub(super) fn box_decode(at: &Places<'_>, pools: &mut Pools, d: &BoxDecode) -> BoxDecodeOp {
    BoxDecodeOp {
        dims: (at.batch, d.anchors),
        levels: d.levels,
        dist: pools.f32_read.slot(at.whole(d.dist)),
        out: pools.f32_write.slot(at.whole(d.out)),
    }
}

pub(super) fn nms(at: &Places<'_>, pools: &mut Pools, n: &Nms) -> NmsOp {
    let b = &n.buffers;
    let rw_f32 = |pools: &mut Pools, id| Rw {
        write: pools.f32_write.slot(at.whole(id)),
        read: pools.f32_read.slot(at.whole(id)),
    };
    let rw_u32 = |pools: &mut Pools, id| Rw {
        write: pools.u32_write.slot(at.whole(id)),
        read: pools.u32_read.slot(at.whole(id)),
    };
    NmsOp {
        dims: NmsDims {
            batch: at.batch,
            anchors: n.anchors,
            k: n.k,
            e: n.e,
            stride: at.desc(n.out.buf).c,
        },
        nc: n.nc,
        scaling: n.scaling,
        cls: pools.f32_read.slot(at.whole(n.cls)),
        boxes: pools.f32_read.slot(at.whole(n.boxes)),
        extra: pools.f32_read.slot(at.whole(n.extra.unwrap_or(n.boxes))),
        best: rw_f32(pools, b.best),
        best_index: rw_u32(pools, b.best_index),
        work: pools.f32_write.slot(at.whole(b.work)),
        sel: rw_u32(pools, b.sel),
        out: pools.f32_write.slot(at.whole(n.out.buf)),
    }
}
