//! The op of the anchor decode and its lowering: a program's [`AnchorDecode`] step as the launch the device
//! runner makes (see [`super::lower`] for the places and pools it shares with the other ops).

use super::lower::{Places, Pools};
use crate::net::WeightId;
use crate::net::anchor::AnchorDecode;
use crate::shape::AnchorLevels;

/// The anchor decode: `anchor_decode_f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorOp {
    /// Images, pixels, anchors per pixel and classes.
    pub dims: (usize, usize, usize, usize),
    /// The levels.
    pub levels: AnchorLevels,
    /// The convolution outputs after the sigmoid (`f32` read pool).
    pub raw: usize,
    /// The anchors in input pixels.
    pub anchors: WeightId,
    /// The boxes (`f32` write pool).
    pub boxes: usize,
    /// The class scores (`f32` write pool).
    pub scores: usize,
}

pub(super) fn anchor_decode(at: &Places<'_>, pools: &mut Pools, d: &AnchorDecode) -> AnchorOp {
    AnchorOp {
        dims: (at.batch, d.pixels, d.na, d.nc),
        levels: d.levels,
        raw: pools.f32_read.slot(at.whole(d.raw)),
        anchors: d.anchors,
        boxes: pools.f32_write.slot(at.whole(d.boxes)),
        scores: pools.f32_write.slot(at.whole(d.scores)),
    }
}
