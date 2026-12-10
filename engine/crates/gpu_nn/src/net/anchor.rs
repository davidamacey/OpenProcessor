//! The anchor decode of the original `YOLOv5` head (`anchor_decode_f32`): a program's [`AnchorDecode`] step
//! turns the sigmoid of the head's convolutions into boxes and class scores for the shared [`super::nms::Nms`].

use super::{BufferId, Program, ProgramError, WeightId};
use crate::shape::AnchorLevels;

/// Every anchor's box `[x1, y1, x2, y2]` and class scores (objectness times class) from `raw`
/// `[pixels][na * (5 + nc)]`, the sigmoid of the head's convolution levels one after another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorDecode {
    /// The convolution outputs after the sigmoid, one row per pixel of every level.
    pub raw: BufferId,
    /// The anchors `[levels][na][2]` in input pixels (a weight).
    pub anchors: WeightId,
    /// The boxes `[pixels * na][4]`, in input pixels.
    pub boxes: BufferId,
    /// The class scores `[pixels * na][nc]`.
    pub scores: BufferId,
    /// Pixels of every level together.
    pub pixels: usize,
    /// Anchors per pixel.
    pub na: usize,
    /// Classes.
    pub nc: usize,
    /// The levels.
    pub levels: AnchorLevels,
}

impl Program {
    pub(super) fn check_anchor_decode(
        &self,
        step: usize,
        d: &AnchorDecode,
    ) -> Result<(), ProgramError> {
        let bad = |reason| ProgramError::Geometry { step, reason };
        let l = &d.levels;
        if d.pixels == 0 || d.na == 0 || d.nc == 0 || l.count == 0 || l.count > l.widths.len() {
            return Err(bad(
                "an anchor decode over an empty shape or too many levels",
            ));
        }
        let live = &l.offsets[..l.count];
        if live[0] != 0 || live.windows(2).any(|w| w[0] >= w[1]) || live[l.count - 1] >= d.pixels {
            return Err(bad("the decode's levels do not fit its pixels"));
        }
        self.check_shape(step, (d.raw, d.pixels, d.na * (d.nc + 5)))?;
        self.check_shape(step, (d.boxes, d.pixels * d.na, 4))?;
        self.check_shape(step, (d.scores, d.pixels * d.na, d.nc))?;
        self.check_weight(step, d.anchors, l.count * d.na * 2)
    }
}
