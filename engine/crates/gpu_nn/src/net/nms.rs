//! The steps of the axis-aligned NMS of the YOLO11 heads (card P4.1, K10), Ultralytics 8.4.220
//! `engine/exporter.py` `NMSModel`: [`BoxDecode`] turns the side distances of every anchor into boxes,
//! [`Nms`] takes each anchor's best class, runs the greedy suppression and writes the kept rows
//! `[x1, y1, x2, y2, score, class, extras..]` (best first, zero padded to `k`) into the answer.

use super::{BufferId, Program, ProgramError, View};
use crate::shape::{AnchorLevels, Scaling, Suppress};

/// `[x1, y1, x2, y2]` of every anchor from its four side distances (`yolo_boxes_f32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxDecode {
    /// Side distances `[anchors][4]`.
    pub dist: BufferId,
    /// The boxes `[anchors][4]`, in input pixels.
    pub out: BufferId,
    /// Anchors per image.
    pub anchors: usize,
    /// The levels, three or four.
    pub levels: AnchorLevels,
}

/// The buffers of [`Nms`] besides its inputs and its answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmsBuffers {
    /// Per-anchor best class probability `[anchors][1]`.
    pub best: BufferId,
    /// Per-anchor index of that class, `u32` words `[anchors][1]`.
    pub best_index: BufferId,
    /// The suppression's working scores `[anchors][1]`: a live candidate's score, `-inf` otherwise.
    pub work: BufferId,
    /// The kept anchors, `(id, bits)` words `[2k][1]`.
    pub sel: BufferId,
}

/// Greedy NMS and the rows of the kept anchors: class probabilities `cls` `[anchors][nc]` and decoded
/// boxes `boxes` `[anchors][4]` (`non_max_suppression`'s inputs as `NMSModel` gets them).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nms {
    /// The class probabilities, anchors level by level.
    pub cls: BufferId,
    /// The decoded boxes.
    pub boxes: BufferId,
    /// The values each row carries after its six (mask coefficients, decoded keypoints), `[anchors][e]`.
    pub extra: Option<BufferId>,
    /// Classes.
    pub nc: usize,
    /// Anchors per image.
    pub anchors: usize,
    /// Rows kept, `min(300, anchors)`.
    pub k: usize,
    /// Extra columns; zero exactly when `extra` is `None`.
    pub e: usize,
    /// The score floor, the overlap threshold and the class rule.
    pub rule: Suppress,
    /// How a box is scaled for the overlap.
    pub scaling: Scaling,
    /// The step's own buffers.
    pub buffers: NmsBuffers,
    /// The answer's rows: `k` pixels of `6 + e` channels from the buffer's first column.
    pub out: View,
}

impl Program {
    pub(super) fn check_box_decode(&self, step: usize, d: &BoxDecode) -> Result<(), ProgramError> {
        self.check_shape(step, (d.dist, d.anchors, 4))?;
        self.check_shape(step, (d.out, d.anchors, 4))?;
        let l = &d.levels;
        if l.count == 0 || l.count > l.widths.len() || l.offsets[l.count - 1] >= d.anchors {
            return Err(ProgramError::Geometry {
                step,
                reason: "the decode's levels do not fit its anchors",
            });
        }
        Ok(())
    }

    pub(super) fn check_nms(&self, step: usize, n: &Nms) -> Result<(), ProgramError> {
        let b = &n.buffers;
        self.check_shape(step, (n.cls, n.anchors, n.nc))?;
        self.check_shape(step, (n.boxes, n.anchors, 4))?;
        for (id, rows, c) in [
            (b.best, n.anchors, 1),
            (b.best_index, n.anchors, 1),
            (b.work, n.anchors, 1),
            (b.sel, 2 * n.k, 1),
        ] {
            self.check_shape(step, (id, rows, c))?;
        }
        match n.extra {
            Some(extra) if n.e > 0 => self.check_shape(step, (extra, n.anchors, n.e))?,
            None if n.e == 0 => {}
            _ => {
                return Err(ProgramError::Geometry {
                    step,
                    reason: "the extras are present exactly when they have columns",
                });
            }
        }
        self.check_view(step, n.out, n.k)?;
        if n.out.c != 6 + n.e || n.out.c_off != 0 || n.out.row_off != 0 {
            return Err(ProgramError::Geometry {
                step,
                reason: "the answer's rows start at its first column and hold 6 + e values",
            });
        }
        let fraction = |v: f32| (0.0..=1.0).contains(&v);
        if n.k == 0
            || n.k > n.anchors
            || !fraction(n.rule.conf)
            || !fraction(n.rule.iou)
            || n.scaling.size <= 0.0
            || n.scaling.multiplier <= 0.0
        {
            return Err(ProgramError::Geometry {
                step,
                reason: "the suppression's rows, floor, threshold or scaling are out of range",
            });
        }
        Ok(())
    }
}
