//! The steps of the classification tail and the oriented-box head (card P4.1): a global average
//! pool, a softmax over channels, the DFL decode as a step of its own, the oriented-box decode and
//! the rotated suppression. The classification head is `Conv` (the conv steps), [`GlobalPool`],
//! the `Linear` step and [`Softmax`] (Ultralytics 8.4.220 `nn/modules/head.py` `Classify.forward`);
//! the oriented-box head writes flat anchor buffers like the detection head, then [`Dfl`] (YOLO11
//! only), [`ObbDecode`] and either the end-to-end [`super::Decode`] with oriented rows or
//! [`ObbNms`].

use super::{BufferId, Program, ProgramError, View};
use crate::shape::{AngleForm, Levels, Suppress};

/// The mean of each image's `in_hw` pixels per channel, written as one pixel (`yolo_avgpool_f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalPool {
    /// The input, `in_hw` pixels.
    pub src: View,
    /// The output, one pixel of the same channels.
    pub dst: View,
    /// Input height and width.
    pub in_hw: (usize, usize),
}

/// Softmax over the channels of each of `rows` tokens (`norm_softmax_f32`); both views are whole
/// buffers, as the kernel takes contiguous rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Softmax {
    /// The logits.
    pub src: View,
    /// The probabilities, the same channels.
    pub dst: View,
    /// Tokens per image.
    pub rows: usize,
}

/// The distribution-focal decode of `pixels` anchors: `4 * reg_max` raw channels to four expected
/// distances (`yolo_dfl_f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dfl {
    /// The raw box channels.
    pub src: View,
    /// Four channels.
    pub dst: View,
    /// Anchors per image.
    pub pixels: usize,
    /// Bins per side.
    pub reg_max: usize,
}

/// The oriented-box decode of every anchor (`obb_decode_f32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObbDecode {
    /// Side distances `[anchors][4]`.
    pub dist: BufferId,
    /// The raw angle `[anchors][1]`.
    pub angle: BufferId,
    /// The boxes `[anchors][5]`: `x, y, w, h, angle`.
    pub out: BufferId,
    /// Anchors per image.
    pub anchors: usize,
    /// The three levels.
    pub levels: Levels,
    /// The angle's form.
    pub form: AngleForm,
}

/// The buffers of [`ObbNms`] besides its two inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObbNmsBuffers {
    /// Per-anchor best class probability `[anchors][1]`.
    pub best: BufferId,
    /// Per-anchor index of that class, `u32` words `[anchors][1]`.
    pub best_index: BufferId,
    /// The suppression's output `[anchors][1]`: the best score of a survivor, zero otherwise.
    pub masked: BufferId,
    /// The top-k over it, `(id, bits)` words `[2k][1]`.
    pub sel: BufferId,
    /// Scratch of the top-k (device runner): `u64` keys as word pairs.
    pub scratch: BufferId,
    /// The rows `[k][7]`.
    pub rows: BufferId,
}

/// Rotated Fast-NMS and the rows of the survivors: class probabilities `cls` `[anchors][nc]` and
/// decoded boxes `boxes` `[anchors][5]` to rows `[x, y, w, h, score, class, angle]`, best first,
/// zero padded to `k` (`non_max_suppression(rotated=True)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObbNms {
    /// The class probabilities, anchors level by level.
    pub cls: BufferId,
    /// The decoded boxes.
    pub boxes: BufferId,
    /// Classes.
    pub nc: usize,
    /// Anchors per image.
    pub anchors: usize,
    /// Rows kept, `min(300, anchors)`.
    pub k: usize,
    /// The score floor, the overlap threshold and the class rule.
    pub rule: Suppress,
    /// The step's own buffers.
    pub buffers: ObbNmsBuffers,
}

impl Program {
    pub(super) fn check_shape(
        &self,
        step: usize,
        (id, rows, c): (BufferId, usize, usize),
    ) -> Result<(), ProgramError> {
        let have = self.buffer(step, id)?;
        if have.rows == rows && have.c == c {
            Ok(())
        } else {
            Err(ProgramError::Geometry {
                step,
                reason: "a buffer of the step has the wrong size",
            })
        }
    }

    pub(super) fn check_global_pool(
        &self,
        step: usize,
        p: &GlobalPool,
    ) -> Result<(), ProgramError> {
        self.check_view(step, p.src, p.in_hw.0 * p.in_hw.1)?;
        self.check_view(step, p.dst, 1)?;
        if p.src.c != p.dst.c {
            return Err(ProgramError::Geometry {
                step,
                reason: "a pool keeps its channels",
            });
        }
        Ok(())
    }

    pub(super) fn check_softmax(&self, step: usize, s: &Softmax) -> Result<(), ProgramError> {
        self.check_view(step, s.src, s.rows)?;
        self.check_view(step, s.dst, s.rows)?;
        if s.src.c != s.dst.c {
            return Err(ProgramError::Geometry {
                step,
                reason: "a softmax keeps its channels",
            });
        }
        Ok(())
    }

    pub(super) fn check_dfl(&self, step: usize, d: &Dfl) -> Result<(), ProgramError> {
        self.check_view(step, d.src, d.pixels)?;
        self.check_view(step, d.dst, d.pixels)?;
        if d.reg_max < 2 || d.src.c != 4 * d.reg_max || d.dst.c != 4 {
            return Err(ProgramError::Geometry {
                step,
                reason: "a DFL reads 4 * reg_max channels (reg_max above 1) and writes 4",
            });
        }
        Ok(())
    }

    pub(super) fn check_obb_decode(&self, step: usize, d: &ObbDecode) -> Result<(), ProgramError> {
        self.check_shape(step, (d.dist, d.anchors, 4))?;
        self.check_shape(step, (d.angle, d.anchors, 1))?;
        self.check_shape(step, (d.out, d.anchors, 5))?;
        if d.levels.offsets[2] >= d.anchors {
            return Err(ProgramError::Geometry {
                step,
                reason: "the decode's levels do not fit its anchors",
            });
        }
        Ok(())
    }

    pub(super) fn check_obb_nms(&self, step: usize, n: &ObbNms) -> Result<(), ProgramError> {
        let b = &n.buffers;
        self.check_shape(step, (n.cls, n.anchors, n.nc))?;
        self.check_shape(step, (n.boxes, n.anchors, 5))?;
        for (id, rows, c) in [
            (b.best, n.anchors, 1),
            (b.best_index, n.anchors, 1),
            (b.masked, n.anchors, 1),
            (b.sel, 2 * n.k, 1),
            (b.rows, n.k, 7),
        ] {
            self.check_shape(step, (id, rows, c))?;
        }
        self.buffer(step, b.scratch)?;
        let fraction = |v: f32| (0.0..=1.0).contains(&v);
        if n.k == 0 || n.k > n.anchors || !fraction(n.rule.conf) || !fraction(n.rule.iou) {
            return Err(ProgramError::Geometry {
                step,
                reason: "the suppression's rows, floor or threshold are out of range",
            });
        }
        Ok(())
    }
}
