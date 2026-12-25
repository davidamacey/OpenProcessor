//! The steps of the segmentation and pose heads (card P4.1, K11), Ultralytics 8.4.220:
//!
//! - [`ConvT2`]: the prototype head's 2x transposed convolution (`Proto.upsample`);
//! - [`RowsExtra`]: the one-to-one rows with the mask coefficients or decoded keypoints of the same
//!   anchor beside them (`Detect.postprocess` gathers `extra` with the box), written into the
//!   answer's rows;
//! - [`Keypoints`]: `Pose.kpts_decode` / `Pose26.kpts_decode` of every anchor;
//! - [`Masks`]: `process_mask(..., upsample=True)`: coefficients times prototypes, bilinear resize,
//!   `> 0`, crop to the box, packed `uint8` four to a word into the answer's rows.
//!
//! The answer of a segmentation model is one buffer, `k` rows of `6 + nm` values followed by the
//! packed masks of the row (`[x1, y1, x2, y2, score, class, coefficients.., mask words..]`), so the
//! program keeps its one output; a pose answer is `k` rows of `6 + nk`.

use super::{BufferDesc, BufferId, Conv, ConvKind, Program, ProgramError, View, WeightId};
use crate::shape::{Activation, KeypointForm, Levels};

/// A transposed convolution with kernel and stride 2 and no padding: `weight` is `[tap][oc][wc]`
/// with `tap = a * 2 + b`, `bias` `dst.c` values; the output is twice the input's size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvT2 {
    /// The input, `in_hw` pixels.
    pub src: View,
    /// The output, `2 * in_hw` pixels.
    pub dst: View,
    /// The weights `[4][oc][wc]`.
    pub weight: WeightId,
    /// The bias.
    pub bias: WeightId,
    /// The weights' input-channel stride.
    pub wc: usize,
    /// Input height and width.
    pub in_hw: (usize, usize),
}

/// The one-to-one rows with `e` extra columns: `rows6` `[k][6]` (the end-to-end decode's rows) and
/// `extra` `[anchors][e]` through the decode's two selections into `out`'s columns `0..6 + e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsExtra {
    /// The decode's rows.
    pub rows6: BufferId,
    /// The first selection (`(id, bits)` words, `2k`).
    pub sel1: BufferId,
    /// The second selection.
    pub sel2: BufferId,
    /// The extras per anchor, `[anchors][e]`.
    pub extra: BufferId,
    /// The answer's rows: `k` pixels of `6 + e` channels at the buffer's first column.
    pub out: View,
    /// Anchors per image.
    pub anchors: usize,
    /// Classes.
    pub nc: usize,
    /// Rows kept.
    pub k: usize,
    /// Extra columns.
    pub e: usize,
}

/// The keypoint decode of every anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoints {
    /// The raw values `[anchors][nk]`.
    pub raw: BufferId,
    /// The decoded values `[anchors][nk]`.
    pub out: BufferId,
    /// Anchors per image.
    pub anchors: usize,
    /// Values per anchor: keypoints times `dims`.
    pub nk: usize,
    /// Values per keypoint: 2, or 3 with the visibility.
    pub dims: usize,
    /// The decode of the head's family.
    pub form: KeypointForm,
    /// The three levels.
    pub levels: Levels,
}

/// Instance masks of the answer's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Masks {
    /// The prototypes, `proto_hw` pixels of `nm` channels.
    pub protos: View,
    /// The answer's rows: `k` pixels of `6 + nm` channels (box, score, class, coefficients).
    pub rows: View,
    /// The logits of every mask at prototype resolution, `[k][proto pixels]`.
    pub logits: BufferId,
    /// The packed masks, `k` pixels of `ceil(out pixels / 4)` words, the columns after `rows`.
    pub out: View,
    /// Prototype height and width.
    pub proto_hw: (usize, usize),
    /// Mask height and width (the network input).
    pub out_hw: (usize, usize),
    /// Rows.
    pub k: usize,
    /// Prototypes and coefficients.
    pub nm: usize,
}

impl ConvT2 {
    /// Why the tensor-core form ([`crate::shape::ConvT2Products`]) cannot take this step of a
    /// program with `buffers`, else `None`. Its kernel reads and writes 16-byte rows, takes an
    /// input row as an image of one row (so an image of the source is this map and no more) and has
    /// one stride for the whole destination (so the destination buffer is exactly this output).
    pub(super) fn tensor_core_refusal(&self, buffers: &[BufferDesc]) -> Option<&'static str> {
        let pixels = self.in_hw.0 * self.in_hw.1;
        let desc = |view: View| buffers.get(view.buf.0 as usize);
        let rows_of_eight = [self.src.c, self.wc, self.dst.c]
            .iter()
            .all(|n| n.is_multiple_of(8));
        let dense = self.src.row_off == 0 && desc(self.src).is_some_and(|b| b.rows == pixels);
        let whole = self.dst.c_off == 0
            && self.dst.row_off == 0
            && desc(self.dst).is_some_and(|b| b.rows == 4 * pixels && b.c == self.dst.c);
        [
            (
                rows_of_eight,
                "reads and writes a multiple of 8 channels, with such a weight stride",
            ),
            (dense, "reads a buffer of exactly its input's rows"),
            (
                whole,
                "writes a buffer of exactly its output, not a range of a wider one",
            ),
        ]
        .into_iter()
        .find_map(|(holds, reason)| (!holds).then_some(reason))
    }

    /// The 1 x 1 convolution of the images' own pixels with this step's operands: what the tile
    /// rule is asked about, since the launches' rows are the batch times the input pixels.
    pub(super) fn tile_conv(&self) -> Conv {
        Conv {
            kind: ConvKind::Dense,
            src: self.src,
            dst: self.dst,
            residual: None,
            weight: self.weight,
            bias: self.bias,
            wc: self.wc,
            k: 1,
            stride: 1,
            pad: 0,
            act: Activation::None,
            in_hw: self.in_hw,
        }
    }
}

impl Masks {
    /// The words of one mask.
    #[must_use]
    pub const fn words(out_hw: (usize, usize)) -> usize {
        (out_hw.0 * out_hw.1).div_ceil(4)
    }
}

impl Program {
    pub(super) fn check_convt2(&self, step: usize, t: &ConvT2) -> Result<(), ProgramError> {
        let (h, w) = t.in_hw;
        self.check_view(step, t.src, h * w)?;
        self.check_view(step, t.dst, 4 * h * w)?;
        self.check_weight(step, t.weight, 4 * t.dst.c * t.wc)?;
        self.check_weight(step, t.bias, t.dst.c)?;
        if h == 0 || w == 0 || t.wc < t.src.c {
            return Err(ProgramError::Geometry {
                step,
                reason: "a transposed convolution reads a non-empty map with a channel stride of its channels",
            });
        }
        Ok(())
    }

    pub(super) fn check_rows_extra(&self, step: usize, r: &RowsExtra) -> Result<(), ProgramError> {
        for (id, rows, c) in [
            (r.rows6, r.k, 6),
            (r.sel1, 2 * r.k, 1),
            (r.sel2, 2 * r.k, 1),
            (r.extra, r.anchors, r.e),
        ] {
            self.check_shape(step, (id, rows, c))?;
        }
        self.check_view(step, r.out, r.k)?;
        if r.out.c != 6 + r.e || r.out.c_off != 0 || r.out.row_off != 0 || r.k == 0 || r.nc == 0 {
            return Err(ProgramError::Geometry {
                step,
                reason: "the answer's rows start at its first column and hold 6 + e values",
            });
        }
        Ok(())
    }

    pub(super) fn check_keypoints(&self, step: usize, k: &Keypoints) -> Result<(), ProgramError> {
        self.check_shape(step, (k.raw, k.anchors, k.nk))?;
        self.check_shape(step, (k.out, k.anchors, k.nk))?;
        if !(2..=3).contains(&k.dims) || k.nk == 0 || !k.nk.is_multiple_of(k.dims) {
            return Err(ProgramError::Geometry {
                step,
                reason: "keypoints have 2 or 3 values each",
            });
        }
        if k.levels.offsets[2] >= k.anchors {
            return Err(ProgramError::Geometry {
                step,
                reason: "the decode's levels do not fit its anchors",
            });
        }
        Ok(())
    }

    pub(super) fn check_masks(&self, step: usize, m: &Masks) -> Result<(), ProgramError> {
        let texels = m.proto_hw.0 * m.proto_hw.1;
        self.check_view(step, m.protos, texels)?;
        self.check_view(step, m.rows, m.k)?;
        self.check_view(step, m.out, m.k)?;
        self.check_shape(step, (m.logits, m.k, texels))?;
        let bad = |reason| Err(ProgramError::Geometry { step, reason });
        if m.protos.c != m.nm || m.rows.c != 6 + m.nm || m.rows.c_off != 0 || m.rows.row_off != 0 {
            return bad("the masks read nm prototypes and the rows' 6 + nm columns");
        }
        let after_rows = m.rows.c_off + m.rows.c;
        if m.out.buf != m.rows.buf
            || m.out.c_off != after_rows
            || m.out.c != Masks::words(m.out_hw)
            || m.out.row_off != 0
        {
            return bad("the packed masks follow the rows' columns in the same buffer");
        }
        if texels == 0 || m.out_hw.0 == 0 || m.out_hw.1 == 0 || m.k == 0 {
            return bad("an empty mask geometry");
        }
        Ok(())
    }
}
