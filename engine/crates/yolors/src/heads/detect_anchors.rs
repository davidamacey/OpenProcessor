//! The anchor-based detection head of the original `YOLOv5` (yolov5 v7.0 `models/yolo.py` `Detect`), served with
//! the same NMS as the other one-to-many heads, class-wise or class-agnostic as the manifest says (kernel K10).
//!
//! Per level a plain 1x1 convolution (`model.<i>.m.<l>`) to `na * (5 + nc)` channels with the sigmoid fused,
//! written into the level's rows of one flat buffer; then the anchor decode (`anchor_decode_f32`: the box
//! `xy = (2 s + cell - 0.5) * stride`, `wh = (2 s)^2 * anchor`, the class scores objectness times class
//! probability) and the greedy NMS, rows `[x1, y1, x2, y2, score, class]` best first, zero padded to 300. The
//! anchors are a tensor of the checkpoint (`model.<i>.anchors`, `[levels][na][2]`, input pixels).

use gpu_nn::net::anchor::AnchorDecode;
use gpu_nn::net::{Step, View};
use gpu_nn::shape::{Activation, AnchorLevels};

use super::MAX_DET;
use super::branches::{flat, plain_1x1, suppress_rows};
use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Spec};

/// The most levels the anchor decode reads (P3 to P6).
const MAX_LEVELS: usize = 4;

/// The head's lowering: a convolution per level, the anchor decode and the suppression.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head over no level or more than four, or one with no suppression recipe;
/// [`SpecError::Live`] when the manifest's strides are not the layers'.
pub fn lower(
    mut lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (index, layer, na): (usize, &Layer, usize),
) -> Result<Lowered, SpecError> {
    let levels: Vec<Map> = layer.from.iter().map(|f| values[*f]).collect();
    if levels.is_empty() || levels.len() > MAX_LEVELS || na == 0 {
        return Err(SpecError::NotBuilt(format!(
            "an anchor head over {} levels with {na} anchors",
            levels.len()
        )));
    }
    let net = lw.input_size();
    let strides: Vec<usize> = levels.iter().map(|m| net.0 / m.hw.0).collect();
    if !spec.strides.is_empty() && spec.strides != strides {
        return Err(SpecError::Live(format!(
            "the head's strides are {:?} but the layers give {strides:?} at input {}x{}",
            spec.strides, net.0, net.1
        )));
    }
    let nc = spec.class_names.len();
    let pixels: usize = levels.iter().map(|m| m.hw.0 * m.hw.1).sum();
    let raw = lw.buffer(pixels, na * (nc + 5));
    let mut anchor_levels = AnchorLevels {
        count: levels.len(),
        widths: [0; MAX_LEVELS],
        offsets: [0; MAX_LEVELS],
        strides: [0.0; MAX_LEVELS],
    };
    let mut row_off = 0;
    for (l, x) in levels.iter().enumerate() {
        let dst = flat(raw, na * (nc + 5), row_off, x.hw);
        plain_1x1(
            &mut lw,
            &format!("model.{index}.m.{l}"),
            *x,
            dst,
            Activation::Sigmoid,
        );
        anchor_levels.widths[l] = x.hw.1;
        anchor_levels.offsets[l] = row_off;
        anchor_levels.strides[l] = strides[l] as f32;
        row_off += x.hw.0 * x.hw.1;
    }
    let anchors = lw.table(&format!("model.{index}.anchors"), vec![levels.len(), na, 2]);
    let (boxes, scores) = (lw.buffer(pixels * na, 4), lw.buffer(pixels * na, nc));
    lw.step(Step::AnchorDecode(AnchorDecode {
        raw,
        anchors,
        boxes,
        scores,
        pixels,
        na,
        nc,
        levels: anchor_levels,
    }));
    let k = MAX_DET.min(pixels * na);
    let answer = lw.buffer(k, 6);
    let out = View {
        buf: answer,
        c_off: 0,
        c: 6,
        row_off: 0,
    };
    suppress_rows(&mut lw, spec, (boxes, scores), (pixels * na, None), out)?;
    Ok(lw.finish(answer))
}
