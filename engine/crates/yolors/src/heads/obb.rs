//! The oriented-box head of YOLO11 (`OBB`, `reg_max` 16, one-to-many, NMS) and YOLO26 (`OBB26`,
//! `reg_max` 1, one-to-one), Ultralytics 8.4.220 `nn/modules/head.py`, kernels K14 and K15.
//!
//! Per level, the detection head's two branches (`cv2` box bins or distances, `cv3` class logits
//! with the sigmoid fused into the last convolution) and the angle branch `cv4` (`Conv 3x3, Conv
//! 3x3, Conv2d 1x1` to one channel, hidden width `max(c / 4, 1)`), all writing into flat anchor
//! buffers. YOLO11's bins go through the DFL step to four distances, YOLO26's are the distances.
//! `ObbDecode` rotates the distances by the angle into `[x, y, w, h, angle]` (`dist2rbox` times the
//! stride; the angle is `(sigmoid - 0.25) * pi` for `OBB` and the raw value for `OBB26`). Then the
//! one-to-one head takes the best 300 (anchor, class) pairs as `Detect.postprocess` does, and the
//! one-to-many head runs the rotated Fast-NMS of `non_max_suppression(rotated=True)`. Rows are
//! `[x, y, w, h, score, class, angle]` in input pixels.
//!
//! `regularize_rboxes` of `utils/ops.py` is defined in 8.4.220 and called nowhere, so no step
//! applies it: an angle outside `[0, pi/2)` is served as the head produced it.

use gpu_nn::net::heads::{ObbDecode, ObbNms, ObbNmsBuffers};
use gpu_nn::net::{RowForm, Step};
use gpu_nn::shape::Suppress;

use super::MAX_DET;
use super::branches::{Geometry, Trunk, box_branch, decode_step, distances, flat};
use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Module, Spec};
use gpu_nn::kernels::norm::TOPK_CHUNK;

/// The head's lowering: the three branches per level, the DFL when there are bins, the decode and
/// the selection.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that does not read three levels or has no recipe for its
/// suppression; [`SpecError::Live`] when the manifest's strides are not the layers'.
pub fn lower(
    mut lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (index, layer): (usize, &Layer),
) -> Result<Lowered, SpecError> {
    let Module::Obb { angle } = layer.module else {
        return Err(SpecError::NotBuilt(
            "an oriented-box lowering of another head".to_owned(),
        ));
    };
    let trunk = Trunk::of(&lw, spec, values, (index, &layer.from))?;
    let (nc, anchors) = (trunk.nc, trunk.anchors);
    let raw = lw.buffer(anchors, trunk.bins);
    let cls = lw.buffer(anchors, nc);
    let theta = lw.buffer(anchors, 1);
    // The angle branch's hidden width from the first level's channels (`OBB.__init__`).
    let c4 = (trunk.geometry.maps[0].view.c / 4).max(1);
    trunk.branches(&mut lw, (raw, cls), |lw, (l, x, row_off)| {
        let name = format!("{}.{}cv4.{l}", trunk.name, trunk.prefix);
        box_branch(lw, &name, x, c4, flat(theta, 1, row_off, x.hw));
    });
    let dist = distances(&mut lw, (raw, anchors), spec.reg_max);
    let boxes = lw.buffer(anchors, 5);
    let levels = trunk.geometry.levels(lw.input_size());
    lw.step(Step::ObbDecode(ObbDecode {
        dist,
        angle: theta,
        out: boxes,
        anchors,
        levels,
        form: angle,
    }));
    let k = MAX_DET.min(anchors);
    let rows = if spec.end2end {
        decode_step(
            &mut lw,
            (boxes, cls),
            (nc, k),
            (&trunk.geometry, RowForm::Oriented),
        )
        .rows
    } else {
        let rule = spec.nms.ok_or_else(|| {
            SpecError::NotBuilt(
                "an oriented-box head with bins and no suppression recipe".to_owned(),
            )
        })?;
        nms_step(&mut lw, (boxes, cls), (nc, k, &trunk.geometry), rule)
    };
    Ok(lw.finish(rows))
}

/// The suppression step and its buffers; returns the rows buffer.
fn nms_step(
    lw: &mut Lowering,
    (boxes, cls): (gpu_nn::net::BufferId, gpu_nn::net::BufferId),
    (nc, k, geometry): (usize, usize, &Geometry),
    rule: Suppress,
) -> gpu_nn::net::BufferId {
    let anchors = geometry.anchors();
    let buffers = ObbNmsBuffers {
        best: lw.buffer(anchors, 1),
        best_index: lw.buffer(anchors, 1),
        masked: lw.buffer(anchors, 1),
        sel: lw.buffer(2 * k, 1),
        scratch: lw.buffer(anchors.div_ceil(TOPK_CHUNK) * k * 2, 1),
        rows: lw.buffer(k, 7),
    };
    lw.step(Step::ObbNms(ObbNms {
        cls,
        boxes,
        nc,
        anchors,
        k,
        rule,
        buffers,
    }));
    buffers.rows
}
