//! The one-to-one detection head of YOLO26 (`Detect` with `end2end`, fused: `Detect.fuse` keeps
//! `one2one_cv2` and `one2one_cv3`, Ultralytics 8.4.220 `nn/modules/head.py`).
//!
//! Per level the box branch is `Conv 3x3, Conv 3x3, Conv2d 1x1` to four distances (`reg_max` is
//! 1: no DFL) and the class branch `DWConv 3x3, Conv 1x1, DWConv 3x3, Conv 1x1, Conv2d 1x1` to the
//! class logits, with the sigmoid fused into the last convolution's epilogue. Both write into
//! flat anchor buffers (`boxes [anchors][4]`, `cls [anchors][nc]`, levels one after another in
//! `y * width + x` order) at their level's row offset, so the decode reads one buffer each.
//! `decode` is `Detect.postprocess`: the best 300 anchors by their best class, then the best 300
//! (anchor, class) pairs among them, ties to the lower index.

use gpu_nn::net::RowForm;

use super::MAX_DET;
use super::branches::{Trunk, decode_step};
use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Spec};

/// The head's lowering: its three input maps, its flat output buffers and the decode step.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that does not read three levels or uses a DFL;
/// [`SpecError::Live`] when the manifest's strides are not the ones the layers give.
pub fn lower(
    mut lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (index, layer): (usize, &Layer),
) -> Result<Lowered, SpecError> {
    let trunk = Trunk::of(&lw, spec, values, (index, &layer.from, 3))?;
    if spec.reg_max != 1 {
        return Err(SpecError::NotBuilt(
            "a detection head with a DFL (reg_max > 1)".to_owned(),
        ));
    }
    let anchors = trunk.anchors;
    let boxes = lw.buffer(anchors, 4);
    let cls = lw.buffer(anchors, trunk.nc);
    trunk.branches(&mut lw, (boxes, cls), |_, _| {});
    let nc = trunk.nc;
    let k = MAX_DET.min(anchors);
    let rows = decode_step(
        &mut lw,
        (boxes, cls),
        (nc, k),
        (&trunk.geometry, RowForm::Boxes),
    )
    .rows;
    Ok(lw.finish(rows))
}
