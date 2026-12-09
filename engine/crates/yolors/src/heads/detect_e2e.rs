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
use super::branches::{box_branch, cls_branch, decode_step, flat, three_levels};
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
    let levels: Vec<Map> = layer.from.iter().map(|f| values[*f]).collect();
    let geometry = three_levels(&lw, spec, &levels)?;
    if spec.reg_max != 1 {
        return Err(SpecError::NotBuilt(
            "a detection head with a DFL (reg_max > 1)".to_owned(),
        ));
    }
    let nc = spec.class_names.len();
    let name = format!("model.{index}");
    let anchors = geometry.anchors();
    let boxes = lw.buffer(anchors, 4);
    let cls = lw.buffer(anchors, nc);
    // Both hidden widths come from the first level's channels, for every level (`Detect.__init__`).
    let first = geometry.maps[0].view.c;
    let (c2, c3) = (
        16.max(first / 4).max(4 * spec.reg_max),
        first.max(nc.min(100)),
    );
    let mut row_off = 0;
    for (l, x) in levels.iter().enumerate() {
        let dst = flat(boxes, 4, row_off, x.hw);
        box_branch(&mut lw, &format!("{name}.one2one_cv2.{l}"), *x, c2, dst);
        let dst = flat(cls, nc, row_off, x.hw);
        cls_branch(&mut lw, &format!("{name}.one2one_cv3.{l}"), *x, c3, dst);
        row_off += geometry.sizes[l];
    }
    let k = MAX_DET.min(anchors);
    let rows = decode_step(&mut lw, (boxes, cls), (nc, k), (&geometry, RowForm::Boxes)).rows;
    Ok(lw.finish(rows))
}
