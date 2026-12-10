//! The one-to-many detection head of YOLO11 (`Detect` with `reg_max` 16, Ultralytics 8.4.220
//! `nn/modules/head.py`), served with the export's NMS (`engine/exporter.py` `NMSModel`), kernels K8
//! and K10.
//!
//! Per level the box branch is `Conv 3x3, Conv 3x3, Conv2d 1x1` to `4 * reg_max` bins and the class
//! branch the depthwise one of [`super::detect_e2e`] with the sigmoid fused into its last convolution,
//! both writing into flat anchor buffers. The DFL step turns the bins into four distances, the box
//! decode into boxes, and the greedy NMS keeps the rows `[x1, y1, x2, y2, score, class]`, best first,
//! zero padded to 300.

use gpu_nn::net::View;

use super::MAX_DET;
use super::branches::{MAX_LEVELS, Trunk, distances, nms_rows};
use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Spec};

/// The head's lowering: its three input maps (four with a P6 level), its flat output buffers, the DFL and the
/// suppression.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that does not read three or four levels or has no suppression recipe;
/// [`SpecError::Live`] when the manifest's strides are not the layers'.
pub fn lower(
    mut lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (index, layer): (usize, &Layer),
) -> Result<Lowered, SpecError> {
    let trunk = Trunk::of(&lw, spec, values, (index, &layer.from, MAX_LEVELS))?;
    let anchors = trunk.anchors;
    let raw = lw.buffer(anchors, trunk.bins);
    let cls = lw.buffer(anchors, trunk.nc);
    trunk.branches(&mut lw, (raw, cls), |_, _| {});
    let dist = distances(&mut lw, (raw, anchors), spec.reg_max);
    let k = MAX_DET.min(anchors);
    let answer = lw.buffer(k, 6);
    let out = View {
        buf: answer,
        c_off: 0,
        c: 6,
        row_off: 0,
    };
    nms_rows(&mut lw, spec, (dist, cls), (&trunk.geometry, None), out)?;
    Ok(lw.finish(answer))
}
