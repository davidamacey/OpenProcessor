//! The pose head of YOLO26 (`Pose26` fused to its one-to-one branch) and of YOLO11 (`Pose`, one-to-many with
//! the export's NMS, kernel K10), Ultralytics 8.4.220 `nn/modules/head.py`.
//!
//! Per level the detection head's two branches and the keypoint branch: `Pose26`'s trunk `one2one_cv4`
//! (`Conv 3x3, Conv 3x3`, hidden width `max(c / 4, kpts * (dims + 2))`) and its 1x1 output
//! `one2one_cv4_kpts`; `Pose`'s `cv4` is those three layers in one sequence with hidden width
//! `max(c / 4, nk)` (YOLO11's branches are `cv2`, `cv3`, `cv4` without the `one2one_` prefix). Both write raw values into a flat anchor buffer; [`gpu_nn::net::segpose::Keypoints`]
//! decodes them (`Pose26.kpts_decode`: `(raw + anchor) * stride`, `Pose.kpts_decode`:
//! `(raw * 2 + (anchor - 0.5)) * stride`, a sigmoid for the third value) and `RowsExtra` appends the
//! decoded values of the selected anchor to the rows: 300 rows of `[x1, y1, x2, y2, score, class,
//! keypoints..]`.

use gpu_nn::net::segpose::{Keypoints, RowsExtra};
use gpu_nn::net::{RowForm, Step, View};
use gpu_nn::shape::{Activation, KeypointForm};

use super::MAX_DET;
use super::branches::{Trunk, box_branch, decode_step, distances, flat, nms_rows, plain_1x1};
use crate::SpecError;
use crate::arch::blocks::conv::conv_new;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Module, Spec};

/// The head's lowering.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that does not read three levels;
/// [`SpecError::Live`] when the manifest's strides are not the layers'.
pub fn lower(
    mut lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (index, layer): (usize, &Layer),
) -> Result<Lowered, SpecError> {
    let Module::Pose { kpt, form } = layer.module else {
        return Err(SpecError::NotBuilt(
            "a pose lowering of another head".to_owned(),
        ));
    };
    let [count, dims] = kpt;
    let nk = count * dims;
    let trunk = Trunk::of(&lw, spec, values, (index, &layer.from, 3))?;
    let (nc, anchors) = (trunk.nc, trunk.anchors);
    let boxes = lw.buffer(anchors, trunk.bins);
    let cls = lw.buffer(anchors, nc);
    let raw = lw.buffer(anchors, nk);
    let first = trunk.geometry.maps[0].view.c;
    let c4 = match form {
        KeypointForm::Plain => (first / 4).max(count * (dims + 2)),
        KeypointForm::Scaled => (first / 4).max(nk),
    };
    trunk.branches(&mut lw, (boxes, cls), |lw, (l, x, row_off)| {
        let at = (trunk.name.as_str(), trunk.prefix, l);
        keypoint_branch(lw, at, x, (c4, form), flat(raw, nk, row_off, x.hw));
    });
    let decoded_kpts = lw.buffer(anchors, nk);
    lw.step(Step::Keypoints(Keypoints {
        raw,
        out: decoded_kpts,
        anchors,
        nk,
        dims,
        form,
        levels: trunk.geometry.levels(lw.input_size()),
    }));
    let k = MAX_DET.min(anchors);
    let answer = lw.buffer(k, 6 + nk);
    let out = View {
        buf: answer,
        c_off: 0,
        c: 6 + nk,
        row_off: 0,
    };
    if spec.end2end {
        let decoded = decode_step(
            &mut lw,
            (boxes, cls),
            (nc, k),
            (&trunk.geometry, RowForm::Boxes),
        );
        lw.step(Step::RowsExtra(RowsExtra {
            rows6: decoded.rows,
            sel1: decoded.sel1,
            sel2: decoded.sel2,
            extra: decoded_kpts,
            out,
            anchors,
            nc,
            k,
            e: nk,
        }));
    } else {
        let dist = distances(&mut lw, (boxes, anchors), spec.reg_max);
        nms_rows(
            &mut lw,
            spec,
            (dist, cls),
            (&trunk.geometry, Some((decoded_kpts, nk))),
            out,
        )?;
    }
    Ok(lw.finish(answer))
}

/// The keypoint branch of one level into `dst`: `Pose`'s three layers in one sequence (`cv4`), or `Pose26`'s
/// two-convolution trunk (`cv4`) and its 1x1 output (`cv4_kpts`).
fn keypoint_branch(
    lw: &mut Lowering,
    (name, prefix, l): (&str, &str, usize),
    x: Map,
    (c4, form): (usize, KeypointForm),
    dst: Map,
) {
    let branch = format!("{name}.{prefix}cv4.{l}");
    match form {
        KeypointForm::Scaled => box_branch(lw, &branch, x, c4, dst),
        KeypointForm::Plain => {
            let t1 = conv_new(lw, &format!("{branch}.0"), x, c4, (3, 1), Activation::Silu);
            let t2 = conv_new(lw, &format!("{branch}.1"), t1, c4, (3, 1), Activation::Silu);
            plain_1x1(
                lw,
                &format!("{name}.{prefix}cv4_kpts.{l}"),
                t2,
                dst,
                Activation::None,
            );
        }
    }
}
