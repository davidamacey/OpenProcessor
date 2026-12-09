//! The pose head of YOLO26 (`Pose26` fused to its one-to-one branch, Ultralytics 8.4.220
//! `nn/modules/head.py`; the YOLO11 `Pose` has the NMS recipe and waits for kernel K10, as the YOLO11
//! detection head does).
//!
//! Per level the detection head's two branches and the keypoint branch: `Pose26`'s trunk `one2one_cv4`
//! (`Conv 3x3, Conv 3x3`, hidden width `max(c / 4, kpts * (dims + 2))`) and its 1x1 output
//! `one2one_cv4_kpts`; `Pose`'s `cv4` is those three layers in one sequence with hidden width
//! `max(c / 4, nk)`. Both write raw values into a flat anchor buffer; [`gpu_nn::net::segpose::Keypoints`]
//! decodes them (`Pose26.kpts_decode`: `(raw + anchor) * stride`, `Pose.kpts_decode`:
//! `(raw * 2 + (anchor - 0.5)) * stride`, a sigmoid for the third value) and `RowsExtra` appends the
//! decoded values of the selected anchor to the rows: 300 rows of `[x1, y1, x2, y2, score, class,
//! keypoints..]`.

use gpu_nn::net::segpose::{Keypoints, RowsExtra};
use gpu_nn::net::{RowForm, Step, View};
use gpu_nn::shape::{Activation, KeypointForm};

use super::MAX_DET;
use super::branches::{box_branch, cls_branch, decode_step, flat, plain_1x1, three_levels};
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
    let levels: Vec<Map> = layer.from.iter().map(|f| values[*f]).collect();
    let geometry = three_levels(&lw, spec, &levels)?;
    let (nc, anchors, name) = (
        spec.class_names.len(),
        geometry.anchors(),
        format!("model.{index}"),
    );
    let boxes = lw.buffer(anchors, 4);
    let cls = lw.buffer(anchors, nc);
    let raw = lw.buffer(anchors, nk);
    let first = geometry.maps[0].view.c;
    let c2 = 16.max(first / 4).max(4 * spec.reg_max);
    let c3 = first.max(nc.min(100));
    let c4 = match form {
        KeypointForm::Plain => (first / 4).max(count * (dims + 2)),
        KeypointForm::Scaled => (first / 4).max(nk),
    };
    let mut row_off = 0;
    for (l, x) in levels.iter().enumerate() {
        let level = |buf, c| flat(buf, c, row_off, x.hw);
        box_branch(
            &mut lw,
            &format!("{name}.one2one_cv2.{l}"),
            *x,
            c2,
            level(boxes, 4),
        );
        cls_branch(
            &mut lw,
            &format!("{name}.one2one_cv3.{l}"),
            *x,
            c3,
            level(cls, nc),
        );
        keypoint_branch(&mut lw, (&name, l), *x, (c4, form), level(raw, nk));
        row_off += geometry.sizes[l];
    }
    let decoded_kpts = lw.buffer(anchors, nk);
    lw.step(Step::Keypoints(Keypoints {
        raw,
        out: decoded_kpts,
        anchors,
        nk,
        dims,
        form,
        levels: geometry.levels(lw.input_size()),
    }));
    let k = MAX_DET.min(anchors);
    let decoded = decode_step(&mut lw, (boxes, cls), (nc, k), (&geometry, RowForm::Boxes));
    let answer = lw.buffer(k, 6 + nk);
    lw.step(Step::RowsExtra(RowsExtra {
        rows6: decoded.rows,
        sel1: decoded.sel1,
        sel2: decoded.sel2,
        extra: decoded_kpts,
        out: View {
            buf: answer,
            c_off: 0,
            c: 6 + nk,
            row_off: 0,
        },
        anchors,
        nc,
        k,
        e: nk,
    }));
    Ok(lw.finish(answer))
}

/// The keypoint branch of one level into `dst`: `Pose`'s three layers in one sequence (`cv4`), or `Pose26`'s
/// two-convolution trunk (`cv4`) and its 1x1 output (`cv4_kpts`).
fn keypoint_branch(
    lw: &mut Lowering,
    (name, l): (&str, usize),
    x: Map,
    (c4, form): (usize, KeypointForm),
    dst: Map,
) {
    let branch = format!("{name}.one2one_cv4.{l}");
    match form {
        KeypointForm::Scaled => box_branch(lw, &branch, x, c4, dst),
        KeypointForm::Plain => {
            let t1 = conv_new(lw, &format!("{branch}.0"), x, c4, (3, 1), Activation::Silu);
            let t2 = conv_new(lw, &format!("{branch}.1"), t1, c4, (3, 1), Activation::Silu);
            plain_1x1(
                lw,
                &format!("{name}.one2one_cv4_kpts.{l}"),
                t2,
                dst,
                Activation::None,
            );
        }
    }
}
