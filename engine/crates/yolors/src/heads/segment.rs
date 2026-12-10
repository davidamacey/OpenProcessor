//! The segmentation head of YOLO26 (`Segment26` fused to its one-to-one branch) and of YOLO11 (`Segment`,
//! one-to-many with the export's NMS), Ultralytics 8.4.220 `nn/modules/head.py`.
//!
//! Per level the detection head's two branches (`one2one_cv2`, `one2one_cv3`; `cv2`, `cv3` for YOLO11) and the
//! mask-coefficient branch `one2one_cv4` (`cv4`; `Conv 3x3, Conv 3x3, Conv2d 1x1` to `nm` channels, hidden width
//! `max(c / 4, nm)`), all writing into flat anchor buffers; the prototype head (the private `proto` module) runs
//! once over the levels. YOLO26's decode takes the best 300 (anchor, class) pairs as `Detect.postprocess`
//! does ([`gpu_nn::net::RowForm::Boxes`]) and `RowsExtra` appends the coefficients of the same anchor; YOLO11's
//! DFL, box decode and greedy NMS (kernel K10) keep the rows with their coefficients. `Masks` is
//! `process_mask(upsample=True)`: the answer is one buffer, 300 rows of
//! `[x1, y1, x2, y2, score, class, coefficients..]` followed by each row's packed mask.

use gpu_nn::net::RowForm;
use gpu_nn::net::segpose::{Masks, RowsExtra};
use gpu_nn::net::{Step, View};

use super::MAX_DET;
use super::branches::{Trunk, box_branch, decode_step, distances, flat, nms_rows};
use super::proto;
use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Module, Spec};

/// The head's lowering.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that does not read three levels or has an NMS head with no recipe;
/// [`SpecError::Live`] when the manifest's strides are not the layers'.
pub fn lower(
    mut lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (index, layer): (usize, &Layer),
) -> Result<Lowered, SpecError> {
    let Module::Segment { nm, npr, proto26 } = layer.module else {
        return Err(SpecError::NotBuilt(
            "a segmentation lowering of another head".to_owned(),
        ));
    };
    let trunk = Trunk::of(&lw, spec, values, (index, &layer.from, 3))?;
    let (nc, anchors) = (trunk.nc, trunk.anchors);
    let boxes = lw.buffer(anchors, trunk.bins);
    let cls = lw.buffer(anchors, nc);
    let coeffs = lw.buffer(anchors, nm);
    let c4 = (trunk.geometry.maps[0].view.c / 4).max(nm);
    trunk.branches(&mut lw, (boxes, cls), |lw, (l, x, row_off)| {
        let name = format!("{}.{}cv4.{l}", trunk.name, trunk.prefix);
        box_branch(lw, &name, x, c4, flat(coeffs, nm, row_off, x.hw));
    });
    let protos = proto::lower(&mut lw, &trunk.name, &trunk.levels, (npr, nm, proto26));
    let k = MAX_DET.min(anchors);
    let (out_hw, texels) = (lw.input_size(), protos.hw.0 * protos.hw.1);
    let words = Masks::words(out_hw);
    let answer = lw.buffer(k, 6 + nm + words);
    let columns = |c_off, c| View {
        buf: answer,
        c_off,
        c,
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
            extra: coeffs,
            out: columns(0, 6 + nm),
            anchors,
            nc,
            k,
            e: nm,
        }));
    } else {
        let dist = distances(&mut lw, (boxes, anchors), spec.reg_max);
        nms_rows(
            &mut lw,
            spec,
            (dist, cls),
            (&trunk.geometry, Some((coeffs, nm))),
            columns(0, 6 + nm),
        )?;
    }
    let logits = lw.buffer(k, texels);
    lw.step(Step::Masks(Masks {
        protos: protos.view,
        rows: columns(0, 6 + nm),
        logits,
        out: columns(6 + nm, words),
        proto_hw: protos.hw,
        out_hw,
        k,
        nm,
    }));
    Ok(lw.finish(answer))
}
