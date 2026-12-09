//! The segmentation head of YOLO26 (`Segment26` fused to its one-to-one branch, Ultralytics 8.4.220
//! `nn/modules/head.py`; the YOLO11 `Segment` has the NMS recipe and waits for kernel K10, as the YOLO11
//! detection head does).
//!
//! Per level the detection head's two branches (`one2one_cv2`, `one2one_cv3`) and the mask-coefficient
//! branch `one2one_cv4` (`Conv 3x3, Conv 3x3, Conv2d 1x1` to `nm` channels, hidden width
//! `max(c / 4, nm)`), all writing into flat anchor buffers; the prototype head (the private `proto` module) runs
//! once over the levels. The decode takes the best 300 (anchor, class) pairs as `Detect.postprocess`
//! does ([`gpu_nn::net::RowForm::Boxes`]), `RowsExtra` appends the coefficients of the same anchor, and
//! `Masks` is `process_mask(upsample=True)`: the answer is one buffer, 300 rows of
//! `[x1, y1, x2, y2, score, class, coefficients..]` followed by each row's packed mask.

use gpu_nn::net::RowForm;
use gpu_nn::net::segpose::{Masks, RowsExtra};
use gpu_nn::net::{Step, View};

use super::MAX_DET;
use super::branches::{box_branch, cls_branch, decode_step, flat, three_levels};
use super::proto;
use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Module, Spec};

/// The head's lowering.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that does not read three levels or has the NMS recipe;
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
    let levels: Vec<Map> = layer.from.iter().map(|f| values[*f]).collect();
    let geometry = three_levels(&lw, spec, &levels)?;
    let (nc, anchors, name) = (
        spec.class_names.len(),
        geometry.anchors(),
        format!("model.{index}"),
    );
    let boxes = lw.buffer(anchors, 4);
    let cls = lw.buffer(anchors, nc);
    let coeffs = lw.buffer(anchors, nm);
    let first = geometry.maps[0].view.c;
    let (c2, c3, c4) = (
        16.max(first / 4).max(4 * spec.reg_max),
        first.max(nc.min(100)),
        (first / 4).max(nm),
    );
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
        box_branch(
            &mut lw,
            &format!("{name}.one2one_cv4.{l}"),
            *x,
            c4,
            level(coeffs, nm),
        );
        row_off += geometry.sizes[l];
    }
    let protos = proto::lower(&mut lw, &name, &levels, (npr, nm, proto26));
    let k = MAX_DET.min(anchors);
    let decoded = decode_step(&mut lw, (boxes, cls), (nc, k), (&geometry, RowForm::Boxes));
    let (out_hw, texels) = (lw.input_size(), protos.hw.0 * protos.hw.1);
    let words = Masks::words(out_hw);
    let answer = lw.buffer(k, 6 + nm + words);
    let columns = |c_off, c| View {
        buf: answer,
        c_off,
        c,
        row_off: 0,
    };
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
