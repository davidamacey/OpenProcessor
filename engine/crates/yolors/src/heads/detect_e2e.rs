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

use gpu_nn::kernels::norm::TOPK_CHUNK;
use gpu_nn::net::{BufferId, Decode, DecodeBuffers, RowForm, Step, View};
use gpu_nn::shape::{Activation, Levels};

use crate::SpecError;
use crate::arch::blocks::conv::{conv_new, dwconv_new};
use crate::arch::graph::{Lowered, Lowering, Map, Params};
use crate::arch::spec::{Layer, Spec};

/// Rows kept by the decode (`Detect.max_det`).
pub const MAX_DET: usize = 300;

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
    let [p3, p4, p5] = levels[..] else {
        return Err(SpecError::NotBuilt(format!(
            "a detection head over {} levels",
            levels.len()
        )));
    };
    let net = lw.input_size();
    let derived = [p3, p4, p5].map(|m| net.0 / m.hw.0);
    if !spec.strides.is_empty() && spec.strides != derived {
        return Err(SpecError::Live(format!(
            "the head's strides are {:?} but the layers give {derived:?} at input {}x{}",
            spec.strides, net.0, net.1
        )));
    }
    if spec.reg_max != 1 {
        return Err(SpecError::NotBuilt(
            "a detection head with a DFL (reg_max > 1)".to_owned(),
        ));
    }
    let nc = spec.class_names.len();
    let name = format!("model.{index}");
    let sizes = [p3, p4, p5].map(|m| m.hw.0 * m.hw.1);
    let anchors: usize = sizes.iter().sum();
    let boxes = lw.buffer(anchors, 4);
    let cls = lw.buffer(anchors, nc);
    // Both hidden widths come from the first level's channels, for every level (`Detect.__init__`).
    let first = p3.view.c;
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
        row_off += sizes[l];
    }
    let k = MAX_DET.min(anchors);
    let rows = decode_step(&mut lw, (boxes, cls), (nc, anchors, k), (p3, p4, p5), sizes);
    Ok(lw.finish(rows))
}

/// A map over the rows of a flat anchor buffer starting at `row_off`.
fn flat(buf: BufferId, c: usize, row_off: usize, hw: (usize, usize)) -> Map {
    Map {
        view: View {
            buf,
            c_off: 0,
            c,
            row_off,
        },
        hw,
    }
}

/// `Conv 3x3, Conv 3x3, Conv2d 1x1` from `x` to four distances written to `dst`.
fn box_branch(lw: &mut Lowering, name: &str, x: Map, c2: usize, dst: Map) {
    let t1 = conv_new(lw, &format!("{name}.0"), x, c2, (3, 1), Activation::Silu);
    let t2 = conv_new(lw, &format!("{name}.1"), t1, c2, (3, 1), Activation::Silu);
    plain_1x1(lw, &format!("{name}.2"), t2, dst, Activation::None);
}

/// The class branch from `x` through `hidden` channels to the class probabilities in `dst`.
fn cls_branch(lw: &mut Lowering, name: &str, x: Map, hidden: usize, dst: Map) {
    let d1 = dwconv_new(lw, &format!("{name}.0.0"), x, 3, Activation::Silu);
    let p1 = conv_new(
        lw,
        &format!("{name}.0.1"),
        d1,
        hidden,
        (1, 1),
        Activation::Silu,
    );
    let d2 = dwconv_new(lw, &format!("{name}.1.0"), p1, 3, Activation::Silu);
    let p2 = conv_new(
        lw,
        &format!("{name}.1.1"),
        d2,
        hidden,
        (1, 1),
        Activation::Silu,
    );
    plain_1x1(lw, &format!("{name}.2"), p2, dst, Activation::Sigmoid);
}

/// A plain `nn.Conv2d` 1x1 (no folded batch norm: tensors `<name>.weight` and `<name>.bias`).
fn plain_1x1(lw: &mut Lowering, name: &str, src: Map, dst: Map, act: Activation) {
    lw.conv(&crate::arch::graph::ConvSpec {
        params: Params::Plain(name),
        kind: gpu_nn::net::ConvKind::Dense,
        src,
        dst,
        residual: None,
        k: 1,
        stride: 1,
        act,
    });
}

/// The decode's buffers and step; returns the rows buffer.
fn decode_step(
    lw: &mut Lowering,
    (boxes, cls): (BufferId, BufferId),
    (nc, anchors, k): (usize, usize, usize),
    (p3, p4, p5): (Map, Map, Map),
    sizes: [usize; 3],
) -> BufferId {
    let net = lw.input_size();
    let stride = |m: Map| (net.0 / m.hw.0) as f32;
    let keys = |n: usize| n.div_ceil(TOPK_CHUNK) * k * 2;
    let buffers = DecodeBuffers {
        best: lw.buffer(anchors, 1),
        best_index: lw.buffer(anchors, 1),
        sel1: lw.buffer(2 * k, 1),
        cand: lw.buffer(k * nc, 1),
        sel2: lw.buffer(2 * k, 1),
        rows: lw.buffer(k, 6),
        scratch: lw.buffer(keys(anchors) + keys(k * nc), 1),
    };
    lw.step(Step::Decode(Decode {
        cls,
        boxes,
        nc,
        anchors,
        k,
        levels: Levels {
            widths: [p3.hw.1, p4.hw.1, p5.hw.1],
            offsets: [0, sizes[0], sizes[0] + sizes[1]],
            strides: [stride(p3), stride(p4), stride(p5)],
        },
        buffers,
        form: RowForm::Boxes,
    }));
    buffers.rows
}
