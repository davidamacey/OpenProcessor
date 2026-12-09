//! What the heads share: the three feature levels a head reads, the per-level branches of
//! convolutions that write into flat anchor buffers, and the end-to-end decode step.
//!
//! A branch writes its last (plain 1x1) convolution straight into the level's rows of a flat
//! anchor buffer (`[anchors][channels]`, levels one after another in `y * width + x` order), so the
//! decode reads one buffer per quantity, as `torch.cat` of the flattened levels does in
//! Ultralytics 8.4.220 `nn/modules/head.py` (`Detect.forward_head`, `OBB.forward_head`).

use gpu_nn::kernels::norm::TOPK_CHUNK;
use gpu_nn::net::{BufferId, Decode, DecodeBuffers, RowForm, Step, View};
use gpu_nn::shape::{Activation, Levels};

use crate::SpecError;
use crate::arch::blocks::conv::{conv_new, dwconv_new};
use crate::arch::graph::{Lowering, Map, Params};
use crate::arch::spec::Spec;

/// The three levels a head reads, from the layers listed in `from`, checked against the strides
/// the manifest recorded.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that does not read three levels;
/// [`SpecError::Live`] when the manifest's strides are not the ones the layers give.
pub(super) fn three_levels(
    lw: &Lowering,
    spec: &Spec,
    levels: &[Map],
) -> Result<Geometry, SpecError> {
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
    Ok(Geometry::new([p3, p4, p5]))
}

/// A map over the rows of a flat anchor buffer starting at `row_off`.
pub(super) fn flat(buf: BufferId, c: usize, row_off: usize, hw: (usize, usize)) -> Map {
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

/// `Conv 3x3, Conv 3x3, Conv2d 1x1` from `x` to `dst`'s channels: the box branch (`cv2`, four
/// distances or `4 * reg_max` bins) and the oriented-box head's angle branch (`cv4`, one channel),
/// whose last convolution has no activation. `c2` is the hidden width.
pub(super) fn box_branch(lw: &mut Lowering, name: &str, x: Map, c2: usize, dst: Map) {
    let t1 = conv_new(lw, &format!("{name}.0"), x, c2, (3, 1), Activation::Silu);
    let t2 = conv_new(lw, &format!("{name}.1"), t1, c2, (3, 1), Activation::Silu);
    plain_1x1(lw, &format!("{name}.2"), t2, dst, Activation::None);
}

/// The class branch from `x` through `hidden` channels to the class probabilities in `dst`.
pub(super) fn cls_branch(lw: &mut Lowering, name: &str, x: Map, hidden: usize, dst: Map) {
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
pub(super) fn plain_1x1(lw: &mut Lowering, name: &str, src: Map, dst: Map, act: Activation) {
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

/// The three levels of a head: their maps and anchors per level, in `y * width + x` order each.
#[derive(Debug, Clone, Copy)]
pub(super) struct Geometry {
    /// The input maps of P3, P4 and P5.
    pub maps: [Map; 3],
    /// Anchors of each level.
    pub sizes: [usize; 3],
}

impl Geometry {
    pub(super) fn new(maps: [Map; 3]) -> Self {
        Self {
            maps,
            sizes: maps.map(|m| m.hw.0 * m.hw.1),
        }
    }

    /// Anchors over the three levels.
    pub(super) fn anchors(&self) -> usize {
        self.sizes.iter().sum()
    }

    /// Widths, first anchors and strides, as the kernels take them.
    pub(super) fn levels(&self, net: (usize, usize)) -> Levels {
        Levels {
            widths: self.maps.map(|m| m.hw.1),
            offsets: [0, self.sizes[0], self.sizes[0] + self.sizes[1]],
            strides: self.maps.map(|m| (net.0 / m.hw.0) as f32),
        }
    }
}

/// The end-to-end decode's buffers and step; returns its buffers (`rows` is the answer's first six columns). `boxes` holds side distances
/// (`[anchors][4]`) for [`RowForm::Boxes`] and decoded oriented boxes (`[anchors][5]`) for
/// [`RowForm::Oriented`], whose rows have seven channels.
pub(super) fn decode_step(
    lw: &mut Lowering,
    (boxes, cls): (BufferId, BufferId),
    (nc, k): (usize, usize),
    (geometry, form): (&Geometry, RowForm),
) -> DecodeBuffers {
    let anchors = geometry.anchors();
    let keys = |n: usize| n.div_ceil(TOPK_CHUNK) * k * 2;
    let row_c = match form {
        RowForm::Boxes => 6,
        RowForm::Oriented => 7,
    };
    let buffers = DecodeBuffers {
        best: lw.buffer(anchors, 1),
        best_index: lw.buffer(anchors, 1),
        sel1: lw.buffer(2 * k, 1),
        cand: lw.buffer(k * nc, 1),
        sel2: lw.buffer(2 * k, 1),
        rows: lw.buffer(k, row_c),
        scratch: lw.buffer(keys(anchors) + keys(k * nc), 1),
    };
    let levels = geometry.levels(lw.input_size());
    lw.step(Step::Decode(Decode {
        cls,
        boxes,
        nc,
        anchors,
        k,
        levels,
        buffers,
        form,
    }));
    buffers
}
