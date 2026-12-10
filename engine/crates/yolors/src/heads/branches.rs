//! What the heads share: the three feature levels a head reads, the per-level branches of
//! convolutions that write into flat anchor buffers, and the end-to-end decode step.
//!
//! A branch writes its last (plain 1x1) convolution straight into the level's rows of a flat
//! anchor buffer (`[anchors][channels]`, levels one after another in `y * width + x` order), so the
//! decode reads one buffer per quantity, as `torch.cat` of the flattened levels does in
//! Ultralytics 8.4.220 `nn/modules/head.py` (`Detect.forward_head`, `OBB.forward_head`).

use gpu_nn::kernels::norm::TOPK_CHUNK;
use gpu_nn::net::nms::{BoxDecode, Nms, NmsBuffers};
use gpu_nn::net::{BufferId, Decode, DecodeBuffers, RowForm, Step, View};
use gpu_nn::shape::{Activation, Levels, Scaling};

use crate::SpecError;
use crate::arch::blocks::conv::{conv_new, dwconv_new};
use crate::arch::graph::{Lowering, Map, Params};
use crate::arch::spec::{ClassTower, Spec};

use super::MAX_DET;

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

/// What every head over three levels starts from: its input maps, their geometry, and the names and
/// widths the checkpoint gives its branches.
pub(super) struct Trunk {
    /// The three input maps.
    pub levels: Vec<Map>,
    /// Their anchors.
    pub geometry: Geometry,
    /// Classes.
    pub nc: usize,
    /// Anchors over the three levels.
    pub anchors: usize,
    /// The head's tensor name, `model.<index>`.
    pub name: String,
    /// `one2one_` for the one-to-one branch, empty for the one-to-many one.
    pub prefix: &'static str,
    /// Box channels: `4 * reg_max` bins, or the four distances.
    pub bins: usize,
    /// The class towers' hidden width, as the weights have it.
    pub class_hidden: usize,
    /// The form of the class towers.
    pub class_tower: ClassTower,
}

impl Trunk {
    /// The trunk of the head at layer `index` over the maps `from` names.
    ///
    /// # Errors
    ///
    /// As [`three_levels`].
    pub(super) fn of(
        lw: &Lowering,
        spec: &Spec,
        values: &[Map],
        (index, from): (usize, &[usize]),
    ) -> Result<Self, SpecError> {
        let levels: Vec<Map> = from.iter().map(|f| values[*f]).collect();
        let geometry = three_levels(lw, spec, &levels)?;
        let class_hidden = spec.class_hidden.ok_or_else(|| {
            SpecError::NotBuilt("a head whose spec records no class tower width".to_owned())
        })?;
        Ok(Self {
            nc: spec.class_names.len(),
            anchors: geometry.anchors(),
            name: format!("model.{index}"),
            prefix: if spec.end2end { "one2one_" } else { "" },
            bins: 4 * spec.reg_max,
            class_hidden,
            class_tower: spec.class_tower,
            levels,
            geometry,
        })
    }

    /// The branches every head has, per level: the box branch (`cv2`) into `raw` and the class branch
    /// (`cv3`) into `cls`; `more` adds the head's own (`cv4`) with the level's index, its input map and its
    /// first row in the flat buffers. The box branch's hidden width comes from the first level's channels, for every
    /// level (`Detect.__init__`); the class towers' is [`Spec::class_hidden`](crate::arch::spec::Spec::class_hidden).
    pub(super) fn branches(
        &self,
        lw: &mut Lowering,
        (raw, cls): (BufferId, BufferId),
        mut more: impl FnMut(&mut Lowering, (usize, Map, usize)),
    ) {
        let first = self.geometry.maps[0].view.c;
        let (c2, c3) = (16.max(first / 4).max(self.bins), self.class_hidden);
        let (name, prefix) = (&self.name, self.prefix);
        let mut row_off = 0;
        for (l, x) in self.levels.iter().enumerate() {
            let dst = flat(raw, self.bins, row_off, x.hw);
            box_branch(lw, &format!("{name}.{prefix}cv2.{l}"), *x, c2, dst);
            let dst = flat(cls, self.nc, row_off, x.hw);
            cls_branch(
                lw,
                &format!("{name}.{prefix}cv3.{l}"),
                (*x, c3, self.class_tower),
                dst,
            );
            more(lw, (l, *x, row_off));
            row_off += self.geometry.sizes[l];
        }
    }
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

/// The class branch from `x` through `hidden` channels to the class probabilities in `dst`: the depthwise tower
/// of YOLO11 and YOLO26 or the two 3x3 convolutions of the `legacy` families.
pub(super) fn cls_branch(
    lw: &mut Lowering,
    name: &str,
    (x, hidden, tower): (Map, usize, ClassTower),
    dst: Map,
) {
    let last = match tower {
        ClassTower::Depthwise => {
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
            conv_new(
                lw,
                &format!("{name}.1.1"),
                d2,
                hidden,
                (1, 1),
                Activation::Silu,
            )
        }
        ClassTower::Plain => {
            let t1 = conv_new(
                lw,
                &format!("{name}.0"),
                x,
                hidden,
                (3, 1),
                Activation::Silu,
            );
            conv_new(
                lw,
                &format!("{name}.1"),
                t1,
                hidden,
                (3, 1),
                Activation::Silu,
            )
        }
    };
    plain_1x1(lw, &format!("{name}.2"), last, dst, Activation::Sigmoid);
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

/// The four side distances: the raw buffer itself when `reg_max` is 1, else the DFL's expectation.
pub(super) fn distances(
    lw: &mut Lowering,
    (raw, anchors): (BufferId, usize),
    reg_max: usize,
) -> BufferId {
    if reg_max == 1 {
        return raw;
    }
    let dist = lw.buffer(anchors, 4);
    let map = |buf, c| Map {
        view: View {
            buf,
            c_off: 0,
            c,
            row_off: 0,
        },
        hw: (anchors, 1),
    };
    lw.dfl(map(raw, 4 * reg_max), map(dist, 4), reg_max);
    dist
}

/// The one-to-many head's selection, kernel K10: the boxes of every anchor from `dist`, the greedy
/// NMS of `NMSModel` over them and the class probabilities `cls`, and the kept rows
/// `[x1, y1, x2, y2, score, class, extras..]` (best first, zero padded to 300) written into `out`,
/// whose first `6 + e` columns they fill. `extra` is the `[anchors][e]` buffer each row carries a copy
/// of (mask coefficients, decoded keypoints).
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head whose spec records no suppression recipe.
pub(super) fn nms_rows(
    lw: &mut Lowering,
    spec: &Spec,
    (dist, cls): (BufferId, BufferId),
    (geometry, extra): (&Geometry, Option<(BufferId, usize)>),
    out: View,
) -> Result<(), SpecError> {
    let anchors = geometry.anchors();
    let boxes = lw.buffer(anchors, 4);
    lw.step(Step::BoxDecode(BoxDecode {
        dist,
        out: boxes,
        anchors,
        levels: geometry.levels(lw.input_size()),
    }));
    suppress_rows(lw, spec, (boxes, cls), (anchors, extra), out)
}

/// The suppression and the rows of boxes already decoded: `boxes` `[anchors][4]` and class probabilities `cls`
/// `[anchors][nc]` (see [`nms_rows`] for `extra` and `out`).
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head whose spec records no suppression recipe.
pub(super) fn suppress_rows(
    lw: &mut Lowering,
    spec: &Spec,
    (boxes, cls): (BufferId, BufferId),
    (anchors, extra): (usize, Option<(BufferId, usize)>),
    out: View,
) -> Result<(), SpecError> {
    let rule = spec.nms.ok_or_else(|| {
        SpecError::NotBuilt("a one-to-many head without its suppression recipe".to_owned())
    })?;
    let nc = spec.class_names.len();
    let k = MAX_DET.min(anchors);
    let buffers = NmsBuffers {
        best: lw.buffer(anchors, 1),
        best_index: lw.buffer(anchors, 1),
        work: lw.buffer(anchors, 1),
        sel: lw.buffer(2 * k, 1),
    };
    lw.step(Step::Nms(Nms {
        cls,
        boxes,
        extra: extra.map(|(id, _)| id),
        nc,
        anchors,
        k,
        e: extra.map_or(0, |(_, e)| e),
        rule,
        scaling: Scaling::of(nc, lw.input_size()),
        buffers,
        out,
    }));
    Ok(())
}
