//! The flat op list of the detector: the lowering of a [`ScrfdSpec`] to a `gpu_nn` program.
//!
//! One launch per convolution, pool, upsample or activation, and nothing else:
//!
//! - the **stem's max pool** is the max-blur step with a one-tap kernel (`2 x 2` max, then a blur that
//!   keeps the first tap), which is exactly a 2 x 2 max pool at stride 2 on a map of even sides;
//! - a **shortcut's average pool and 1 x 1 convolution** are one 2 x 2 convolution at stride 2 whose
//!   taps are the weight over four (the pool is linear and sits ahead of the convolution);
//! - a **residual add** is fused into the convolution that produces the sum: the block's `ReLU` after the
//!   add is the epilogue [`Activation::ReluAfterResidual`], the neck's sums are the epilogue's residual;
//! - the **three levels' heads** write into channel ranges and row ranges of one output buffer
//!   `[sum of cells][anchors * 15]`: per cell the class scores (sigmoid in the epilogue), the box
//!   distances (the learned scale was folded into the convolution) and the keypoints;
//! - the pixels are read centred (`(v - 127.5) / 255`) and the normalisation's `255 / std` scale is in
//!   the first convolution's weights.

use gpu_nn::net::{BufferId, FirstConv, MaxBlur, Pool, Step, View};
use gpu_nn::shape::Activation;

use super::spec::{STRIDES, ScrfdSpec};
use crate::SpecError;
use crate::builder::{Builder, Fusion, Lowered, Map, Taps};
use crate::recipe::Recipe;

/// The multiple an input side must be: the stride-32 map must exist and every average pool must see
/// even sides.
const MULTIPLE: usize = 32;

fn half(hw: (usize, usize)) -> (usize, usize) {
    (hw.0 / 2, hw.1 / 2)
}

/// Lowers the detector for an input of `input_hw` pixels.
///
/// # Errors
///
/// [`SpecError::InputSize`] unless both sides are multiples of 32.
pub fn lower(spec: &ScrfdSpec, input_hw: (usize, usize)) -> Result<Lowered, SpecError> {
    lower_with(spec, input_hw, Fusion::default())
}

/// [`lower`] with the head's sibling convolutions fused as `fusion` says.
///
/// # Errors
///
/// As [`lower`].
pub fn lower_with(
    spec: &ScrfdSpec,
    input_hw: (usize, usize),
    fusion: Fusion,
) -> Result<Lowered, SpecError> {
    let fits = |side: usize| side != 0 && side.is_multiple_of(MULTIPLE);
    if !(fits(input_hw.0) && fits(input_hw.1)) {
        return Err(SpecError::InputSize {
            height: input_hw.0,
            width: input_hw.1,
            multiple: MULTIPLE,
        });
    }
    let mut b = Builder::default();
    b.fusion = fusion;
    let stage_outs = backbone(&mut b, spec, input_hw);
    let feats = neck(&mut b, spec, &stage_outs[1..]);
    let out = head(&mut b, spec, &feats);
    Ok(b.finish(input_hw, out))
}

/// The stem and the stages; returns the output of every stage.
fn backbone(b: &mut Builder, spec: &ScrfdSpec, input_hw: (usize, usize)) -> Vec<Map> {
    let first_hw = half(input_hw);
    let mut x = b.map(first_hw, spec.stem[0]);
    let wc = 3_usize.next_multiple_of(8);
    let rows = x.view.c;
    let weight = b.weight(
        Recipe::DenseTaps {
            name: "stem.0.weight".to_owned(),
            shape: (spec.stem[0], 3, 3, wc),
            rows,
        },
        rows * 9 * wc,
    );
    let bias = b.padded_plain("stem.0.bias", spec.stem[0], rows);
    b.push(Step::First(FirstConv {
        dst: x.view,
        weight,
        bias,
        wc,
        k: 3,
        stride: 2,
        pad: 1,
        act: Activation::Relu,
        centred: true,
        in_hw: input_hw,
    }));
    for (i, channels) in spec.stem.iter().copied().enumerate().skip(1) {
        let next = b.map(first_hw, channels);
        b.conv(
            &format!("stem.{i}"),
            (x, next),
            Taps::new(3, 1),
            Activation::Relu,
            None,
        );
        x = next;
    }
    let pooled = b.map(half(first_hw), x.real);
    let weight = b.weight(Recipe::PoolTap { c: x.view.c }, 9 * x.view.c);
    b.push(Step::MaxBlur(MaxBlur {
        src: x.view,
        dst: pooled.view,
        weight,
        in_hw: first_hw,
    }));
    x = pooled;
    let mut outs = Vec::new();
    for (i, stage) in spec.stages.iter().enumerate() {
        for j in 0..stage.blocks {
            x = block(
                b,
                &format!("layer{}.{j}", i + 1),
                x,
                stage.planes,
                j == 0 && stage.stride == 2,
            );
        }
        outs.push(x);
    }
    outs
}

/// One basic block: `relu(conv2(relu(conv1(x))) + shortcut(x))`.
fn block(b: &mut Builder, name: &str, x: Map, planes: usize, down: bool) -> Map {
    let hw = if down { half(x.hw) } else { x.hw };
    let a = b.map(hw, planes);
    let stride = if down { 2 } else { 1 };
    b.conv(
        &format!("{name}.conv1"),
        (x, a),
        Taps::new(3, stride),
        Activation::Relu,
        None,
    );
    let short = if down {
        let d = b.map(hw, planes);
        b.conv(
            &format!("{name}.shortcut"),
            (x, d),
            Taps::pooled(),
            Activation::None,
            None,
        );
        d
    } else {
        x
    };
    let out = b.map(hw, planes);
    b.conv(
        &format!("{name}.conv2"),
        (a, out),
        Taps::new(3, 1),
        Activation::ReluAfterResidual,
        Some(short),
    );
    out
}

fn upsample(b: &mut Builder, src: Map) -> Map {
    let dst = b.map((src.hw.0 * 2, src.hw.1 * 2), src.view.c);
    b.push(Step::Upsample2(Pool {
        src: src.view,
        dst: dst.view,
        in_hw: src.hw,
    }));
    dst
}

/// The PAFPN: laterals with a top-down sum of upsampled maps, output convolutions, then a bottom-up
/// path of stride-2 convolutions. Returns the three maps the head reads.
fn neck(b: &mut Builder, spec: &ScrfdSpec, ins: &[Map]) -> [Map; 3] {
    let c = spec.neck.channels;
    let conv =
        |b: &mut Builder, name: &str, (src, dst): (Map, Map), taps: Taps, res: Option<Map>| {
            b.conv(name, (src, dst), taps, Activation::None, res);
        };
    let lat2 = b.map(ins[2].hw, c);
    conv(b, "neck.lateral.2", (ins[2], lat2), Taps::new(1, 1), None);
    let up2 = upsample(b, lat2);
    let mid = b.map(ins[1].hw, c);
    conv(
        b,
        "neck.lateral.1",
        (ins[1], mid),
        Taps::new(1, 1),
        Some(up2),
    );
    let up1 = upsample(b, mid);
    let top = b.map(ins[0].hw, c);
    conv(
        b,
        "neck.lateral.0",
        (ins[0], top),
        Taps::new(1, 1),
        Some(up1),
    );
    let fpn0 = b.map(top.hw, c);
    conv(b, "neck.fpn.0", (top, fpn0), Taps::new(3, 1), None);
    let fpn1 = b.map(mid.hw, c);
    conv(b, "neck.fpn.1", (mid, fpn1), Taps::new(3, 1), None);
    let fpn2 = b.map(lat2.hw, c);
    conv(b, "neck.fpn.2", (lat2, fpn2), Taps::new(3, 1), None);
    let p1 = b.map(fpn1.hw, c);
    conv(b, "neck.down.0", (fpn0, p1), Taps::new(3, 2), Some(fpn1));
    let p2 = b.map(fpn2.hw, c);
    conv(b, "neck.down.1", (p1, p2), Taps::new(3, 2), Some(fpn2));
    let out1 = b.map(p1.hw, c);
    conv(b, "neck.pafpn.0", (p1, out1), Taps::new(3, 1), None);
    let out2 = b.map(p2.hw, c);
    conv(b, "neck.pafpn.1", (p2, out2), Taps::new(3, 1), None);
    [fpn0, out1, out2]
}

/// The three levels' heads into one output buffer; returns it.
fn head(b: &mut Builder, spec: &ScrfdSpec, feats: &[Map; 3]) -> BufferId {
    let h = &spec.head;
    let per_cell = 15 * h.anchors;
    let rows: usize = feats.iter().map(|f| f.hw.0 * f.hw.1).sum();
    let out = b.buffer(rows, per_cell);
    let mut row_off = 0;
    for (level, f) in feats.iter().enumerate() {
        let mut t = *f;
        for i in 0..h.tower {
            let next = b.map(f.hw, h.feat);
            b.conv(
                &format!("head.{level}.tower.{i}"),
                (t, next),
                Taps::new(3, 1),
                Activation::Relu,
                None,
            );
            t = next;
        }
        let part = |c_off: usize, c: usize| Map {
            view: View {
                buf: out.buf,
                c_off,
                c,
                row_off,
            },
            hw: f.hw,
            real: c,
        };
        let a = h.anchors;
        // The class score has a sigmoid, so it is a launch of its own; the box distances and the
        // keypoints read the tower alike with no activation and sit side by side in the output.
        b.conv(
            &format!("head.{level}.cls"),
            (t, part(0, a)),
            Taps::new(3, 1),
            Activation::Sigmoid,
            None,
        );
        b.conv_siblings(
            [&format!("head.{level}.reg"), &format!("head.{level}.kps")],
            (t, part(a, 14 * a)),
            (4 * a, 10 * a),
            (Taps::new(3, 1), Activation::None),
        );
        row_off += f.hw.0 * f.hw.1;
    }
    out.buf
}

/// The cells of each level for an input of `input_hw` (the rows of the output buffer by level).
#[must_use]
pub(crate) fn level_hw(input_hw: (usize, usize)) -> [(usize, usize); 3] {
    STRIDES.map(|s| (input_hw.0 / s, input_hw.1 / s))
}
