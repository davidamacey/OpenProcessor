//! The detector at one input size: body, feature pyramid, large-kernel neck, branch stacks and the
//! two transposed convolutions as phases.

use gpu_nn::net::fp16::Precision;
use gpu_nn::shape::Activation;

use super::Lowered;
use super::body::{BodySpec, Low, lower_body, planes};
use super::builder::{Builder, ConvSpec, ConvWeights, Map};
use crate::SpecError;
use crate::buckets::Shape;
use crate::spec::{DetSpec, LEVELS, NeckSpec};
use crate::weights::Recipe;

/// The smallest side the detector is built for (a multiple of 32).
pub const MIN_SIDE: usize = 32;
/// The largest side of the optimisation profile of the shipped `TensorRT` build.
pub const MAX_SIDE: usize = 1920;

fn none(k: usize, stride: usize) -> ConvSpec {
    ConvSpec::dense(k, stride, Activation::None)
}

/// The detector for an input of `hw` pixels (each a multiple of 32 in `32..=1920`).
///
/// The program answers `[rows][16]` per image, `rows = (h / 4) * (w / 4)`: the four phases of the
/// first transposed convolution times the four of the second, in the order
/// `(dy1, dx1, dy2, dx2)`; [`crate::decode::unshuffle_map`] makes the `[h][w]` map of it.
///
/// # Errors
///
/// [`SpecError::Shape`] for a size that is not a bucket of the detector.
pub fn lower_det(spec: &DetSpec, hw: (usize, usize)) -> Result<Lowered, SpecError> {
    lower_det_at(spec, hw, Precision::Fp32)
}

/// [`lower_det`] for `precision`: the FP16 form pads the normalised input map to
/// [`super::FP16_INPUT_CHANNELS`] channels (the first convolution reads zeros from the extra ones),
/// which a tensor-core convolution needs; every other step and weight is the FP32 program's.
///
/// # Errors
///
/// As [`lower_det`].
pub fn lower_det_at(
    spec: &DetSpec,
    hw: (usize, usize),
    precision: Precision,
) -> Result<Lowered, SpecError> {
    Shape::det(hw.0, hw.1)?;
    let mut low = Low::at(precision);
    let outs = lower_body(
        &mut low,
        BodySpec {
            stem: spec.stem,
            pre: spec.pre,
            blocks: &spec.blocks,
            input: &spec.input,
        },
        hw,
    );
    let taps: Vec<Map> = spec.taps.iter().map(|&i| outs[i]).collect();
    let n = &spec.neck;
    let p = pyramid(&mut low, n, &taps);
    let q: Vec<Map> = (0..LEVELS)
        .map(|t| {
            let y = large(
                &mut low,
                &format!("neck.lk{t}"),
                p[t],
                (n.inner, n.width, n.lk),
            );
            low.mark(&format!("lk{t}"), y);
            y
        })
        .collect();
    let r = bottom_up(&mut low, n, &q);
    let joined = stacks_and_join(&mut low, n, &r);
    let out = head(&mut low, n.width, joined);
    low.mark("map", out);
    let (program, weights) = low.b.finish(planes(hw), out.view.buf);
    Ok(Lowered {
        program,
        weights,
        stages: low.stages,
    })
}

/// The top-down pyramid: each level's 1 x 1 convolution adds the upsampled level below it.
fn pyramid(low: &mut Low, n: &NeckSpec, taps: &[Map]) -> Vec<Map> {
    let top = LEVELS - 1;
    let mut p = vec![low.b.conv_layer(
        &format!("neck.in{top}"),
        none(1, 1),
        (taps[top], n.inner),
        false,
    )];
    for t in (0..top).rev() {
        let below = p[0];
        let upsampled = low.b.map((2 * below.hw.0, 2 * below.hw.1), n.inner);
        low.up2(below, upsampled.view);
        let w = low.b.conv_weights(
            &format!("neck.in{t}"),
            none(1, 1),
            (taps[t].view.c, n.inner),
            false,
        );
        let dst = low.b.map(taps[t].hw, n.inner);
        low.b
            .conv(none(1, 1), (taps[t], dst.view), w, Some(upsampled.view));
        low.mark(&format!("fpn{t}"), dst);
        p.insert(0, dst);
    }
    p
}

/// A depthwise `lk x lk` convolution then a 1 x 1 convolution: `{name}.dw` and `{name}.pw`.
fn large(low: &mut Low, name: &str, x: Map, (c, width, lk): (usize, usize, usize)) -> Map {
    let dw = low.b.conv_layer(
        &format!("{name}.dw"),
        ConvSpec::depthwise(lk, 1, Activation::None),
        (x, c),
        true,
    );
    low.b.conv_layer(
        &format!("{name}.pw"),
        ConvSpec::dense(1, 1, Activation::None),
        (dw, width),
        true,
    )
}

/// Bottom-up: a stride-2 convolution of the finer level added to the coarser.
fn bottom_up(low: &mut Low, n: &NeckSpec, q: &[Map]) -> Vec<Map> {
    let mut r = vec![q[0]];
    for t in 0..LEVELS - 1 {
        let w = low.b.conv_weights(
            &format!("neck.down{t}"),
            none(3, 2),
            (n.width, n.width),
            false,
        );
        let dst = low.b.map(q[t + 1].hw, n.width);
        low.b
            .conv(none(3, 2), (r[t], dst.view), w, Some(q[t + 1].view));
        low.mark(&format!("bottom{}", t + 1), dst);
        r.push(dst);
    }
    r
}

/// The branch stacks, each added back to its level, and the four levels joined at the finest
/// resolution: the finest writes straight into the joined map, the others are upsampled into it.
fn stacks_and_join(low: &mut Low, n: &NeckSpec, r: &[Map]) -> Map {
    let joined = low.b.map(r[0].hw, LEVELS * n.width);
    let mut a = Vec::with_capacity(LEVELS);
    for (t, rt) in r.iter().enumerate() {
        let s = large(
            low,
            &format!("neck.refine{t}"),
            *rt,
            (n.width, n.width, n.lk),
        );
        low.mark(&format!("refine{t}"), s);
        let mut y = low
            .b
            .conv_layer(&format!("neck.asf{t}.reduce"), none(1, 1), (s, n.mid), true);
        for k in &n.ks {
            y = low
                .b
                .conv_layer(&format!("neck.asf{t}.k{k}"), none(*k, 1), (y, n.mid), true);
        }
        let expand = ConvSpec::dense(1, 1, Activation::Relu);
        let w = low.b.conv_weights(
            &format!("neck.asf{t}.expand"),
            expand,
            (n.mid, n.width),
            true,
        );
        let dst = if t > 0 {
            low.b.map(s.hw, n.width)
        } else {
            Map {
                view: Builder::channels(joined.view, (LEVELS - 1) * n.width, n.width),
                hw: s.hw,
            }
        };
        low.b.conv(expand, (y, dst.view), w, Some(s.view));
        low.mark(&format!("asf{t}"), dst);
        a.push(dst);
    }
    for (t, level) in a.iter().enumerate().skip(1) {
        let mut src = *level;
        for _ in 1..t {
            let next = low.b.map((2 * src.hw.0, 2 * src.hw.1), n.width);
            low.up2(src, next.view);
            src = next;
        }
        low.up2(
            src,
            Builder::channels(joined.view, (LEVELS - 1 - t) * n.width, n.width),
        );
    }
    low.mark("joined", joined);
    joined
}

/// The head: a 3 x 3 convolution, then the two transposed convolutions as phases; returns the
/// `[rows][16]` answer.
fn head(low: &mut Low, w: usize, joined: Map) -> Map {
    let fine = joined.hw;
    let hc = low.b.conv_layer(
        "head.conv",
        ConvSpec::dense(3, 1, Activation::Relu),
        (joined, w),
        true,
    );
    let up1 = low.b.map(fine, 4 * w);
    let w1 = phases(low, "head.up1", (w, w));
    low.b.conv(
        ConvSpec::dense(1, 1, Activation::Relu),
        (hc, up1.view),
        w1,
        None,
    );
    let w2 = phases(low, "head.up2", (w, 1));
    let out = low.b.map(fine, 16);
    for g in 0..4 {
        let src = Map {
            view: Builder::channels(up1.view, g * w, w),
            hw: fine,
        };
        low.b.conv(
            ConvSpec::dense(1, 1, Activation::Sigmoid),
            (src, Builder::channels(out.view, g * 4, 4)),
            w2,
            None,
        );
    }
    out
}

/// The four 1 x 1 convolutions of a transposed convolution's phases, as one weight and bias.
fn phases(low: &mut Low, name: &str, (ic, oc): (usize, usize)) -> ConvWeights {
    ConvWeights {
        weight: low.b.weight(
            Recipe::TransposedPhases {
                name: format!("{name}.weight"),
                ic,
                oc,
            },
            4 * oc * ic,
        ),
        bias: low.b.weight(
            Recipe::Repeated {
                name: format!("{name}.bias"),
                times: 4,
            },
            4 * oc,
        ),
    }
}
