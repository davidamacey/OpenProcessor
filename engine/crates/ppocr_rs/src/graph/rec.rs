//! The recogniser at one input width: body, the tail that makes one token per column of the pooled
//! map, the transformer layers and the class head.

use gpu_nn::net::fp16::Precision;
use gpu_nn::net::heads::Softmax;
use gpu_nn::net::vit::{LayerNorm, Sdpa};
use gpu_nn::net::{Step, View};
use gpu_nn::shape::{Activation, WindowMode};

use super::Lowered;
use super::body::{BodySpec, Low, WindowGeometry, linear, lower_body, planes};
use super::builder::{Builder, ConvSpec, ConvWeights, Map};
use crate::SpecError;
use crate::buckets::Shape;
use crate::spec::{REC_HEIGHT, RecSpec};
use crate::weights::Recipe;

/// The narrowest and widest line the recogniser is built for (the widest of the shipped
/// optimisation profile).
pub const MIN_WIDTH: usize = 16;
/// The widest input.
pub const MAX_WIDTH: usize = 2048;

/// The probability of a class that the padding adds to the head: none (a logit of minus `1e30`).
pub const PAD_LOGIT: f32 = -1.0e30;

/// The recogniser for lines of `REC_HEIGHT` rows and `width` columns.
///
/// The program answers `[tokens][classes padded to a multiple of four]` probabilities per image;
/// the padded columns are zero.
///
/// # Errors
///
/// [`SpecError::Shape`] for a width that is not a bucket of the recogniser.
pub fn lower_rec(spec: &RecSpec, width: usize) -> Result<Lowered, SpecError> {
    lower_rec_at(spec, width, Precision::Fp32)
}

/// [`lower_rec`] for `precision` (see [`super::lower_det_at`]).
///
/// # Errors
///
/// As [`lower_rec`].
pub fn lower_rec_at(
    spec: &RecSpec,
    width: usize,
    precision: Precision,
) -> Result<Lowered, SpecError> {
    Shape::rec(width)?;
    let hw = (REC_HEIGHT, width);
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
    let (skip, stream) = tail(&mut low, spec.width, outs[outs.len() - 1])?;
    let tokens = stream.hw.1;
    let norm = low.b.map((1, tokens), spec.width);
    for (i, layer) in spec.layers.iter().enumerate() {
        transformer_layer(&mut low, spec, (i, layer.eps, layer.hidden), (stream, norm));
        low.mark(&format!("layer{i}"), stream);
    }
    layer_norm(
        &mut low.b,
        "norm",
        (stream.view, norm.view),
        (tokens, spec.norm_eps),
    );
    // `normed + skip`: a depthwise 1 x 1 convolution of weight 1 with the skip as its residual.
    let features = low.b.map((1, tokens), spec.width);
    let ones = low.b.weight(Recipe::Ones, spec.width);
    let zeros = low.b.weight(Recipe::Zeros, spec.width);
    low.b.conv(
        ConvSpec::depthwise(1, 1, Activation::None),
        (norm, features.view),
        ConvWeights {
            weight: ones,
            bias: zeros,
        },
        Some(skip.view),
    );
    low.mark("features", features);
    let classes = spec.padded_classes();
    let logits = low.b.map((1, tokens), classes);
    head(&mut low.b, spec, (features.view, logits.view), tokens);
    low.mark("logits", logits);
    let probabilities = low.b.map((1, tokens), classes);
    low.b.push(Step::Softmax(Softmax {
        src: logits.view,
        dst: probabilities.view,
        rows: tokens,
    }));
    low.mark("probabilities", probabilities);
    let (program, weights) = low.b.finish(planes(hw), probabilities.view.buf);
    Ok(Lowered {
        program,
        weights,
        stages: low.stages,
    })
}

/// The tail: the body's output pooled to one row, then two 1 x 1 convolutions (a skip and a branch)
/// and a depthwise 1 x 7 convolution of the branch added to it; returns the skip and the token
/// stream (one token per column).
fn tail(low: &mut Low, w: usize, last: Map) -> Result<(Map, Map), SpecError> {
    if last.hw.0 != 3 {
        return Err(SpecError::Shape(format!(
            "the body leaves {} rows, the pool wants 3",
            last.hw.0
        )));
    }
    let tokens = (last.hw.1 - 2) / 2 + 1;
    let pooled = low.b.map((1, tokens), last.view.c);
    low.window(
        last,
        pooled.view,
        WindowGeometry {
            mode: WindowMode::Mean,
            window: (3, 2),
            stride: (3, 2),
            pad_end: (0, 0),
        },
    );
    let silu = ConvSpec::dense(1, 1, Activation::Silu);
    let skip = low.b.conv_layer("tail.a", silu, (pooled, w), true);
    low.mark("tail_a", skip);
    let branch = low.b.conv_layer("tail.b", silu, (pooled, w), true);
    low.mark("tail_b", branch);
    let stream = low.b.map((1, tokens), w);
    let weight = low.b.weight(
        Recipe::DepthwiseTaps {
            name: "tail.dw.weight".into(),
            c: w,
            kernel: (1, 7),
            k: 7,
        },
        49 * w,
    );
    let bias = low.b.plain("tail.dw.bias", w);
    low.b.conv(
        ConvSpec::depthwise(7, 1, Activation::Silu),
        (branch, stream.view),
        ConvWeights { weight, bias },
        Some(branch.view),
    );
    low.mark("tail", stream);
    low.mark("tokens", stream);
    Ok((skip, stream))
}

/// One pre-norm layer over the token stream, in place: attention with its output projection added
/// to the stream, then a `SiLU` MLP added to it; `norm` is the layer-norm scratch.
fn transformer_layer(
    low: &mut Low,
    spec: &RecSpec,
    (i, eps, hidden): (usize, [f32; 2], usize),
    (stream, norm): (Map, Map),
) {
    let (w, tokens) = (spec.width, stream.hw.1);
    let name = format!("layers.{i}");
    let qkv = low.b.map((1, tokens), 3 * w);
    let ctx = low.b.map((1, tokens), w);
    layer_norm(
        &mut low.b,
        &format!("{name}.ln1"),
        (stream.view, norm.view),
        (tokens, eps[0]),
    );
    linear(
        &mut low.b,
        &format!("{name}.qkv"),
        (norm.view, qkv.view),
        (None, tokens),
    );
    let dh = w / spec.heads;
    low.b.push(Step::Sdpa(Sdpa {
        q: Builder::channels(qkv.view, 0, w),
        k: Builder::channels(qkv.view, w, w),
        v: Builder::channels(qkv.view, 2 * w, w),
        out: ctx.view,
        lq: tokens,
        lk: tokens,
        heads: spec.heads,
        head_dim: dh,
        scale: (dh as f32).powf(-0.5),
        causal: false,
    }));
    linear(
        &mut low.b,
        &format!("{name}.proj"),
        (ctx.view, stream.view),
        (Some(stream.view), tokens),
    );
    layer_norm(
        &mut low.b,
        &format!("{name}.ln2"),
        (stream.view, norm.view),
        (tokens, eps[1]),
    );
    let mid = low.b.conv_layer(
        &format!("{name}.fc1"),
        ConvSpec::dense(1, 1, Activation::Silu),
        (norm, hidden),
        true,
    );
    linear(
        &mut low.b,
        &format!("{name}.fc2"),
        (mid.view, stream.view),
        (Some(stream.view), tokens),
    );
}

fn layer_norm(b: &mut Builder, name: &str, (src, dst): (View, View), (rows, eps): (usize, f32)) {
    let weight = b.plain(&format!("{name}.weight"), src.c);
    let bias = b.plain(&format!("{name}.bias"), src.c);
    b.push(Step::LayerNorm(LayerNorm {
        src,
        dst,
        weight,
        bias,
        rows,
        eps,
    }));
}

/// The class head, its weight and bias padded to `classes` rows (the pad classes' logits are minus
/// `1e30`, so their probability is zero).
fn head(b: &mut Builder, spec: &RecSpec, (src, dst): (View, View), rows: usize) {
    let padded = spec.padded_classes();
    let weight = b.weight(
        Recipe::PaddedRows {
            name: "head.weight".into(),
            rows: spec.classes,
            width: spec.width,
            padded,
            fill: 0.0,
        },
        padded * spec.width,
    );
    let bias = b.weight(
        Recipe::PaddedRows {
            name: "head.bias".into(),
            rows: spec.classes,
            width: 1,
            padded,
            fill: PAD_LOGIT,
        },
        padded,
    );
    b.push(Step::Linear(gpu_nn::net::vit::Linear {
        src,
        dst,
        residual: None,
        weight,
        bias,
        rows,
    }));
}
