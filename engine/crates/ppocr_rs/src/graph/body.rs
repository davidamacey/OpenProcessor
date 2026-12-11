//! The body both networks share: the normalising first layer, the stem, the 1 x 1 convolution and
//! the stack of depthwise blocks.

use std::collections::BTreeMap;

use gpu_nn::net::clip::ChannelScale;
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::heads::GlobalPool;
use gpu_nn::net::vit::{InPlace, Linear};
use gpu_nn::net::{FirstConv, ProgramInput, Step, Window};
use gpu_nn::shape::{Activation, WindowMode};

use super::Stage;
use super::builder::{Builder, ConvSpec, ConvWeights, Map};
use crate::spec::{BlockSpec, InputSpec};
use crate::weights::Recipe;

/// The channels of the normalised input map in an FP16 program: the three planes padded with zero
/// channels to a whole 16-byte row, which the tensor-core convolution after it reads.
pub const FP16_INPUT_CHANNELS: usize = 8;

/// A program under construction with its stages.
#[derive(Debug)]
pub struct Low {
    /// Buffers, weights and steps.
    pub b: Builder,
    /// The stages marked so far.
    pub stages: BTreeMap<String, Stage>,
    /// The precision the program is lowered for: the FP16 form differs in the width of the input map
    /// (three channels cannot feed a tensor-core convolution).
    pub precision: Precision,
}

impl Low {
    /// An empty program lowered for `precision`.
    #[must_use]
    pub fn at(precision: Precision) -> Self {
        Self {
            b: Builder::default(),
            stages: BTreeMap::new(),
            precision,
        }
    }

    /// Records `map` as the stage `name`, complete after the steps queued so far.
    pub fn mark(&mut self, name: &str, map: Map) {
        self.stages.insert(
            name.to_owned(),
            Stage {
                steps: self.b.steps_len(),
                view: map.view,
                hw: map.hw,
            },
        );
    }

    /// `hw` pixels of the program's `uint8` input, normalised into a 3-channel map.
    pub fn normalise(&mut self, hw: (usize, usize), input: &InputSpec) -> Map {
        let oc = match self.precision {
            Precision::Fp32 => 3,
            Precision::Fp16 => FP16_INPUT_CHANNELS,
        };
        let dst = self.b.map(hw, oc);
        let weight = self
            .b
            .weight(Recipe::NormWeight { std: input.std, oc }, oc * 3);
        let bias = self.b.weight(
            Recipe::NormBias {
                mean: input.mean,
                std: input.std,
                oc,
            },
            oc,
        );
        self.b.push(Step::First(FirstConv {
            dst: dst.view,
            weight,
            bias,
            wc: 3,
            k: 1,
            stride: 1,
            pad: 0,
            act: Activation::None,
            centred: false,
            in_hw: hw,
        }));
        dst
    }

    /// A window pool of `src` into `dst` (an output of the size the window makes).
    pub fn window(&mut self, src: Map, dst: gpu_nn::net::View, shape: WindowGeometry) {
        self.b.push(Step::Window(Window {
            mode: shape.mode,
            src: src.view,
            dst,
            in_hw: src.hw,
            window: shape.window,
            stride: shape.stride,
            pad_end: shape.pad_end,
        }));
    }

    /// The upsample by 2 of `src` into `dst`.
    pub fn up2(&mut self, src: Map, dst: gpu_nn::net::View) {
        self.b.push(Step::Upsample2(gpu_nn::net::Pool {
            src: src.view,
            dst,
            in_hw: src.hw,
        }));
    }
}

/// A window pool's geometry.
#[derive(Debug, Clone, Copy)]
pub struct WindowGeometry {
    /// Maximum or mean.
    pub mode: WindowMode,
    /// Window height and width.
    pub window: (usize, usize),
    /// Stride down and across.
    pub stride: (usize, usize),
    /// End padding down and across.
    pub pad_end: (usize, usize),
}

/// What [`lower_body`] needs of a network.
#[derive(Debug, Clone, Copy)]
pub struct BodySpec<'a> {
    /// The four stem widths.
    pub stem: [usize; 4],
    /// The 1 x 1 convolution's width.
    pub pre: usize,
    /// The blocks.
    pub blocks: &'a [BlockSpec],
    /// The input normalisation.
    pub input: &'a InputSpec,
}

/// The stem, `pre` and the blocks; returns every block's output.
pub fn lower_body(low: &mut Low, spec: BodySpec<'_>, hw: (usize, usize)) -> Vec<Map> {
    let [c0, c1, c2, c3] = spec.stem;
    let x = low.normalise(hw, spec.input);
    let relu = |k, s| ConvSpec::dense(k, s, Activation::Relu);
    let a = if x.view.c == 3 {
        low.b.conv_layer("stem.conv0", relu(3, 2), (x, c0), true)
    } else {
        low.b
            .conv_layer_padded("stem.conv0", relu(3, 2), (x, c0), 3)
    };
    // `SAME_UPPER` 2 x 2 convolutions as 3 x 3 with a zero first row and column.
    let b1 = {
        let w = end_padded(&mut low.b, "stem.conv1", (a.view.c, c1));
        let dst = low.b.map(a.hw, c1);
        low.b.conv(relu(3, 1), (a, dst.view), w, None);
        dst
    };
    let joined = low.b.map(a.hw, c0 + c2);
    {
        let w = end_padded(&mut low.b, "stem.conv2", (c1, c2));
        let dst = Builder::channels(joined.view, c0, c2);
        low.b.conv(relu(3, 1), (b1, dst), w, None);
    }
    low.window(
        a,
        Builder::channels(joined.view, 0, c0),
        WindowGeometry {
            mode: WindowMode::Max,
            window: (2, 2),
            stride: (1, 1),
            pad_end: (1, 1),
        },
    );
    let t = low
        .b
        .conv_layer("stem.conv3", relu(3, 2), (joined, c3), true);
    low.mark("stem", t);
    let mut cur = low.b.conv_layer("pre", relu(1, 1), (t, spec.pre), true);
    low.mark("pre", cur);
    let mut outs = Vec::with_capacity(spec.blocks.len());
    for (i, blk) in spec.blocks.iter().enumerate() {
        cur = block(low, &format!("blocks.{i}"), blk, cur);
        low.mark(&format!("block{i}"), cur);
        outs.push(cur);
    }
    outs
}

fn end_padded(b: &mut Builder, name: &str, (ic, oc): (usize, usize)) -> ConvWeights {
    ConvWeights {
        weight: b.weight(
            Recipe::EndPadded2To3 {
                name: format!("{name}.weight"),
                oc,
                ic,
            },
            oc * 9 * ic,
        ),
        bias: b.plain(&format!("{name}.bias"), oc),
    }
}

fn block(low: &mut Low, name: &str, blk: &BlockSpec, x: Map) -> Map {
    let rows_only = blk.stride == [2, 1];
    let stride = if blk.stride == [2, 2] { 2 } else { 1 };
    let mut d = low.b.conv_layer(
        &format!("{name}.dw"),
        ConvSpec::depthwise(3, stride, Activation::None),
        (x, blk.c_in),
        true,
    );
    if rows_only {
        let hw = ((d.hw.0 - 1) / 2 + 1, d.hw.1);
        let picked = low.b.map(hw, blk.c_in);
        low.window(
            d,
            picked.view,
            WindowGeometry {
                mode: WindowMode::Max,
                window: (1, 1),
                stride: (2, 1),
                pad_end: (0, 0),
            },
        );
        d = picked;
    }
    if blk.se > 0 {
        squeeze_excite(low, name, blk, d);
    }
    let px = d.hw.0 * d.hw.1;
    let hidden = low.b.map(d.hw, blk.hidden);
    linear(
        &mut low.b,
        &format!("{name}.pw1"),
        (d.view, hidden.view),
        (None, px),
    );
    low.b.push(Step::Gelu(InPlace {
        x: hidden.view,
        rows: px,
    }));
    if blk.residual {
        linear(
            &mut low.b,
            &format!("{name}.pw2"),
            (hidden.view, d.view),
            (Some(d.view), px),
        );
        d
    } else {
        let out = low.b.map(d.hw, blk.c_out);
        linear(
            &mut low.b,
            &format!("{name}.pw2"),
            (hidden.view, out.view),
            (None, px),
        );
        out
    }
}

/// `dst = src * W^T + b` of the tensors `{name}.weight` (`[out][in]`, a 1 x 1 convolution's bytes)
/// and `{name}.bias`.
pub fn linear(
    b: &mut Builder,
    name: &str,
    (src, dst): (gpu_nn::net::View, gpu_nn::net::View),
    (residual, rows): (Option<gpu_nn::net::View>, usize),
) {
    let weight = b.plain(&format!("{name}.weight"), dst.c * src.c);
    let bias = b.plain(&format!("{name}.bias"), dst.c);
    b.push(Step::Linear(Linear {
        src,
        dst,
        residual,
        weight,
        bias,
        rows,
    }));
}

/// The squeeze-excite gate of a block: the mean of the map, two 1 x 1 convolutions (`ReLU`, then the
/// hard sigmoid) and the map times the result, in place.
fn squeeze_excite(low: &mut Low, name: &str, blk: &BlockSpec, d: Map) {
    let pooled = low.b.map((1, 1), blk.c_in);
    low.b.push(Step::GlobalPool(GlobalPool {
        src: d.view,
        dst: pooled.view,
        in_hw: d.hw,
    }));
    let s1 = low.b.conv_layer(
        &format!("{name}.se1"),
        ConvSpec::dense(1, 1, Activation::Relu),
        (pooled, blk.se),
        true,
    );
    let gate = low.b.conv_layer(
        &format!("{name}.se2"),
        ConvSpec::dense(1, 1, Activation::HardSigmoid),
        (s1, blk.c_in),
        true,
    );
    low.b.push(Step::ChannelScale(ChannelScale {
        x: d.view,
        gate: gate.view,
        hw: d.hw,
    }));
}

/// The detector's and recogniser's program input.
#[must_use]
pub fn planes(hw: (usize, usize)) -> ProgramInput {
    ProgramInput::Planes { hw }
}
