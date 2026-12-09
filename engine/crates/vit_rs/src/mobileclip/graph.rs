//! The lowering of an [`MciSpec`] to a `gpu_nn` [`gpu_nn::net::Program`] (card P4.4): the MobileCLIP2-S2 image
//! tower, folded at conversion, as flat launches over NHWC buffers (a map of `h * w` pixels is a
//! buffer of `h * w` rows of `c` channels).
//!
//! ```text
//! stem          First (3x3 stride 2 from the uint8 planes, /255 in the kernel) -> Gelu ->
//!               depthwise 3x3 stride 2 -> Gelu -> Linear (1x1) -> Gelu
//! stage i       [position encoding: depthwise]  then per block
//!                 RepMixer:   depthwise (identity and layer scale folded in)
//!                 attention:  Linear (qkv) -> Sdpa -> Linear (proj, residual = stream)
//!                 conv-FFN:   depthwise -> Linear (fc1) -> Gelu -> Linear (fc2, residual = stream)
//! downsampling  depthwise (stride 2, the channel multiplier doubles the width) ->
//!               [squeeze-excite: GlobalPool -> 1x1 conv ReLU -> 1x1 conv sigmoid -> ChannelScale]
//!               -> Gelu -> Linear (1x1) -> Gelu
//! head          depthwise -> squeeze-excite -> Gelu -> GlobalPool -> Linear (proj, no bias) -> L2Norm
//! ```
//!
//! A depthwise convolution cannot write the buffer it reads, so a stage keeps two stream buffers
//! and swaps them; a Linear with the stream as its residual writes it in place. A 1x1 convolution on
//! a map is a Linear over its pixels; the squeeze-excite's two on the pooled `[1][c]` row are 1x1
//! `Conv` steps, which carry the `ReLU` and the sigmoid.

use gpu_nn::net::clip::ChannelScale;
use gpu_nn::net::heads::GlobalPool;
use gpu_nn::net::vit::{InPlace, L2Norm, Linear, Sdpa};
use gpu_nn::net::{Conv, ConvKind, FirstConv, ProgramInput, Step, View};
use gpu_nn::shape::Activation;

use super::spec::{MciSpec, Mixer, out_side};
use super::tensors::squeeze_width;
use crate::SpecError;
use crate::arch::builder::{Builder, channels};
use crate::clip::{Lowered, Recipe};
use crate::manifest::Manifest;

/// Where a lowering stops, for the tests that compare an intermediate stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// After the stage the reference calls `name` (`stem`, `cpe3`, `stage0`, `down0`, ...,
    /// `head_conv`): its map, `[h * w][c]`.
    Stage(String),
    /// The head's mean over the pixels, `[1][head_width]`.
    Pooled,
    /// The embedding, `[1][output_dim]`, L2-normalised.
    Embedding,
}

struct Tower<'a> {
    b: Builder<Recipe>,
    spec: &'a MciSpec,
    /// `(name, the map, steps so far)` at every stage the reference reports.
    marks: Vec<(String, View, usize)>,
}

impl Tower<'_> {
    fn mark(&mut self, name: impl Into<String>, map: View) {
        self.marks.push((name.into(), map, self.b.steps_len()));
    }

    fn gelu(&mut self, x: View, rows: usize) {
        self.b.push(Step::Gelu(InPlace { x, rows }));
    }

    /// A depthwise convolution of `name` (`.weight`, `.bias`) from `src` into `dst`, whose channels
    /// are a whole multiple of `src`'s.
    fn depthwise(
        &mut self,
        name: &str,
        (src, dst): (View, View),
        (in_hw, k, stride): ((usize, usize), usize, usize),
    ) {
        let weight = self.b.weight(
            Recipe::DepthwiseTaps {
                name: format!("{name}.weight"),
                oc: dst.c,
                k,
            },
            k * k * dst.c,
        );
        let bias = self.b.plain(&format!("{name}.bias"), dst.c);
        self.b.push(Step::Conv(Conv {
            kind: ConvKind::Depthwise,
            src,
            dst,
            residual: None,
            weight,
            bias,
            wc: dst.c,
            k,
            stride,
            pad: k / 2,
            act: Activation::None,
            in_hw,
        }));
    }

    /// A 1x1 convolution of the pooled `[1][c]` row, the weights `[oc][ic]` as they are.
    fn one_by_one(&mut self, name: &str, (src, dst): (View, View), act: Activation) {
        let weight = self.b.plain(&format!("{name}.weight"), dst.c * src.c);
        let bias = self.b.plain(&format!("{name}.bias"), dst.c);
        self.b.push(Step::Conv(Conv {
            kind: ConvKind::Dense,
            src,
            dst,
            residual: None,
            weight,
            bias,
            wc: src.c,
            k: 1,
            stride: 1,
            pad: 0,
            act,
            in_hw: (1, 1),
        }));
    }

    /// The squeeze-excite gate `prefix` applied to `map` in place.
    fn squeeze_excite(&mut self, prefix: &str, map: View, hw: (usize, usize), rd: usize) {
        let c = map.c;
        let squeezed = self.b.buffer(1, c);
        let hidden = self.b.buffer(1, rd);
        let gate = self.b.buffer(1, c);
        self.b.push(Step::GlobalPool(GlobalPool {
            src: map,
            dst: squeezed,
            in_hw: hw,
        }));
        self.one_by_one(
            &format!("{prefix}.reduce"),
            (squeezed, hidden),
            Activation::Relu,
        );
        self.one_by_one(
            &format!("{prefix}.expand"),
            (hidden, gate),
            Activation::Sigmoid,
        );
        self.b
            .push(Step::ChannelScale(ChannelScale { x: map, gate, hw }));
    }

    /// `stream + fc2(gelu(fc1(dw(stream))))`, the stream updated in place; `scratch` is the buffer
    /// the depthwise convolution writes.
    fn conv_ffn(
        &mut self,
        p: &str,
        (stream, scratch): (View, View),
        hw: (usize, usize),
        hidden: View,
    ) {
        let rows = hw.0 * hw.1;
        self.depthwise(
            &format!("{p}.dw"),
            (stream, scratch),
            (hw, self.spec.ffn_kernel, 1),
        );
        self.b
            .linear(&format!("{p}.fc1"), (scratch, hidden, None), rows);
        self.gelu(hidden, rows);
        self.b
            .linear(&format!("{p}.fc2"), (hidden, stream, Some(stream)), rows);
    }

    /// `stream + proj(attention(qkv(stream)))` over the pixels as tokens, in place.
    fn attention(&mut self, p: &str, stream: View, rows: usize, (qkv, ctx): (View, View)) {
        let (c, hd) = (stream.c, self.spec.head_dim);
        self.b
            .linear(&format!("{p}.qkv"), (stream, qkv, None), rows);
        self.b.push(Step::Sdpa(Sdpa {
            q: channels(qkv, 0, c),
            k: channels(qkv, c, c),
            v: channels(qkv, 2 * c, c),
            out: ctx,
            lq: rows,
            lk: rows,
            heads: c / hd,
            head_dim: hd,
            scale: (hd as f32).powf(-0.5),
            causal: false,
        }));
        self.b
            .linear(&format!("{p}.proj"), (ctx, stream, Some(stream)), rows);
    }

    /// Stage `i` over the stream `x` of `hw` pixels; returns the stream (one of two buffers).
    fn stage(&mut self, i: usize, mut x: View, hw: (usize, usize)) -> View {
        let spec = self.spec;
        let (c, rows) = (spec.embed_dims[i], hw.0 * hw.1);
        let mut other = self.b.buffer(rows, c);
        let hidden = self.b.buffer(rows, spec.hidden(i));
        let mixer = spec.mixers()[i];
        let attn = (mixer == Mixer::Attention)
            .then(|| (self.b.buffer(rows, 3 * c), self.b.buffer(rows, c)));
        if spec.cpe_stages[i] {
            self.depthwise(&format!("cpe{i}"), (x, other), (hw, spec.cpe_kernel, 1));
            std::mem::swap(&mut x, &mut other);
            self.mark(format!("cpe{i}"), x);
        }
        for j in 0..spec.layers[i] {
            let p = format!("stages.{i}.{j}");
            match attn {
                None => {
                    self.depthwise(
                        &format!("{p}.mixer"),
                        (x, other),
                        (hw, spec.repmixer_kernel, 1),
                    );
                    std::mem::swap(&mut x, &mut other);
                }
                Some(buffers) => self.attention(&p, x, rows, buffers),
            }
            self.conv_ffn(&p, (x, other), hw, hidden);
        }
        self.mark(format!("stage{i}"), x);
        x
    }

    /// Downsampling `i`: the next stage's input stream and its map size.
    fn down(
        &mut self,
        i: usize,
        x: View,
        hw: (usize, usize),
        rd: Option<usize>,
    ) -> (View, (usize, usize)) {
        let spec = self.spec;
        let n = spec.embed_dims[i + 1];
        let p = format!("downs.{i}");
        let out_hw = (
            out_side(hw.0, spec.down_kernel, spec.down_stride),
            out_side(hw.1, spec.down_kernel, spec.down_stride),
        );
        let rows = out_hw.0 * out_hw.1;
        let widened = self.b.buffer(rows, n);
        self.depthwise(
            &format!("{p}.dw"),
            (x, widened),
            (hw, spec.down_kernel, spec.down_stride),
        );
        if let Some(rd) = rd {
            self.squeeze_excite(&format!("{p}.se"), widened, out_hw, rd);
        }
        self.gelu(widened, rows);
        let mixed = self.b.buffer(rows, n);
        self.b
            .linear(&format!("{p}.pw"), (widened, mixed, None), rows);
        self.gelu(mixed, rows);
        self.mark(format!("down{i}"), mixed);
        (mixed, out_hw)
    }

    /// The patch stem; returns the stream and its map size.
    fn stem(&mut self) -> (View, (usize, usize)) {
        let spec = self.spec;
        let (size, c0) = (spec.size(), spec.embed_dims[0]);
        let first_hw = (out_side(size, 3, 2), out_side(size, 3, 2));
        let second_hw = (out_side(first_hw.0, 3, 2), out_side(first_hw.1, 3, 2));
        let a = self.b.buffer(first_hw.0 * first_hw.1, c0);
        let weight = self.b.weight(
            Recipe::DenseTaps {
                name: "stem.0.weight".to_owned(),
                oc: c0,
                ic: 3,
                k: 3,
            },
            c0 * 9 * 3,
        );
        let bias = self.b.plain("stem.0.bias", c0);
        self.b.push(Step::First(FirstConv {
            dst: a,
            weight,
            bias,
            wc: 3,
            k: 3,
            stride: 2,
            pad: 1,
            act: Activation::None,
            centred: false,
            in_hw: (size, size),
        }));
        self.gelu(a, first_hw.0 * first_hw.1);
        let rows = second_hw.0 * second_hw.1;
        let b = self.b.buffer(rows, c0);
        self.depthwise("stem.1", (a, b), (first_hw, 3, 2));
        self.gelu(b, rows);
        let c = self.b.buffer(rows, c0);
        self.b.linear("stem.2", (b, c, None), rows);
        self.gelu(c, rows);
        self.mark("stem", c);
        (c, second_hw)
    }

    /// The head up to the projection; returns the pooled row, the projected row and the number of
    /// steps up to and including the pooling. Marks `head_conv`.
    fn head(&mut self, x: View, hw: (usize, usize), rd: usize) -> (View, View, usize) {
        let spec = self.spec;
        let (wide, rows) = (spec.head_width(), hw.0 * hw.1);
        let map = self.b.buffer(rows, wide);
        self.depthwise("head.dw", (x, map), (hw, spec.head_kernel, 1));
        self.squeeze_excite("head.se", map, hw, rd);
        self.gelu(map, rows);
        self.mark("head_conv", map);
        let pooled = self.b.buffer(1, wide);
        self.b.push(Step::GlobalPool(GlobalPool {
            src: map,
            dst: pooled,
            in_hw: hw,
        }));
        let pooled_end = self.b.steps_len();
        let projected = self.b.buffer(1, spec.output_dim);
        let weight = self.b.weight(
            Recipe::Transposed {
                name: "head.proj".to_owned(),
                rows: wide,
                cols: spec.output_dim,
            },
            spec.output_dim * wide,
        );
        let bias = self.b.weight(Recipe::Zeros, spec.output_dim);
        self.b.push(Step::Linear(Linear {
            src: pooled,
            dst: projected,
            residual: None,
            weight,
            bias,
            rows: 1,
        }));
        (pooled, projected, pooled_end)
    }
}

/// Lowers `spec` at its one input size and stops where asked; `manifest` supplies the squeeze
/// widths, the one number the spec does not carry.
///
/// # Errors
///
/// [`SpecError::Tensors`] for a squeeze-excite block the manifest does not list; [`SpecError::Spec`]
/// for a stop at a stage the tower does not have.
pub fn lower(spec: &MciSpec, manifest: &Manifest, stop: &Stop) -> Result<Lowered, SpecError> {
    let mut t = Tower {
        b: Builder::new(),
        spec,
        marks: Vec::new(),
    };
    let (mut x, mut hw) = t.stem();
    let stages = spec.layers.len();
    for i in 0..stages {
        x = t.stage(i, x, hw);
        if i + 1 < stages {
            let rd = if spec.se_downsamples[i + 1] {
                Some(squeeze_width(manifest, &format!("downs.{i}.se"))?)
            } else {
                None
            };
            (x, hw) = t.down(i, x, hw, rd);
        }
    }
    let rd = squeeze_width(manifest, "head.se")?;
    let (pooled, projected, pooled_steps) = t.head(x, hw, rd);
    let embedding = t.b.buffer(1, spec.output_dim);
    t.b.push(Step::L2Norm(L2Norm {
        src: projected,
        dst: embedding,
        rows: 1,
        eps: 1e-12,
    }));
    let (steps, output) = match stop {
        Stop::Embedding => (t.b.steps_len(), embedding),
        Stop::Pooled => (pooled_steps, pooled),
        Stop::Stage(name) => {
            let (_, map, steps) = t
                .marks
                .iter()
                .find(|(n, _, _)| n == name)
                .ok_or_else(|| SpecError::Spec(format!("the tower has no stage `{name}`")))?;
            (*steps, *map)
        }
    };
    t.b.truncate_steps(steps);
    Ok(t.b.lowered(
        ProgramInput::Planes {
            hw: (spec.size(), spec.size()),
        },
        output.buf,
    ))
}
