//! The lowering of a [`CctSpec`] to a `gpu_nn` [`Program`] (plan section 4.1, card P3.2).
//!
//! One image's pass is
//!
//! ```text
//! stem      First (3x3, the uint8 planes divided by 255 inside the kernel, SiLU) -> MaxBlur (2x2
//!           max pool and the 3x3 stride-2 blur, padded at the end) -> Conv 3x3 SiLU x 3
//! embed     Conv (2x2 stride 2: the patch unfolding and the dense layer of the source, folded by
//!           the converter, SiLU) -> AddRows (position embedding)
//! block     DyT -> Linear (fused qkv) -> Sdpa -> Linear (out, residual = x) -> DyT -> Conv 1x1 SiLU
//!           -> Conv 1x1 SiLU (residual = x)
//! reducer   SetRows (the learned queries' projection, made at load) -> Linear (k and v of the
//!           tokens) -> Sdpa (slots queries over the tokens) -> SetRows (the queries) -> Linear (out,
//!           residual = the queries) -> DyT
//! post      blocks over the slots
//! head      Conv 1x1 (the per-slot dense layer) -> logits [slots][classes]
//! ```
//!
//! Attention heads are padded with zero channels to the width the tensor-core attention kernels take
//! (56 to 64, 28 to 32; [`attention_head_dim`]): the fused projections have `heads x padded` channels
//! per part, their weights carry zero rows ([`CctWeight::HeadRows`]), the output projection reads the
//! padded context through zero columns ([`CctWeight::HeadCols`]), and the softmax scale stays the
//! unpadded head's. The padding is exact: a zero channel adds `0.0` to every dot product and carries
//! a zero value.
//!
//! No step is new except [`MaxBlur`]. A dense layer followed by `SiLU` is a
//! 1 x 1 convolution (the convolution kernel's epilogue is `act(sum + bias) + residual`, which is
//! the layer and the residual of an MLP in one launch; cuBLASLt has no `SiLU` epilogue). Dynamic tanh,
//! `gamma * tanh(alpha * x) + beta`, is two depthwise 1 x 1 convolutions through the same epilogue,
//! using `tanh(z) = 2 sigmoid(2 z) - 1`: `sigmoid(2 alpha x)`, then `2 gamma * s + (beta - gamma)`; the
//! weights are made at load ([`CctWeight`]). The reference ([`super::reference`]) computes the
//! true `tanh`, so a test of this lowering against it proves the identity.

use gpu_nn::net::vit::{Linear, Rows, Sdpa};
use gpu_nn::net::{
    Conv, ConvKind, FirstConv, MaxBlur, Program, ProgramInput, Step, View, WeightId,
};
use gpu_nn::shape::Activation;

use super::spec::{CctSpec, attention_head_dim};
use crate::SpecError;
use crate::arch::builder::{Builder, WeightPlan, channels};

/// Attention heads padded with zero channels: `groups` heads of `from` channels become `groups`
/// heads of `to` channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadPad {
    /// Heads, counted over every part that is laid out head after head (q, k and v of a fused
    /// projection are `3 x heads`).
    pub groups: usize,
    /// Channels of a head in the checkpoint.
    pub from: usize,
    /// Channels of a head in the program, `from` or more.
    pub to: usize,
}

/// The head widths the attention runs at: the blocks' and the token reducer's.
#[derive(Debug, Clone, Copy)]
struct Heads {
    block: usize,
    reducer: usize,
}

impl Heads {
    /// Every head widened by `widen`.
    fn new(spec: &CctSpec, widen: fn(usize) -> usize) -> Self {
        Self {
            block: widen(spec.head_dim()),
            reducer: widen(spec.reducer_head_dim()),
        }
    }

    /// The blocks' heads: `groups` of them.
    fn block_pad(self, spec: &CctSpec, groups: usize) -> HeadPad {
        HeadPad {
            groups,
            from: spec.head_dim(),
            to: self.block,
        }
    }

    /// The reducer's heads: `groups` of them.
    fn reducer_pad(self, spec: &CctSpec, groups: usize) -> HeadPad {
        HeadPad {
            groups,
            from: spec.reducer_head_dim(),
            to: self.reducer,
        }
    }
}

/// Where a weight of the program comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CctWeight {
    /// A checkpoint tensor as it is.
    Plain(String),
    /// A convolution kernel `[oc][ic][k][k]` as `[oc][ky][kx][ic]`.
    ConvKernel {
        /// The tensor.
        name: String,
        /// Output channels.
        oc: usize,
        /// Input channels.
        ic: usize,
        /// Kernel side.
        k: usize,
    },
    /// The blur `[c][1][3][3]` as `[ky * 3 + kx][c]`.
    Blur {
        /// The tensor.
        name: String,
        /// Channels.
        c: usize,
    },
    /// `2 * alpha`, `c` times: the scale of the sigmoid form of the dynamic tanh named `prefix`.
    DytScale {
        /// The norm's tensors are `<prefix>.alpha`, `.weight`, `.bias`.
        prefix: String,
        /// Channels.
        c: usize,
    },
    /// `2 * gamma`: the gain after the sigmoid.
    DytGain {
        /// The norm.
        prefix: String,
        /// Channels.
        c: usize,
    },
    /// `beta - gamma`: the shift after the sigmoid.
    DytShift {
        /// The norm.
        prefix: String,
        /// Channels.
        c: usize,
    },
    /// A projection's output rows (or a bias, `cols` = 1) `[groups * from][cols]` as
    /// `[groups * to][cols]`: each head's rows followed by zero rows.
    HeadRows {
        /// The tensor.
        name: String,
        /// The padding.
        pad: HeadPad,
        /// Values per row.
        cols: usize,
    },
    /// An output projection's input columns `[rows][groups * from]` as `[rows][groups * to]`: zero
    /// columns after each head's, so the padded channels of the context weigh nothing.
    HeadCols {
        /// The tensor.
        name: String,
        /// The padding.
        pad: HeadPad,
    },
    /// Zeros: a bias of nothing.
    Zeros,
    /// The token reducer's queries through its query projection, `[slots][groups * to]` (zero
    /// channels after each head's): they do not depend on the image.
    ReducerQueries(HeadPad),
}

/// Where a lowering stops, for the tests that compare an intermediate stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// After the stem: NHWC `[h * w][channels]`.
    Stem,
    /// After the position embedding: `[tokens][width]`.
    Embedded,
    /// After this many blocks over the patches: `[tokens][width]`.
    Blocks(usize),
    /// After the token reducer: `[slots][width]`.
    Reduced,
    /// After this many blocks over the slots: `[slots][width]`.
    Post(usize),
    /// The logits, `[slots][classes]`.
    Logits,
}

/// The result of a lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The launches.
    pub program: Program,
    /// The weights the program reads, in [`WeightId`] order.
    pub weights: Vec<WeightPlan<CctWeight>>,
}

type B = Builder<CctWeight>;

impl B {
    fn plain(&mut self, name: &str, len: usize) -> WeightId {
        self.weight(CctWeight::Plain(name.to_owned()), len)
    }

    /// A weight of `pad.groups * from` rows of `cols` values, laid out as the padded heads.
    fn head_rows(&mut self, name: &str, pad: HeadPad, cols: usize) -> WeightId {
        let source = CctWeight::HeadRows {
            name: name.to_owned(),
            pad,
            cols,
        };
        self.weight(source, pad.groups * pad.to * cols)
    }

    /// A weight of `rows` rows over `pad.groups * from` input channels, laid out as the padded heads.
    fn head_cols(&mut self, name: &str, pad: HeadPad, rows: usize) -> WeightId {
        let source = CctWeight::HeadCols {
            name: name.to_owned(),
            pad,
        };
        self.weight(source, rows * pad.groups * pad.to)
    }
}

/// The scratch buffers of the blocks over `rows` tokens.
struct Scratch {
    heads: Heads,
    normed: View,
    qkv: View,
    ctx: View,
    hidden: View,
}

/// Lowers `spec` and stops where asked.
///
/// # Errors
///
/// [`SpecError::Spec`] for a stop after more blocks than the model has.
pub fn lower(spec: &CctSpec, stop: Stop) -> Result<Lowered, SpecError> {
    lower_with(spec, stop, attention_head_dim)
}

/// [`lower`] with the head widths the attention runs at chosen by `widen` (a width of at least the
/// head's own; the unit tests lower with the heads as they are to prove the padding exact).
fn lower_with(spec: &CctSpec, stop: Stop, widen: fn(usize) -> usize) -> Result<Lowered, SpecError> {
    let heads = Heads::new(spec, widen);
    let past = match stop {
        Stop::Blocks(n) => n > spec.layers,
        Stop::Post(n) => n > spec.post_layers,
        _ => false,
    };
    if past {
        return Err(SpecError::Spec(format!(
            "a stop after more blocks than the model has ({} and {})",
            spec.layers, spec.post_layers
        )));
    }
    let mut b = B::new();
    let stem = stem(&mut b, spec);
    let output = if stop == Stop::Stem {
        stem
    } else {
        let x = embed(&mut b, spec, stem);
        match stop {
            Stop::Embedded => x,
            Stop::Blocks(n) => {
                blocks(&mut b, (spec, heads), x, 0..n);
                x
            }
            _ => {
                blocks(&mut b, (spec, heads), x, 0..spec.layers);
                let reduced = reducer(&mut b, (spec, heads), x);
                match stop {
                    Stop::Reduced => reduced,
                    Stop::Post(n) => {
                        post(&mut b, (spec, heads), reduced, n);
                        reduced
                    }
                    _ => {
                        post(&mut b, (spec, heads), reduced, spec.post_layers);
                        head(&mut b, spec, reduced)
                    }
                }
            }
        }
    };
    let (program, weights) = b.finish(
        ProgramInput::Planes {
            hw: (spec.input_height, spec.input_width),
        },
        output.buf,
    );
    Ok(Lowered { program, weights })
}

/// The stem; returns its last activation, at `[h / 2 * w / 2][last channels]`.
fn stem(b: &mut B, spec: &CctSpec) -> View {
    let hw = (spec.input_height, spec.input_width);
    let half = ((hw.0 - 2) / 2 + 1, (hw.1 - 2) / 2 + 1);
    let c = &spec.stem_channels;
    let first = b.buffer(hw.0 * hw.1, c[0]);
    let weight = b.weight(
        CctWeight::ConvKernel {
            name: "stem.0.weight".to_owned(),
            oc: c[0],
            ic: 3,
            k: 3,
        },
        c[0] * 9 * 3,
    );
    let bias = b.plain("stem.0.bias", c[0]);
    b.push(Step::First(FirstConv {
        dst: first,
        weight,
        bias,
        wc: 3,
        k: 3,
        stride: 1,
        pad: 1,
        act: Activation::Silu,
        centred: false,
        in_hw: hw,
    }));
    let blurred = b.buffer(half.0 * half.1, c[0]);
    let blur = b.weight(
        CctWeight::Blur {
            name: "stem.blur.weight".to_owned(),
            c: c[0],
        },
        9 * c[0],
    );
    b.push(Step::MaxBlur(MaxBlur {
        src: first,
        dst: blurred,
        weight: blur,
        in_hw: hw,
    }));
    let mut x = blurred;
    for i in 1..c.len() {
        let dst = b.buffer(half.0 * half.1, c[i]);
        let weight = b.weight(
            CctWeight::ConvKernel {
                name: format!("stem.{i}.weight"),
                oc: c[i],
                ic: c[i - 1],
                k: 3,
            },
            c[i] * 9 * c[i - 1],
        );
        let bias = b.plain(&format!("stem.{i}.bias"), c[i]);
        b.push(Step::Conv(Conv {
            kind: ConvKind::Dense,
            src: x,
            dst,
            residual: None,
            weight,
            bias,
            wc: c[i - 1],
            k: 3,
            stride: 1,
            pad: 1,
            act: Activation::Silu,
            in_hw: half,
        }));
        x = dst;
    }
    x
}

/// The patch embedding and the position embedding; returns the residual stream.
fn embed(b: &mut B, spec: &CctSpec, stem: View) -> View {
    let (w, p) = (spec.width, spec.patch);
    let last = stem.c;
    let half = (spec.input_height / 2, spec.input_width / 2);
    let x = b.buffer(spec.tokens, w);
    let weight = b.weight(
        CctWeight::ConvKernel {
            name: "embed.weight".to_owned(),
            oc: w,
            ic: last,
            k: p,
        },
        w * p * p * last,
    );
    let bias = b.plain("embed.bias", w);
    b.push(Step::Conv(Conv {
        kind: ConvKind::Dense,
        src: stem,
        dst: x,
        residual: None,
        weight,
        bias,
        wc: last,
        k: p,
        stride: p,
        pad: 0,
        act: Activation::Silu,
        in_hw: half,
    }));
    let table = b.plain("pos_embed", spec.tokens * w);
    b.push(Step::AddRows(Rows {
        x,
        rows: spec.tokens,
        table,
    }));
    x
}

/// A dense layer over `rows` tokens as a 1 x 1 convolution: `act(src * weight^T + bias) (+ residual)`.
fn pointwise(
    b: &mut B,
    name: &str,
    (src, dst, residual): (View, View, Option<View>),
    rows: usize,
    (cin, cout): (usize, usize),
    act: Activation,
) {
    let weight = b.plain(&format!("{name}.weight"), cout * cin);
    let bias = b.plain(&format!("{name}.bias"), cout);
    b.push(Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual,
        weight,
        bias,
        wc: cin,
        k: 1,
        stride: 1,
        pad: 0,
        act,
        in_hw: (rows, 1),
    }));
}

/// Dynamic tanh `prefix` of `src` into `dst` (they may be one view): two depthwise 1 x 1
/// convolutions, `sigmoid(2 alpha x)` then `2 gamma * s + (beta - gamma)`.
fn dyt(b: &mut B, prefix: &str, (src, dst): (View, View), rows: usize) {
    let c = src.c;
    let own = |source: fn(String, usize) -> CctWeight| source(prefix.to_owned(), c);
    let steps = [
        (
            own(|prefix, c| CctWeight::DytScale { prefix, c }),
            CctWeight::Zeros,
            Activation::Sigmoid,
            src,
        ),
        (
            own(|prefix, c| CctWeight::DytGain { prefix, c }),
            own(|prefix, c| CctWeight::DytShift { prefix, c }),
            Activation::None,
            dst,
        ),
    ];
    for (scale, shift, act, from) in steps {
        let weight = b.weight(scale, c);
        let bias = b.weight(shift, c);
        b.push(Step::Conv(Conv {
            kind: ConvKind::Depthwise,
            src: from,
            dst,
            residual: None,
            weight,
            bias,
            wc: c,
            k: 1,
            stride: 1,
            pad: 0,
            act,
            in_hw: (rows, 1),
        }));
    }
}

fn scratch(b: &mut B, (spec, heads): (&CctSpec, Heads), rows: usize) -> Scratch {
    let attn = spec.heads * heads.block;
    Scratch {
        heads,
        normed: b.buffer(rows, spec.width),
        qkv: b.buffer(rows, 3 * attn),
        ctx: b.buffer(rows, attn),
        hidden: b.buffer(rows, spec.mlp_width()),
    }
}

/// One pre-norm block over the stream `x` of `rows` tokens, in place.
fn block(b: &mut B, spec: &CctSpec, (prefix, x, rows): (&str, View, usize), s: &Scratch) {
    let w = spec.width;
    let (qkv, out) = (
        s.heads.block_pad(spec, 3 * spec.heads),
        s.heads.block_pad(spec, spec.heads),
    );
    let attn = spec.heads * out.to;
    dyt(b, &format!("{prefix}.norm1"), (x, s.normed), rows);
    let weight = b.head_rows(&format!("{prefix}.attn.qkv.weight"), qkv, w);
    let bias = b.head_rows(&format!("{prefix}.attn.qkv.bias"), qkv, 1);
    b.push(Step::Linear(Linear {
        src: s.normed,
        dst: s.qkv,
        residual: None,
        weight,
        bias,
        rows,
    }));
    b.push(Step::Sdpa(Sdpa {
        q: channels(s.qkv, 0, attn),
        k: channels(s.qkv, attn, attn),
        v: channels(s.qkv, 2 * attn, attn),
        out: s.ctx,
        lq: rows,
        lk: rows,
        heads: spec.heads,
        head_dim: out.to,
        scale: (out.from as f32).powf(-0.5),
        causal: false,
    }));
    let weight = b.head_cols(&format!("{prefix}.attn.out.weight"), out, w);
    let bias = b.plain(&format!("{prefix}.attn.out.bias"), w);
    b.push(Step::Linear(Linear {
        src: s.ctx,
        dst: x,
        residual: Some(x),
        weight,
        bias,
        rows,
    }));
    dyt(b, &format!("{prefix}.norm2"), (x, s.normed), rows);
    let mlp = spec.mlp_width();
    pointwise(
        b,
        &format!("{prefix}.mlp.fc1"),
        (s.normed, s.hidden, None),
        rows,
        (w, mlp),
        Activation::Silu,
    );
    pointwise(
        b,
        &format!("{prefix}.mlp.fc2"),
        (s.hidden, x, Some(x)),
        rows,
        (mlp, w),
        Activation::Silu,
    );
}

fn blocks(b: &mut B, (spec, heads): (&CctSpec, Heads), x: View, range: std::ops::Range<usize>) {
    let s = scratch(b, (spec, heads), spec.tokens);
    for i in range {
        block(b, spec, (&format!("blocks.{i}"), x, spec.tokens), &s);
    }
}

/// The token reducer: `slots` learned queries attend over the tokens of `x`; returns the stream
/// of `[slots][width]` after its norm.
fn reducer(b: &mut B, (spec, heads): (&CctSpec, Heads), x: View) -> View {
    let (w, slots) = (spec.width, spec.slots);
    let pad = heads.reducer_pad(spec, spec.reducer_heads);
    let kv_pad = HeadPad {
        groups: 2 * pad.groups,
        ..pad
    };
    let attn = spec.reducer_heads * pad.to;
    let queries = b.buffer(slots, attn);
    let kv = b.buffer(spec.tokens, 2 * attn);
    let ctx = b.buffer(slots, attn);
    let stream = b.buffer(slots, w);
    let table = b.weight(CctWeight::ReducerQueries(pad), slots * attn);
    b.push(Step::SetRows(Rows {
        x: queries,
        rows: slots,
        table,
    }));
    let weight = b.head_rows("reducer.attn.kv.weight", kv_pad, w);
    let bias = b.head_rows("reducer.attn.kv.bias", kv_pad, 1);
    b.push(Step::Linear(Linear {
        src: x,
        dst: kv,
        residual: None,
        weight,
        bias,
        rows: spec.tokens,
    }));
    b.push(Step::Sdpa(Sdpa {
        q: queries,
        k: channels(kv, 0, attn),
        v: channels(kv, attn, attn),
        out: ctx,
        lq: slots,
        lk: spec.tokens,
        heads: spec.reducer_heads,
        head_dim: pad.to,
        scale: (pad.from as f32).powf(-0.5),
        causal: false,
    }));
    let raw = b.plain("reducer.query", slots * w);
    b.push(Step::SetRows(Rows {
        x: stream,
        rows: slots,
        table: raw,
    }));
    let weight = b.head_cols("reducer.attn.out.weight", pad, w);
    let bias = b.plain("reducer.attn.out.bias", w);
    b.push(Step::Linear(Linear {
        src: ctx,
        dst: stream,
        residual: Some(stream),
        weight,
        bias,
        rows: slots,
    }));
    let normed = b.buffer(slots, w);
    dyt(b, "reducer.norm", (stream, normed), slots);
    normed
}

fn post(b: &mut B, (spec, heads): (&CctSpec, Heads), x: View, n: usize) {
    let s = scratch(b, (spec, heads), spec.slots);
    for i in 0..n {
        block(b, spec, (&format!("post.{i}"), x, spec.slots), &s);
    }
}

/// The per-slot dense layer to the classes; returns the logits.
fn head(b: &mut B, spec: &CctSpec, x: View) -> View {
    let logits = b.buffer(spec.slots, spec.classes);
    pointwise(
        b,
        "head",
        (x, logits, None),
        spec.slots,
        (spec.width, spec.classes),
        Activation::None,
    );
    logits
}

#[cfg(test)]
mod tests;
