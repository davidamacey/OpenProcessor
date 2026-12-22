//! The flat op list of a model: the lowering of a [`Spec`] to a `gpu_nn` [`Program`].
//!
//! Lowering emits one launch per convolution, pool, upsample or attention and nothing else:
//!
//! - a **residual** add is fused into the convolution that produces the sum (the epilogue
//!   `act(sum + bias) + residual` of `conv_nhwc_f32`);
//! - a **concatenation** is not an op: every producer of a concatenation writes into its own
//!   channel range of one buffer, and the consumer reads that buffer whole;
//! - a **channel split** is a [`View`] with a channel offset.
//!
//! Weights are named by the Ultralytics state-dict key of the fused model (batch norm folded
//! into the convolution: `model.2.cv1.conv.weight` and `.conv.bias`; a plain `nn.Conv2d` keeps
//! `.weight` and `.bias`), so the tensor table of a manifest is checked name by name against
//! [`Lowered::weights`].

use gpu_nn::net::heads::{Dfl, GlobalPool, Softmax};
use gpu_nn::net::segpose::ConvT2;
use gpu_nn::net::vit::Linear;
use gpu_nn::net::{
    Attn, BufferDesc, BufferId, Conv, ConvKind, FirstConv, Pool, Program, ProgramInput, Step, View,
    WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

use crate::SpecError;
use crate::arch::blocks;
use crate::arch::pad::pad_hidden_maps;
use crate::arch::spec::{Module, Spec};
use crate::heads;

/// How a weight tensor of the checkpoint is laid out for the kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightLayout {
    /// `[oc][ic][k][k]` to `[oc][ky][kx][wc]`, `wc` the input channels rounded up to 8, zero padded.
    Dense {
        /// The input-channel stride.
        wc: usize,
    },
    /// `[c][1][k][k]` to `[ky * k + kx][wc]`.
    Depthwise {
        /// The channel stride.
        wc: usize,
    },
    /// `[oc]` unchanged.
    Bias,
    /// A linear layer `[n][k]` with its outputs padded with zero rows to `n_pad` (a multiple of
    /// four, cuBLASLt's 16-byte alignment of the logits' image stride).
    Linear {
        /// The padded output count.
        n_pad: usize,
    },
    /// A `ConvTranspose2d` with kernel and stride 2, `[ic][oc][2][2]` to `[tap][oc][wc]` with
    /// `tap = a * 2 + b`, `wc` the input channels rounded up to 8, zero padded.
    Transposed2 {
        /// The input-channel stride.
        wc: usize,
    },
    /// The bias of a padded linear layer: `[n]` extended to `n_pad` with minus infinity, so the
    /// padded logits are minus infinity and the softmax gives them probability zero.
    LinearBias {
        /// The padded output count.
        n_pad: usize,
    },
}

/// One checkpoint tensor and its shape there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    /// The state-dict key.
    pub name: String,
    /// The shape in the checkpoint.
    pub shape: Vec<usize>,
}

/// One weight of the program: a checkpoint tensor re-laid for the kernels, or, for sibling
/// convolutions fused into one launch, the tensors of every sibling laid one after the other along
/// the output channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPlan {
    /// The state-dict key (of the first tensor, for a fused weight).
    pub name: String,
    /// The shape in the checkpoint (of the first tensor, for a fused weight).
    pub shape: Vec<usize>,
    /// The kernel layout.
    pub layout: WeightLayout,
    /// The tensors after the first that a fused weight joins (empty for every other weight).
    pub joined: Vec<Part>,
    /// Zeros after the last tensor's values: the output channels a padded map has beyond the
    /// checkpoint's (`arch::pad`).
    pub zero_tail: usize,
}

impl WeightPlan {
    /// Every checkpoint tensor the weight is made of, in the order they are joined.
    pub fn parts(&self) -> impl Iterator<Item = Part> + '_ {
        std::iter::once(Part {
            name: self.name.clone(),
            shape: self.shape.clone(),
        })
        .chain(self.joined.iter().cloned())
    }
}

/// Whether sibling convolutions that read one input are lowered as one launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fusion {
    /// Sibling dense convolutions (one input, one geometry, one activation, outputs side by side in
    /// one buffer) are one launch over their weights joined along the output channels. Every output
    /// element sums the same products in the same order, so the answer is the unfused one bit for bit.
    #[default]
    Siblings,
    /// One launch per convolution: the reference the fused program is proven against, and the
    /// tensor list of an architecture ([`expected_tensors`]).
    Off,
}

/// A feature map: a view and its height and width in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Map {
    /// The view (`c` channels at `c_off` of its buffer).
    pub view: View,
    /// Height and width.
    pub hw: (usize, usize),
}

impl Map {
    /// The channel range `[from, from + c)` of this map.
    #[must_use]
    pub fn slice(self, from: usize, c: usize) -> Self {
        Self {
            view: View {
                c_off: self.view.c_off + from,
                c,
                ..self.view
            },
            hw: self.hw,
        }
    }
}

/// How the checkpoint names a convolution's tensors.
#[derive(Debug, Clone, Copy)]
pub enum Params<'a> {
    /// A `Conv` module with its batch norm folded: `<name>.conv.weight`, `<name>.conv.bias`.
    Folded(&'a str),
    /// A plain `nn.Conv2d`: `<name>.weight`, `<name>.bias`.
    Plain(&'a str),
}

/// One convolution to emit.
#[derive(Debug, Clone, Copy)]
pub struct ConvSpec<'a> {
    /// The tensor names.
    pub params: Params<'a>,
    /// Dense or depthwise.
    pub kind: ConvKind,
    /// The input.
    pub src: Map,
    /// The output (its channels are the output channels).
    pub dst: Map,
    /// A map added after the activation.
    pub residual: Option<Map>,
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// The activation.
    pub act: Activation,
}

/// The weight and bias tensor names of a convolution.
fn tensor_names(params: Params<'_>) -> (String, String) {
    match params {
        Params::Folded(n) => (format!("{n}.conv.weight"), format!("{n}.conv.bias")),
        Params::Plain(n) => (format!("{n}.weight"), format!("{n}.bias")),
    }
}

/// Whether `a` and `b` are one launch in disguise: dense, no residual, the same input, geometry and
/// activation, and outputs that are adjacent channel ranges of one buffer (`b` right after `a`), so
/// the joined launch writes `a`'s range then `b`'s.
fn fusable(a: &ConvSpec<'_>, b: &ConvSpec<'_>) -> bool {
    let (da, db) = (a.dst, b.dst);
    a.kind == ConvKind::Dense
        && b.kind == ConvKind::Dense
        && a.residual.is_none()
        && b.residual.is_none()
        && a.src == b.src
        && (a.k, a.stride, a.act) == (b.k, b.stride, b.act)
        && da.hw == db.hw
        && da.view.buf == db.view.buf
        && da.view.row_off == db.view.row_off
        && da.view.c_off + da.view.c == db.view.c_off
}

/// The state of a lowering: buffers, weights and steps so far.
pub struct Lowering {
    fusion: Fusion,
    input_hw: (usize, usize),
    buffers: Vec<BufferDesc>,
    descs: Vec<WeightDesc>,
    weights: Vec<WeightPlan>,
    steps: Vec<Step>,
}

/// The result of a lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The launches.
    pub program: Program,
    /// The tensors the program reads, in [`WeightId`] order.
    pub weights: Vec<WeightPlan>,
}

impl Lowering {
    /// A lowering for a network input of `input_hw`.
    #[must_use]
    pub fn new(input_hw: (usize, usize)) -> Self {
        Self::with_fusion(input_hw, Fusion::default())
    }

    /// A lowering for a network input of `input_hw` that fuses sibling convolutions as `fusion` says.
    #[must_use]
    pub fn with_fusion(input_hw: (usize, usize), fusion: Fusion) -> Self {
        Self {
            fusion,
            input_hw,
            buffers: Vec::new(),
            descs: Vec::new(),
            weights: Vec::new(),
            steps: Vec::new(),
        }
    }

    /// The network input's height and width.
    #[must_use]
    pub fn input_size(&self) -> (usize, usize) {
        self.input_hw
    }

    /// A new buffer of `rows` pixel rows and `c` channels.
    pub fn buffer(&mut self, rows: usize, c: usize) -> BufferId {
        self.buffers.push(BufferDesc { rows, c });
        BufferId(u32::try_from(self.buffers.len() - 1).unwrap_or(u32::MAX))
    }

    /// A new buffer holding one feature map of `hw` pixels and `c` channels.
    pub fn new_map(&mut self, hw: (usize, usize), c: usize) -> Map {
        let buf = self.buffer(hw.0 * hw.1, c);
        Map {
            view: View {
                buf,
                c_off: 0,
                c,
                row_off: 0,
            },
            hw,
        }
    }

    fn weight(
        &mut self,
        name: String,
        shape: Vec<usize>,
        layout: WeightLayout,
        len: usize,
    ) -> WeightId {
        self.descs.push(WeightDesc { len });
        self.weights.push(WeightPlan {
            name,
            shape,
            layout,
            joined: Vec::new(),
            zero_tail: 0,
        });
        WeightId(u32::try_from(self.weights.len() - 1).unwrap_or(u32::MAX))
    }

    /// A tensor of the checkpoint the program reads whole and unchanged (`shape` values, FP32), such as the
    /// anchors of a detection head.
    pub fn table(&mut self, name: &str, shape: Vec<usize>) -> WeightId {
        let len = shape.iter().product();
        self.weight(name.to_owned(), shape, WeightLayout::Bias, len)
    }

    /// Emits the first convolution, reading the `uint8` input planes.
    pub fn first(
        &mut self,
        params: Params<'_>,
        dst: Map,
        (k, stride): (usize, usize),
        act: Activation,
    ) {
        let wc = 3usize.next_multiple_of(8);
        let c = dst.view.c;
        let (weight, bias) =
            self.conv_weights(params, c, 3, k, WeightLayout::Dense { wc }, c * k * k * wc);
        self.steps.push(Step::First(FirstConv {
            dst: dst.view,
            weight,
            bias,
            wc,
            k,
            stride,
            pad: (k - 1) / 2,
            act,
            centred: false,
            in_hw: self.input_hw,
        }));
    }

    /// Emits a dense or depthwise convolution.
    pub fn conv(&mut self, c: &ConvSpec<'_>) {
        let (c_in, c_out) = (c.src.view.c, c.dst.view.c);
        let wc = c_in.next_multiple_of(8);
        let (layout, len, in_ch) = match c.kind {
            ConvKind::Dense => (WeightLayout::Dense { wc }, c_out * c.k * c.k * wc, c_in),
            ConvKind::Depthwise => (WeightLayout::Depthwise { wc }, c.k * c.k * wc, 1),
        };
        let (weight, bias) = self.conv_weights(c.params, c_out, in_ch, c.k, layout, len);
        self.push_conv(c, (weight, bias), wc);
    }

    /// Emits two sibling convolutions `a` and `b`: one launch when [`Fusion::Siblings`] is on and they
    /// read one input alike (one geometry, one activation) and write adjacent channel ranges of one
    /// buffer, else one each.
    pub fn conv_pair(&mut self, a: &ConvSpec<'_>, b: &ConvSpec<'_>) {
        if self.fusion == Fusion::Off || !fusable(a, b) {
            self.conv(a);
            self.conv(b);
            return;
        }
        let wc = a.src.view.c.next_multiple_of(8);
        let in_ch = a.src.view.c;
        let (ca, cb) = (a.dst.view.c, b.dst.view.c);
        let (weight, bias) = self.conv_weights(
            a.params,
            ca,
            in_ch,
            a.k,
            WeightLayout::Dense { wc },
            (ca + cb) * a.k * a.k * wc,
        );
        let (wb, bb) = tensor_names(b.params);
        let part = |name: String, shape: Vec<usize>| Part { name, shape };
        self.weights[weight.0 as usize]
            .joined
            .push(part(wb, vec![cb, in_ch, b.k, b.k]));
        self.weights[bias.0 as usize]
            .joined
            .push(part(bb, vec![cb]));
        self.descs[bias.0 as usize].len = ca + cb;
        let joint = ConvSpec {
            dst: Map {
                view: View {
                    c: ca + cb,
                    ..a.dst.view
                },
                hw: a.dst.hw,
            },
            ..*a
        };
        self.push_conv(&joint, (weight, bias), wc);
    }

    fn push_conv(&mut self, c: &ConvSpec<'_>, (weight, bias): (WeightId, WeightId), wc: usize) {
        self.steps.push(Step::Conv(Conv {
            kind: c.kind,
            src: c.src.view,
            dst: c.dst.view,
            residual: c.residual.map(|r| r.view),
            weight,
            bias,
            wc,
            k: c.k,
            stride: c.stride,
            pad: (c.k - 1) / 2,
            act: c.act,
            in_hw: c.src.hw,
        }));
    }

    fn conv_weights(
        &mut self,
        params: Params<'_>,
        c_out: usize,
        in_ch: usize,
        k: usize,
        layout: WeightLayout,
        len: usize,
    ) -> (WeightId, WeightId) {
        let (w, b) = tensor_names(params);
        let weight = self.weight(w, vec![c_out, in_ch, k, k], layout, len);
        let bias = self.weight(b, vec![c_out], WeightLayout::Bias, c_out);
        (weight, bias)
    }

    /// Emits the linear layer `<name>.weight` `[n][k]` and `<name>.bias` `[n]` from `src` (`k`
    /// channels, one pixel) to `dst` (`n_pad` channels, `n` rounded up to a multiple of four),
    /// padded as [`WeightLayout::Linear`] says.
    pub fn linear(&mut self, name: &str, n: usize, (src, dst): (Map, Map)) {
        let (k, n_pad) = (src.view.c, dst.view.c);
        let weight = self.weight(
            format!("{name}.weight"),
            vec![n, k],
            WeightLayout::Linear { n_pad },
            n_pad * k,
        );
        let bias = self.weight(
            format!("{name}.bias"),
            vec![n],
            WeightLayout::LinearBias { n_pad },
            n_pad,
        );
        self.steps.push(Step::Linear(Linear {
            src: src.view,
            dst: dst.view,
            residual: None,
            weight,
            bias,
            rows: 1,
        }));
    }

    /// Emits the 2x transposed convolution `<name>.weight` `[c_in][c_out][2][2]` and `<name>.bias` from
    /// `src` into `dst`, twice its size (the prototype head's `upsample`).
    pub fn convt2(&mut self, name: &str, src: Map, dst: Map) {
        let (c_in, c_out) = (src.view.c, dst.view.c);
        let wc = c_in.next_multiple_of(8);
        let weight = self.weight(
            format!("{name}.weight"),
            vec![c_in, c_out, 2, 2],
            WeightLayout::Transposed2 { wc },
            4 * c_out * wc,
        );
        let bias = self.weight(
            format!("{name}.bias"),
            vec![c_out],
            WeightLayout::Bias,
            c_out,
        );
        self.steps.push(Step::ConvT2(ConvT2 {
            src: src.view,
            dst: dst.view,
            weight,
            bias,
            wc,
            in_hw: src.hw,
        }));
    }

    /// Emits the mean over a map's pixels per channel.
    pub fn global_pool(&mut self, src: Map, dst: Map) {
        self.steps.push(Step::GlobalPool(GlobalPool {
            src: src.view,
            dst: dst.view,
            in_hw: src.hw,
        }));
    }

    /// Emits the softmax over the channels of a one-pixel map.
    pub fn softmax(&mut self, src: Map, dst: Map) {
        self.steps.push(Step::Softmax(Softmax {
            src: src.view,
            dst: dst.view,
            rows: 1,
        }));
    }

    /// Emits the distribution-focal decode of `src` (`4 * reg_max` channels) into `dst` (4).
    pub fn dfl(&mut self, src: Map, dst: Map, reg_max: usize) {
        self.steps.push(Step::Dfl(Dfl {
            src: src.view,
            dst: dst.view,
            pixels: src.hw.0 * src.hw.1,
            reg_max,
        }));
    }

    /// Emits a 5x5 max pool.
    pub fn maxpool5(&mut self, src: Map, dst: Map) {
        self.steps.push(Step::MaxPool5(Pool {
            src: src.view,
            dst: dst.view,
            in_hw: src.hw,
        }));
    }

    /// Emits an upsample by 2.
    pub fn upsample2(&mut self, src: Map, dst: Map) {
        self.steps.push(Step::Upsample2(Pool {
            src: src.view,
            dst: dst.view,
            in_hw: src.hw,
        }));
    }

    /// Emits attention over `qkv`.
    pub fn attn(&mut self, attn: Attn) {
        self.steps.push(Step::Attn(attn));
    }

    /// Emits any other step (the head's decode).
    pub fn step(&mut self, step: Step) {
        self.steps.push(step);
    }

    /// Finishes the program: `output` is the buffer the caller reads. Hidden maps a tensor-core
    /// convolution could not read are padded to whole 16-byte rows (`arch::pad`).
    #[must_use]
    pub fn finish(self, output: BufferId) -> Lowered {
        let mut lowered = Lowered {
            program: Program {
                buffers: self.buffers,
                weights: self.descs,
                steps: self.steps,
                input: ProgramInput::Planes { hw: self.input_hw },
                output,
            },
            weights: self.weights,
        };
        pad_hidden_maps(&mut lowered);
        lowered
    }
}

/// Where a layer's output goes: its own buffer, or a channel range of a concatenation's.
#[derive(Debug, Clone, Copy)]
struct Slot {
    cat: usize,
    c_off: usize,
}

/// The stride exponent and channels of each layer, and the concatenation slots.
struct Plan {
    scale: Vec<usize>,
    slots: Vec<Option<Slot>>,
}

fn plan(spec: &Spec) -> Result<Plan, SpecError> {
    let mut scale: Vec<usize> = Vec::with_capacity(spec.layers.len());
    let mut slots: Vec<Option<Slot>> = vec![None; spec.layers.len()];
    for (j, layer) in spec.layers.iter().enumerate() {
        let from = layer.from.first().copied().unwrap_or(usize::MAX);
        let before = if from == usize::MAX { 0 } else { scale[from] };
        scale.push(match &layer.module {
            Module::Conv { s, .. } => before + s.trailing_zeros() as usize,
            Module::Upsample { factor } => before.saturating_sub(factor.trailing_zeros() as usize),
            _ => before,
        });
        if matches!(layer.module, Module::Concat) {
            let mut c_off = 0;
            for &i in &layer.from {
                if slots[i].replace(Slot { cat: j, c_off }).is_some() {
                    return Err(SpecError::NotBuilt(format!(
                        "layer {i} feeds two concatenations"
                    )));
                }
                c_off += spec.layers[i].c_out;
            }
        }
    }
    Ok(Plan { scale, slots })
}

/// Lowers `spec` for a network input of `input_hw` pixels.
///
/// # Errors
///
/// [`SpecError::InputSize`] when the input is not a multiple of the largest stride;
/// [`SpecError::NotBuilt`] and [`SpecError::TaskNotBuilt`] for a graph or head this crate does not
/// build.
pub fn lower(spec: &Spec, input_hw: (usize, usize)) -> Result<Lowered, SpecError> {
    lower_with(spec, input_hw, Fusion::default())
}

/// [`lower`] with sibling convolutions fused as `fusion` says.
///
/// # Errors
///
/// As [`lower`].
pub fn lower_with(
    spec: &Spec,
    input_hw: (usize, usize),
    fusion: Fusion,
) -> Result<Lowered, SpecError> {
    heads::check_task(spec)?;
    let plan = plan(spec)?;
    let largest = 1usize << plan.scale.iter().copied().max().unwrap_or(0);
    if input_hw.0 == 0
        || input_hw.1 == 0
        || !input_hw.0.is_multiple_of(largest)
        || !input_hw.1.is_multiple_of(largest)
    {
        return Err(SpecError::InputSize {
            height: input_hw.0,
            width: input_hw.1,
            multiple: largest,
        });
    }
    let mut lw = Lowering::with_fusion(input_hw, fusion);
    let hw_of = |scale: usize| (input_hw.0 >> scale, input_hw.1 >> scale);
    let mut values: Vec<Map> = Vec::with_capacity(spec.layers.len());
    for (cat, layer) in spec.layers.iter().enumerate() {
        if matches!(layer.module, Module::Concat) {
            values.push(lw.new_map(hw_of(plan.scale[cat]), layer.c_out));
        } else {
            values.push(Map {
                view: View {
                    buf: BufferId(u32::MAX),
                    c_off: 0,
                    c: 0,
                    row_off: 0,
                },
                hw: (0, 0),
            });
        }
    }
    for (i, layer) in spec.layers.iter().enumerate() {
        let hw = hw_of(plan.scale[i]);
        let out = match plan.slots[i] {
            Some(slot) => {
                let cat = values[slot.cat];
                Map {
                    view: View {
                        c_off: slot.c_off,
                        c: layer.c_out,
                        ..cat.view
                    },
                    hw,
                }
            }
            None if matches!(layer.module, Module::Concat) || layer.module.is_head() => values[i],
            None => lw.new_map(hw, layer.c_out),
        };
        let input = |at: usize| {
            layer
                .from
                .get(at)
                .copied()
                .filter(|f| *f != usize::MAX)
                .map(|f| values[f])
        };
        match &layer.module {
            Module::Concat => {}
            head if head.is_head() => return heads::lower(lw, spec, &values, (i, layer)),
            module => {
                let name = format!("model.{i}");
                blocks::lower(&mut lw, module, &name, input(0), out)?;
            }
        }
        values[i] = out;
    }
    Err(SpecError::NotBuilt("the model has no head".to_owned()))
}

/// The tensors `spec` needs, one plan each, by lowering it unfused at the smallest valid input.
///
/// # Errors
///
/// As [`lower`].
pub fn expected_tensors(spec: &Spec) -> Result<Vec<WeightPlan>, SpecError> {
    heads::check_task(spec)?;
    let largest = 1usize << plan(spec)?.scale.iter().copied().max().unwrap_or(0);
    Ok(lower_with(spec, (largest, largest), Fusion::Off)?.weights)
}
