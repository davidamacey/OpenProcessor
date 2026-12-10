//! The accumulator of a lowering: buffers, weights and steps in launch order, and the helpers both
//! networks use to emit a convolution, a `PReLU` or a channel-wise affine.

use gpu_nn::net::faces::Prelu;
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Program, ProgramInput, Step, View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

use crate::recipe::Recipe;

/// One weight of the program: how it is made and its element count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPlan {
    /// How the program's weight is made from the checkpoint.
    pub recipe: Recipe,
    /// Elements, which the program declares for validation.
    pub len: usize,
}

/// A lowered network: the launches and the recipe of each weight, in `WeightId` order.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The launches.
    pub program: Program,
    /// The weights the program reads.
    pub weights: Vec<WeightPlan>,
}

/// A feature map: a view, its height and width in pixels and the channels the network has there.
///
/// A map held in a buffer of its own has its channels padded to a multiple of 8 (`view.c`): a
/// tensor-core convolution reads 16-byte rows. The padded channels are exactly zero (their weights and
/// biases are zero), so the FP32 path adds the same numbers in the same order and the FP16 path has a
/// form. A map that is a range of channels of a shared buffer keeps its own count (`real == view.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Map {
    pub view: View,
    pub hw: (usize, usize),
    /// The channels of the network's tensor; `view.c` is this rounded up to a multiple of 8, or this.
    pub real: usize,
}

/// `c` rounded up to the 16-byte row of the tensor-core kernels (eight FP16 channels).
pub(crate) const fn padded(c: usize) -> usize {
    c.next_multiple_of(8)
}

/// The geometry of one dense convolution.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Taps {
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    /// The weights are a 1 x 1 convolution that follows a 2 x 2 average pool: `k` is 2, `stride` 2.
    pub pooled: bool,
}

impl Taps {
    pub const fn new(k: usize, stride: usize) -> Self {
        Self {
            k,
            stride,
            pad: k / 2,
            pooled: false,
        }
    }

    /// The 2 x 2 average pool and the 1 x 1 convolution of a `ResNet` shortcut, as one convolution.
    pub const fn pooled() -> Self {
        Self {
            k: 2,
            stride: 2,
            pad: 0,
            pooled: true,
        }
    }
}

/// Buffers, weights and steps of a program under construction.
#[derive(Debug, Default)]
pub(crate) struct Builder {
    buffers: Vec<BufferDesc>,
    descs: Vec<WeightDesc>,
    weights: Vec<WeightPlan>,
    steps: Vec<Step>,
}

impl Builder {
    /// A buffer of `rows` pixels of `c` channels, as a whole view.
    pub fn buffer(&mut self, rows: usize, c: usize) -> View {
        self.buffers.push(BufferDesc { rows, c });
        View {
            buf: BufferId(u32::try_from(self.buffers.len() - 1).unwrap_or(u32::MAX)),
            c_off: 0,
            c,
            row_off: 0,
        }
    }

    /// A map of `hw` pixels of `c` channels in a buffer of its own, padded to a multiple of 8.
    pub fn map(&mut self, hw: (usize, usize), c: usize) -> Map {
        Map {
            view: self.buffer(hw.0 * hw.1, padded(c)),
            hw,
            real: c,
        }
    }

    pub fn weight(&mut self, recipe: Recipe, len: usize) -> WeightId {
        self.weights.push(WeightPlan { recipe, len });
        self.descs.push(WeightDesc { len });
        WeightId(u32::try_from(self.weights.len() - 1).unwrap_or(u32::MAX))
    }

    pub fn push(&mut self, step: Step) {
        self.steps.push(step);
    }

    /// The program fed planar pixels of `hw` that answers `output`, and its weights.
    pub fn finish(self, hw: (usize, usize), output: BufferId) -> Lowered {
        Lowered {
            program: Program {
                buffers: self.buffers,
                weights: self.descs,
                steps: self.steps,
                input: ProgramInput::Planes { hw },
                output,
            },
            weights: self.weights,
        }
    }

    /// A dense convolution with the tensors `{name}.weight` (`[oc][ic][k][k]`) and `{name}.bias`.
    /// With `residual` set the sum joins after the activation.
    pub fn conv(
        &mut self,
        name: &str,
        (src, dst): (Map, Map),
        taps: Taps,
        act: Activation,
        residual: Option<Map>,
    ) {
        let wc = padded(src.view.c);
        let (rows, oc, ic) = (dst.view.c, dst.real, src.real);
        let tensor = format!("{name}.weight");
        let recipe = if taps.pooled {
            Recipe::PooledTaps {
                name: tensor,
                shape: (oc, ic, wc),
                rows,
            }
        } else {
            Recipe::DenseTaps {
                name: tensor,
                shape: (oc, ic, taps.k, wc),
                rows,
            }
        };
        let weight = self.weight(recipe, rows * taps.k * taps.k * wc);
        let bias = self.padded_plain(&format!("{name}.bias"), oc, rows);
        self.push(Step::Conv(Conv {
            kind: ConvKind::Dense,
            src: src.view,
            dst: dst.view,
            residual: residual.map(|r| r.view),
            weight,
            bias,
            wc,
            k: taps.k,
            stride: taps.stride,
            pad: taps.pad,
            act,
            in_hw: src.hw,
        }));
    }

    /// A checkpoint tensor as it is.
    pub fn plain(&mut self, name: &str, len: usize) -> WeightId {
        self.weight(Recipe::Plain(name.to_owned()), len)
    }

    /// A checkpoint tensor of `len` values followed by zeros up to `rows`.
    pub fn padded_plain(&mut self, name: &str, len: usize, rows: usize) -> WeightId {
        let recipe = if len == rows {
            Recipe::Plain(name.to_owned())
        } else {
            Recipe::Padded {
                name: name.to_owned(),
                rows,
            }
        };
        self.weight(recipe, rows)
    }

    /// `PReLU` in place with the slopes `name`.
    pub fn prelu(&mut self, name: &str, x: Map) {
        let slope = self.padded_plain(name, x.real, x.view.c);
        self.push(Step::Prelu(Prelu {
            x: x.view,
            hw: x.hw,
            slope,
        }));
    }

    /// `dst = src * scale + shift` per channel with the tensors `{name}.scale` and `{name}.shift`: a
    /// 1 x 1 depthwise convolution, so a batch norm ahead of a padded convolution stays exact.
    pub fn affine(&mut self, name: &str, (src, dst): (Map, Map)) {
        let (c, real) = (src.view.c, src.real);
        let weight = self.padded_plain(&format!("{name}.scale"), real, c);
        let bias = self.padded_plain(&format!("{name}.shift"), real, c);
        self.push(Step::Conv(Conv {
            kind: ConvKind::Depthwise,
            src: src.view,
            dst: dst.view,
            residual: None,
            weight,
            bias,
            wc: c,
            k: 1,
            stride: 1,
            pad: 0,
            act: Activation::None,
            in_hw: src.hw,
        }));
    }
}
