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

/// A feature map: a view and its height and width in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Map {
    pub view: View,
    pub hw: (usize, usize),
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

    /// A map of `hw` pixels of `c` channels in a buffer of its own.
    pub fn map(&mut self, hw: (usize, usize), c: usize) -> Map {
        Map {
            view: self.buffer(hw.0 * hw.1, c),
            hw,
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
        let wc = src.view.c.next_multiple_of(8);
        let (oc, ic, tensor) = (dst.view.c, src.view.c, format!("{name}.weight"));
        let recipe = if taps.pooled {
            Recipe::PooledTaps {
                name: tensor,
                oc,
                ic,
                wc,
            }
        } else {
            Recipe::DenseTaps {
                name: tensor,
                oc,
                ic,
                k: taps.k,
                wc,
            }
        };
        let weight = self.weight(recipe, oc * taps.k * taps.k * wc);
        let bias = self.plain(&format!("{name}.bias"), dst.view.c);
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

    /// `PReLU` in place with the slopes `name`.
    pub fn prelu(&mut self, name: &str, x: Map) {
        let slope = self.plain(name, x.view.c);
        self.push(Step::Prelu(Prelu {
            x: x.view,
            hw: x.hw,
            slope,
        }));
    }

    /// `dst = src * scale + shift` per channel with the tensors `{name}.scale` and `{name}.shift`: a
    /// 1 x 1 depthwise convolution, so a batch norm ahead of a padded convolution stays exact.
    pub fn affine(&mut self, name: &str, (src, dst): (Map, Map)) {
        let c = src.view.c;
        let weight = self.plain(&format!("{name}.scale"), c);
        let bias = self.plain(&format!("{name}.shift"), c);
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
