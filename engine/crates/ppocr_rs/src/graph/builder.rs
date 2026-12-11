//! The accumulator of a lowering: buffers, weights and steps, in launch order, with the helpers
//! that emit the layers both networks are made of. (The same accumulator as `vit_rs`'s; family
//! crates do not depend on each other, plan section 4.2.)

use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Program, ProgramInput, Step, View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

use crate::weights::{Recipe, WeightPlan};

/// A map: a view of a buffer and the size of the image it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Map {
    /// The channels.
    pub view: View,
    /// Height and width in pixels.
    pub hw: (usize, usize),
}

/// How a convolution is run.
#[derive(Debug, Clone, Copy)]
pub struct ConvSpec {
    /// Dense or depthwise.
    pub kind: ConvKind,
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Padding.
    pub pad: usize,
    /// The activation.
    pub act: Activation,
}

impl ConvSpec {
    /// A dense `k x k` convolution of stride `stride`, padded by half the kernel.
    #[must_use]
    pub fn dense(k: usize, stride: usize, act: Activation) -> Self {
        Self {
            kind: ConvKind::Dense,
            k,
            stride,
            pad: k / 2,
            act,
        }
    }

    /// A depthwise `k x k` convolution of stride `stride`, padded by half the kernel.
    #[must_use]
    pub fn depthwise(k: usize, stride: usize, act: Activation) -> Self {
        Self {
            kind: ConvKind::Depthwise,
            ..Self::dense(k, stride, act)
        }
    }
}

/// The two weights of a convolution.
#[derive(Debug, Clone, Copy)]
pub struct ConvWeights {
    /// The kernel taps.
    pub weight: WeightId,
    /// The bias.
    pub bias: WeightId,
}

/// Buffers, weights and steps of a program under construction.
#[derive(Debug, Default)]
pub struct Builder {
    buffers: Vec<BufferDesc>,
    descs: Vec<WeightDesc>,
    weights: Vec<WeightPlan>,
    steps: Vec<Step>,
}

/// The size of a convolution's output along one side.
#[must_use]
pub fn conv_out(size: usize, k: usize, stride: usize, pad: usize) -> usize {
    (size + 2 * pad).saturating_sub(k) / stride + 1
}

impl Builder {
    /// A buffer of `hw` pixels of `c` channels, as a whole view.
    pub fn map(&mut self, hw: (usize, usize), c: usize) -> Map {
        self.buffers.push(BufferDesc {
            rows: hw.0 * hw.1,
            c,
        });
        Map {
            view: View {
                buf: BufferId(u32::try_from(self.buffers.len() - 1).unwrap_or(u32::MAX)),
                c_off: 0,
                c,
                row_off: 0,
            },
            hw,
        }
    }

    /// A weight of `len` elements made by `source`.
    pub fn weight(&mut self, source: Recipe, len: usize) -> WeightId {
        self.weights.push(WeightPlan { source, len });
        self.descs.push(WeightDesc { len });
        WeightId(u32::try_from(self.weights.len() - 1).unwrap_or(u32::MAX))
    }

    /// A checkpoint tensor as it is.
    pub fn plain(&mut self, name: &str, len: usize) -> WeightId {
        self.weight(Recipe::Plain(name.to_owned()), len)
    }

    /// Queues a step.
    pub fn push(&mut self, step: Step) {
        self.steps.push(step);
    }

    /// The steps queued so far.
    #[must_use]
    pub fn steps_len(&self) -> usize {
        self.steps.len()
    }

    /// The channels `c_off..c_off + c` of `view` (added to the view's own offset).
    #[must_use]
    pub fn channels(view: View, c_off: usize, c: usize) -> View {
        View {
            c_off: view.c_off + c_off,
            c,
            ..view
        }
    }

    /// `act(conv(src) + bias) (+ residual)` into `dst`, whose size follows from the convolution.
    pub fn conv(
        &mut self,
        spec: ConvSpec,
        (src, dst): (Map, View),
        weights: ConvWeights,
        residual: Option<View>,
    ) -> (usize, usize) {
        let hw = (
            conv_out(src.hw.0, spec.k, spec.stride, spec.pad),
            conv_out(src.hw.1, spec.k, spec.stride, spec.pad),
        );
        let wc = match spec.kind {
            ConvKind::Dense => src.view.c,
            ConvKind::Depthwise => dst.c,
        };
        self.push(Step::Conv(Conv {
            kind: spec.kind,
            src: src.view,
            dst,
            residual,
            weight: weights.weight,
            bias: weights.bias,
            wc,
            k: spec.k,
            stride: spec.stride,
            pad: spec.pad,
            act: spec.act,
            in_hw: src.hw,
        }));
        hw
    }

    /// A convolution reading the tensors `{name}.weight` and `{name}.bias` of the checkpoint (the
    /// bias zeros when `bias` is false), from `src` into a new buffer of `oc` channels.
    pub fn conv_layer(
        &mut self,
        name: &str,
        spec: ConvSpec,
        (src, oc): (Map, usize),
        bias: bool,
    ) -> Map {
        let w = self.conv_weights(name, spec, (src.view.c, oc), bias);
        let hw = (
            conv_out(src.hw.0, spec.k, spec.stride, spec.pad),
            conv_out(src.hw.1, spec.k, spec.stride, spec.pad),
        );
        let dst = self.map(hw, oc);
        self.conv(spec, (src, dst.view), w, None);
        dst
    }

    /// [`Self::conv_layer`] of a dense layer whose tensor has `stored` input channels, over a map
    /// of `src.view.c >= stored` channels whose extra channels are zero.
    pub fn conv_layer_padded(
        &mut self,
        name: &str,
        spec: ConvSpec,
        (src, oc): (Map, usize),
        stored: usize,
    ) -> Map {
        let w = self.conv_weights_of(name, spec, (stored, src.view.c, oc), true);
        let hw = (
            conv_out(src.hw.0, spec.k, spec.stride, spec.pad),
            conv_out(src.hw.1, spec.k, spec.stride, spec.pad),
        );
        let dst = self.map(hw, oc);
        self.conv(spec, (src, dst.view), w, None);
        dst
    }

    /// The two weights of the layer `name`: taps in the kernel's layout and the bias.
    pub fn conv_weights(
        &mut self,
        name: &str,
        spec: ConvSpec,
        (ic, oc): (usize, usize),
        bias: bool,
    ) -> ConvWeights {
        self.conv_weights_of(name, spec, (ic, ic, oc), bias)
    }

    /// [`Self::conv_weights`] of a dense layer whose tensor has `stored` input channels and whose
    /// kernel reads `ic >= stored` (the input is padded with zero channels).
    pub fn conv_weights_of(
        &mut self,
        name: &str,
        spec: ConvSpec,
        (stored, ic, oc): (usize, usize, usize),
        bias: bool,
    ) -> ConvWeights {
        let (taps, recipe) = match spec.kind {
            ConvKind::Dense => (
                oc * spec.k * spec.k * ic,
                Recipe::DenseTaps {
                    name: format!("{name}.weight"),
                    oc,
                    ic: stored,
                    wc: ic,
                    k: (spec.k, spec.k),
                },
            ),
            ConvKind::Depthwise => (
                spec.k * spec.k * oc,
                Recipe::DepthwiseTaps {
                    name: format!("{name}.weight"),
                    c: oc,
                    kernel: (spec.k, spec.k),
                    k: spec.k,
                },
            ),
        };
        let weight = self.weight(recipe, taps);
        let bias = if bias {
            self.plain(&format!("{name}.bias"), oc)
        } else {
            self.weight(Recipe::Zeros, oc)
        };
        ConvWeights { weight, bias }
    }

    /// The program fed `input` that answers `output`, and its weights.
    #[must_use]
    pub fn finish(self, input: ProgramInput, output: BufferId) -> (Program, Vec<WeightPlan>) {
        (
            Program {
                buffers: self.buffers,
                weights: self.descs,
                steps: self.steps,
                input,
                output,
            },
            self.weights,
        )
    }
}
