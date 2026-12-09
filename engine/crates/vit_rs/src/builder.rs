//! The accumulator every lowering of this crate writes into: the buffers, the weights (each with
//! its source, the family's own type) and the steps of a program, in launch order.

use gpu_nn::net::vit::{LayerNorm, Linear};
use gpu_nn::net::{BufferDesc, BufferId, Step, View, WeightDesc, WeightId};

/// Buffers, weights and steps of a program under construction; `S` says where a weight comes from.
#[derive(Debug)]
pub(crate) struct Builder<S> {
    pub(crate) buffers: Vec<BufferDesc>,
    pub(crate) descs: Vec<WeightDesc>,
    pub(crate) weights: Vec<(S, usize)>,
    pub(crate) steps: Vec<Step>,
}

impl<S> Builder<S> {
    pub(crate) fn new() -> Self {
        Self {
            buffers: Vec::new(),
            descs: Vec::new(),
            weights: Vec::new(),
            steps: Vec::new(),
        }
    }

    /// A buffer of `rows` tokens of `c` channels, as a whole-buffer view.
    pub(crate) fn buffer(&mut self, rows: usize, c: usize) -> View {
        self.buffers.push(BufferDesc { rows, c });
        View {
            buf: BufferId(u32::try_from(self.buffers.len() - 1).unwrap_or(u32::MAX)),
            c_off: 0,
            c,
            row_off: 0,
        }
    }

    /// A weight of `len` elements from `source`.
    pub(crate) fn weight(&mut self, source: S, len: usize) -> WeightId {
        self.weights.push((source, len));
        self.descs.push(WeightDesc { len });
        WeightId(u32::try_from(self.weights.len() - 1).unwrap_or(u32::MAX))
    }

    pub(crate) fn push(&mut self, step: Step) {
        self.steps.push(step);
    }
}

impl<S: From<String>> Builder<S> {
    /// A checkpoint tensor as it is.
    pub(crate) fn plain(&mut self, name: &str, len: usize) -> WeightId {
        self.weight(S::from(name.to_owned()), len)
    }

    /// The gain and bias of the layer norm `prefix`.
    pub(crate) fn norm_params(&mut self, prefix: &str, width: usize) -> (WeightId, WeightId) {
        (
            self.plain(&format!("{prefix}.weight"), width),
            self.plain(&format!("{prefix}.bias"), width),
        )
    }

    /// `dst = src * W^T + b` with the tensors `{name}.weight` and `{name}.bias`.
    pub(crate) fn linear(
        &mut self,
        name: &str,
        (src, dst, residual): (View, View, Option<View>),
        rows: usize,
    ) {
        let weight = self.plain(&format!("{name}.weight"), dst.c * src.c);
        let bias = self.plain(&format!("{name}.bias"), dst.c);
        self.push(Step::Linear(Linear {
            src,
            dst,
            residual,
            weight,
            bias,
            rows,
        }));
    }

    /// A layer norm with the tensors of `prefix`.
    pub(crate) fn layer_norm(
        &mut self,
        prefix: &str,
        (src, dst): (View, View),
        rows: usize,
        eps: f32,
    ) {
        let (weight, bias) = self.norm_params(prefix, src.c);
        self.push(Step::LayerNorm(LayerNorm {
            src,
            dst,
            weight,
            bias,
            rows,
            eps,
        }));
    }
}

/// `view`'s channels `c_off..c_off + c`.
pub(crate) fn channels(view: View, c_off: usize, c: usize) -> View {
    View {
        c_off: view.c_off + c_off,
        c,
        ..view
    }
}
