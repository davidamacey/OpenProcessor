//! Host side of a linear layer: the product `cuBLASLt` runs (cudakit `MatmulPlan`), as
//! `y = x * w^T (+ residual) + bias` over the tokens of a view.
//!
//! One body generic over [`Real`]: `f64` is the oracle, `f32` the product as a plain sequential
//! sum over the reduction axis (`k` ascending). `cuBLASLt` fixes its own summation order per
//! algorithm (cudakit's `MatmulPlan` docs), so a device figure is the third number a limit is
//! set from. The residual is cuBLASLt's `beta * C` term, added to the product before the bias
//! epilogue, which is the order here.

use super::real::Real;
use crate::shape::Layout;

/// A linear layer's operands beyond its shape.
#[derive(Debug, Clone, Copy)]
pub struct LinearOperands<'a, R> {
    /// The input view: `rows` tokens of `k` channels, from the view's first channel and row.
    pub src: &'a [R],
    /// Its strides.
    pub src_layout: Layout,
    /// The weight `[n][k]`, row `o` the weights of output `o` (`F.linear`'s layout).
    pub weight: &'a [R],
    /// One bias per output, `n` values.
    pub bias: &'a [R],
    /// A residual view added to the product before the bias, `n` channels per token.
    pub residual: Option<(&'a [R], Layout)>,
}

/// `batch` images of `rows` tokens through a layer of `k` inputs and `n` outputs. Dense output
/// `[batch][rows][n]`.
///
/// # Panics
///
/// When an operand is shorter than the shape reads.
pub fn linear<R: Real>(
    (batch, rows): (usize, usize),
    (k, n): (usize, usize),
    op: &LinearOperands<'_, R>,
) -> Vec<R> {
    let mut out = Vec::with_capacity(batch * rows * n);
    for image in 0..batch {
        for token in 0..rows {
            let x = op.src_layout.at(image, token, 0);
            for o in 0..n {
                let w = &op.weight[o * k..(o + 1) * k];
                let mut acc = R::ZERO;
                for (i, wi) in w.iter().enumerate() {
                    acc = acc + op.src[x + i] * *wi;
                }
                if let Some((data, layout)) = op.residual {
                    acc = acc + data[layout.at(image, token, o)];
                }
                out.push(acc + op.bias[o]);
            }
        }
    }
    out
}
