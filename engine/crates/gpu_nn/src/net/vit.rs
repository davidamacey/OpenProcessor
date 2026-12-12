//! The steps of a vision transformer (card P3.1): products, layer norms, the exact GELU, the
//! rotary embedding, attention and the row tables.
//!
//! A token buffer is `rows` tokens of `c` channels per image, the same buffers and views as the
//! convolution steps use, so a block is a few launches over a few buffers: layer norm into a
//! scratch buffer, one product into the fused `qkv` buffer, the rotary embedding in place on its
//! query and key channels, attention from `qkv` into a context buffer, a product with the
//! residual stream as its residual. A product's weight is `[n][k]` (`F.linear`'s layout) and its
//! residual may be the destination itself: an element reads its own residual and writes the same
//! element.

use super::{Program, ProgramError, View, WeightId};
use crate::kernels::attn::MAX_HEAD_DIM;

/// `dst = src * weight^T (+ residual) + bias` over `rows` tokens: a `cuBLASLt` product with a
/// fused bias epilogue and `beta = 1` for the residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Linear {
    /// The input, `src.c` channels (the reduction length).
    pub src: View,
    /// The output, `dst.c` channels.
    pub dst: View,
    /// A view of the output's size added to the product, `dst.c` channels; may be `dst`.
    pub residual: Option<View>,
    /// The weight `[dst.c][src.c]`.
    pub weight: WeightId,
    /// The bias, `dst.c` values.
    pub bias: WeightId,
    /// Tokens per image.
    pub rows: usize,
}

/// Layer norm of every token: `(x - mean) * rstd * weight + bias` over its `src.c` channels.
/// `dst` may be `src`: the kernel reads each element before it writes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerNorm {
    /// The input.
    pub src: View,
    /// The output, the same channels.
    pub dst: View,
    /// The gain, `src.c` values.
    pub weight: WeightId,
    /// The bias, `src.c` values.
    pub bias: WeightId,
    /// Tokens per image.
    pub rows: usize,
    /// Added to the variance.
    pub eps: f32,
}

/// An in-place element-wise step over `rows` tokens of a view (the exact-erf GELU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InPlace {
    /// The view.
    pub x: View,
    /// Tokens per image.
    pub rows: usize,
}

/// The half-split rotary embedding of `heads` heads of `head_dim` channels, in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rope {
    /// The rotated channels: `heads * head_dim` of each token (the query and key channels).
    pub x: View,
    /// Tokens per image.
    pub rows: usize,
    /// Heads rotated (queries and keys count separately).
    pub heads: usize,
    /// Channels per head, even.
    pub head_dim: usize,
    /// The cosine table `[rows][head_dim]`.
    pub cos: WeightId,
    /// The sine table `[rows][head_dim]`.
    pub sin: WeightId,
}

/// Attention of `lq` queries over `lk` keys per head, with no mask or the causal one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sdpa {
    /// Queries, `heads * head_dim` channels, `lq` tokens.
    pub q: View,
    /// Keys, `lk` tokens; the layout of the values.
    pub k: View,
    /// Values, `lk` tokens.
    pub v: View,
    /// The context, `heads * head_dim` channels, `lq` tokens.
    pub out: View,
    /// Query tokens per image.
    pub lq: usize,
    /// Key and value tokens per image.
    pub lk: usize,
    /// Heads.
    pub heads: usize,
    /// Channels per head, 1 to 128.
    pub head_dim: usize,
    /// The score scale.
    pub scale: f32,
    /// Query `i` sees the keys `0..=i` only (`is_causal=True`); needs `lq == lk`.
    pub causal: bool,
}

/// A table of `rows` tokens, added to or written into the first `rows` tokens of every image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    /// The tokens.
    pub x: View,
    /// Tokens covered per image.
    pub rows: usize,
    /// The table `[rows][x.c]`, shared by the images.
    pub table: WeightId,
}

/// L2 normalisation of every token: `x / max(||x||, eps)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2Norm {
    /// The input.
    pub src: View,
    /// The output, the same channels.
    pub dst: View,
    /// Tokens per image.
    pub rows: usize,
    /// The floor of the norm.
    pub eps: f32,
}

/// The token and channel axes swapped: `dst[i][c][t] = src[i][t][c]` for every image `i`. `dst`
/// holds `src.c` tokens of `rows` channels. The two buffers are whole (the device launcher takes
/// contiguous images) and are two buffers: a transpose cannot run in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transpose {
    /// The tokens, `rows` of `src.c` channels.
    pub src: View,
    /// The transpose, `src.c` tokens of `rows` channels.
    pub dst: View,
    /// Tokens per image of `src`.
    pub rows: usize,
}

impl Program {
    /// Checks one vision-transformer step; `step` is its index.
    pub(super) fn check_vit(&self, step: usize, s: &super::Step) -> Result<(), ProgramError> {
        use super::Step as S;
        let bad = |reason| ProgramError::Geometry { step, reason };
        match s {
            S::Linear(l) => {
                self.check_view(step, l.src, l.rows)?;
                self.check_view(step, l.dst, l.rows)?;
                if let Some(r) = l.residual {
                    self.check_view(step, r, l.rows)?;
                    if r.c != l.dst.c {
                        return Err(bad("the residual has other channels"));
                    }
                }
                self.check_weight(step, l.weight, l.dst.c * l.src.c)?;
                self.check_weight(step, l.bias, l.dst.c)
            }
            S::LayerNorm(n) => {
                self.check_view(step, n.src, n.rows)?;
                self.check_view(step, n.dst, n.rows)?;
                if n.src.c != n.dst.c {
                    return Err(bad("a layer norm keeps its channels"));
                }
                self.check_weight(step, n.weight, n.src.c)?;
                self.check_weight(step, n.bias, n.src.c)
            }
            S::Gelu(g) => self.check_view(step, g.x, g.rows),
            S::Rope(r) => {
                self.check_view(step, r.x, r.rows)?;
                if r.head_dim == 0 || !r.head_dim.is_multiple_of(2) || r.x.c != r.heads * r.head_dim
                {
                    return Err(bad("the rotated channels are not whole even heads"));
                }
                self.check_weight(step, r.cos, r.rows * r.head_dim)?;
                self.check_weight(step, r.sin, r.rows * r.head_dim)
            }
            S::Sdpa(a) => {
                let c = a.heads * a.head_dim;
                self.check_view(step, a.q, a.lq)?;
                self.check_view(step, a.k, a.lk)?;
                self.check_view(step, a.v, a.lk)?;
                self.check_view(step, a.out, a.lq)?;
                if a.lq == 0 || a.lk == 0 || a.heads == 0 {
                    return Err(bad("an attention with no queries, keys or heads"));
                }
                if a.causal && a.lq != a.lk {
                    return Err(bad("a causal attention has as many queries as keys"));
                }
                if a.head_dim == 0 || a.head_dim > MAX_HEAD_DIM {
                    return Err(bad("a head width the attention kernel does not take"));
                }
                if [a.q.c, a.k.c, a.v.c, a.out.c] != [c; 4] {
                    return Err(bad("attention channel counts disagree with the heads"));
                }
                if a.k.buf != a.v.buf {
                    return Err(bad(
                        "the keys and the values must share one buffer's layout",
                    ));
                }
                Ok(())
            }
            S::AddRows(r) | S::SetRows(r) => {
                self.check_view(step, r.x, r.rows)?;
                self.check_weight(step, r.table, r.rows * r.x.c)
            }
            S::L2Norm(n) => {
                self.check_view(step, n.src, n.rows)?;
                self.check_view(step, n.dst, n.rows)?;
                if n.src.c != n.dst.c {
                    return Err(bad("a normalisation keeps its channels"));
                }
                Ok(())
            }
            S::Transpose(t) => {
                if t.rows == 0 {
                    return Err(bad("a transpose of no tokens"));
                }
                self.check_view(step, t.src, t.rows)?;
                self.check_view(step, t.dst, t.src.c)?;
                if t.dst.c != t.rows {
                    return Err(bad(
                        "a transpose writes as many channels as the source has tokens",
                    ));
                }
                if t.src.buf == t.dst.buf {
                    return Err(bad("a transpose writes a buffer other than its source"));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
