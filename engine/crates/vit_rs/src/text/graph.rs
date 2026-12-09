//! The lowering of a [`TextSpec`] to a `gpu_nn` [`gpu_nn::net::Program`] (card P4.4): a CLIP-style text tower
//! fed token ids, for rows of a fixed number of ids.
//!
//! ```text
//! embedding   Gather (token table) -> AddRows (the first `tokens` rows of the position table)
//! block x n   LayerNorm -> Linear (fused qkv) -> Sdpa (causal for PE's tower) ->
//!             Linear (out_proj, residual = stream) -> LayerNorm -> Linear (c_fc) -> Gelu ->
//!             Linear (c_proj, residual = stream)
//! head        LayerNorm (ln_final) -> PoolEot (the row at the largest id) ->
//!             Linear (text_projection, no bias) -> L2Norm
//! ```
//!
//! A tower that serves a fixed context (MobileCLIP's) is lowered for exactly that many ids; one
//! that does not (PE's) for any count up to it, with the position table cut to that many rows, as
//! the reference does.

use gpu_nn::net::clip::{Gather, PoolEot};
use gpu_nn::net::vit::{InPlace, L2Norm, Linear, Rows, Sdpa};
use gpu_nn::net::{ProgramInput, Step, View};

use super::spec::TextSpec;
use crate::SpecError;
use crate::builder::{Builder, channels};
use crate::clip::{Lowered, Recipe};

/// Where a lowering stops, for the tests that compare an intermediate stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// After the token and position embedding: `[tokens][width]`.
    Embedded,
    /// After this many blocks: the residual stream, `[tokens][width]`.
    Blocks(usize),
    /// After the final layer norm: `[tokens][width]`.
    Normed,
    /// The end-of-text row times the projection, `[1][output_dim]`.
    Pooled,
    /// The embedding, `[1][output_dim]`, L2-normalised.
    Embedding,
}

/// Lowers `spec` for rows of `tokens` ids and stops where asked.
///
/// # Errors
///
/// [`SpecError::Spec`] for no ids, more than the context, a count other than the context for a
/// tower that serves only the full context, or a `Stop::Blocks` beyond the model's layers.
pub fn lower(spec: &TextSpec, tokens: usize, stop: Stop) -> Result<Lowered, SpecError> {
    if tokens == 0 || tokens > spec.context_length {
        return Err(SpecError::Spec(format!(
            "{tokens} ids for a context of {}",
            spec.context_length
        )));
    }
    if spec.fixed_length && tokens != spec.context_length {
        return Err(SpecError::Spec(format!(
            "{tokens} ids but this tower serves only {} (a fixed length)",
            spec.context_length
        )));
    }
    if matches!(stop, Stop::Blocks(n) if n > spec.layers) {
        return Err(SpecError::Spec(format!(
            "a stop after more than the {} blocks of the model",
            spec.layers
        )));
    }
    let mut b = Builder::<Recipe>::new();
    let x = embed(&mut b, spec, tokens);
    let output = match stop {
        Stop::Embedded => x,
        Stop::Blocks(n) => {
            blocks(&mut b, spec, tokens, x, n);
            x
        }
        Stop::Normed | Stop::Pooled | Stop::Embedding => {
            blocks(&mut b, spec, tokens, x, spec.layers);
            let normed = b.buffer(tokens, spec.width);
            b.layer_norm("ln_final", (x, normed), tokens, spec.ln_eps as f32);
            if matches!(stop, Stop::Normed) {
                normed
            } else {
                head(
                    &mut b,
                    spec,
                    tokens,
                    normed,
                    matches!(stop, Stop::Embedding),
                )
            }
        }
    };
    Ok(Lowered::of(
        b,
        ProgramInput::Tokens {
            len: tokens,
            vocab: spec.vocab_size,
        },
        output.buf,
    ))
}

/// The token and position embedding; returns the residual stream.
fn embed(b: &mut Builder<Recipe>, spec: &TextSpec, tokens: usize) -> View {
    let w = spec.width;
    let x = b.buffer(tokens, w);
    let table = b.plain("token_embedding.weight", spec.vocab_size * w);
    b.push(Step::Gather(Gather {
        dst: x,
        table,
        tokens,
    }));
    let positions = b.weight(
        Recipe::Head {
            name: "positional_embedding".to_owned(),
            rows: tokens,
            width: w,
        },
        tokens * w,
    );
    b.push(Step::AddRows(Rows {
        x,
        rows: tokens,
        table: positions,
    }));
    x
}

/// The first `n` residual attention blocks over the stream `x`.
fn blocks(b: &mut Builder<Recipe>, spec: &TextSpec, tokens: usize, x: View, n: usize) {
    let (w, hd, mlp) = (spec.width, spec.head_dim(), spec.mlp_width());
    let eps = spec.ln_eps as f32;
    let normed = b.buffer(tokens, w);
    let qkv = b.buffer(tokens, 3 * w);
    let ctx = b.buffer(tokens, w);
    let hidden = b.buffer(tokens, mlp);
    for i in 0..n {
        let block = format!("transformer.resblocks.{i}");
        b.layer_norm(&format!("{block}.ln_1"), (x, normed), tokens, eps);
        let weight = b.plain(&format!("{block}.attn.in_proj_weight"), 3 * w * w);
        let bias = b.plain(&format!("{block}.attn.in_proj_bias"), 3 * w);
        b.push(Step::Linear(Linear {
            src: normed,
            dst: qkv,
            residual: None,
            weight,
            bias,
            rows: tokens,
        }));
        b.push(Step::Sdpa(Sdpa {
            q: channels(qkv, 0, w),
            k: channels(qkv, w, w),
            v: channels(qkv, 2 * w, w),
            out: ctx,
            lq: tokens,
            lk: tokens,
            heads: spec.heads,
            head_dim: hd,
            scale: (hd as f32).powf(-0.5),
            causal: spec.causal,
        }));
        b.linear(&format!("{block}.attn.out_proj"), (ctx, x, Some(x)), tokens);
        b.layer_norm(&format!("{block}.ln_2"), (x, normed), tokens, eps);
        b.linear(&format!("{block}.mlp.c_fc"), (normed, hidden, None), tokens);
        b.push(Step::Gelu(InPlace {
            x: hidden,
            rows: tokens,
        }));
        b.linear(&format!("{block}.mlp.c_proj"), (hidden, x, Some(x)), tokens);
    }
}

/// The end-of-text row, the projection and (with `normalise`) the L2 normalisation.
fn head(
    b: &mut Builder<Recipe>,
    spec: &TextSpec,
    tokens: usize,
    normed: View,
    normalise: bool,
) -> View {
    let (w, out) = (spec.width, spec.output_dim);
    let eot = b.buffer(1, w);
    b.push(Step::PoolEot(PoolEot {
        src: normed,
        dst: eot,
        tokens,
    }));
    let pooled = b.buffer(1, out);
    let weight = b.weight(
        Recipe::Transposed {
            name: "text_projection".to_owned(),
            rows: w,
            cols: out,
        },
        out * w,
    );
    let bias = b.weight(Recipe::Zeros, out);
    b.push(Step::Linear(Linear {
        src: eot,
        dst: pooled,
        residual: None,
        weight,
        bias,
        rows: 1,
    }));
    if !normalise {
        return pooled;
    }
    let embedding = b.buffer(1, out);
    b.push(Step::L2Norm(L2Norm {
        src: pooled,
        dst: embedding,
        rows: 1,
        eps: 1e-12,
    }));
    embedding
}
