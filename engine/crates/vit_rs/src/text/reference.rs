//! The text tower as `PyTorch` states it, in FP32 storage with f64 accumulation: the oracle of the
//! later lowering and kernels. Token ids in, the L2-normalised embedding out.

use super::spec::TextSpec;
use crate::reference::ops::{add, attention_masked, gelu, l2_normalize, layer_norm, linear};
use crate::weights::{Checkpoint, LoadError};

/// Why the reference could not run.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TextError {
    /// A tensor is missing.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// No ids, or more than the context holds.
    #[error("{got} ids for a context of {context}")]
    Length {
        /// Ids given.
        got: usize,
        /// The context.
        context: usize,
    },
    /// The tower serves only inputs of the full context.
    #[error("{got} ids but this tower serves only {context} (a fixed length)")]
    FixedLength {
        /// Ids given.
        got: usize,
        /// The context.
        context: usize,
    },
    /// An id outside the vocabulary.
    #[error("token id {id} at position {at} is outside the vocabulary of {vocab}")]
    TokenOutOfRange {
        /// The id.
        id: i64,
        /// Its position.
        at: usize,
        /// The vocabulary size.
        vocab: usize,
    },
}

/// Every stage of one row's pass, the values the lowering's stops will end at.
#[derive(Debug, Clone, PartialEq)]
pub struct TextStages {
    /// Token plus position embedding, `[tokens][width]`.
    pub embedded: Vec<f32>,
    /// The residual stream after each block, `[tokens][width]`.
    pub blocks: Vec<Vec<f32>>,
    /// After the final layer norm, `[tokens][width]`.
    pub normed: Vec<f32>,
    /// The end-of-text row times the projection, `[output_dim]`.
    pub pooled: Vec<f32>,
    /// The L2-normalised embedding.
    pub embedding: Vec<f32>,
}

/// One row of token ids through the tower.
///
/// # Errors
///
/// [`TextError`] for an input the tower does not serve or a tensor the checkpoint lacks.
pub fn forward(spec: &TextSpec, ckpt: &Checkpoint, ids: &[i64]) -> Result<TextStages, TextError> {
    let embedded = embed(spec, ckpt, ids)?;
    let mut x = embedded.clone();
    let mut blocks = Vec::with_capacity(spec.layers);
    for i in 0..spec.layers {
        x = block(spec, ckpt, &x, i)?;
        blocks.push(x.clone());
    }
    let normed = norm(spec, ckpt, &x, "ln_final")?;
    let (w, eot) = (spec.width, eot_position(ids));
    let projection = ckpt.get("text_projection")?;
    let pooled: Vec<f32> = (0..spec.output_dim)
        .map(|o| {
            normed[eot * w..(eot + 1) * w]
                .iter()
                .enumerate()
                .map(|(c, v)| f64::from(*v) * f64::from(projection[c * spec.output_dim + o]))
                .sum::<f64>() as f32
        })
        .collect();
    let embedding = l2_normalize(&pooled, 1e-12);
    Ok(TextStages {
        embedded,
        blocks,
        normed,
        pooled,
        embedding,
    })
}

fn norm(
    spec: &TextSpec,
    ckpt: &Checkpoint,
    x: &[f32],
    prefix: &str,
) -> Result<Vec<f32>, LoadError> {
    Ok(layer_norm(
        x,
        spec.width,
        (
            ckpt.get(&format!("{prefix}.weight"))?,
            ckpt.get(&format!("{prefix}.bias"))?,
        ),
        spec.ln_eps,
    ))
}

/// Token plus position embedding of one row, `[tokens][width]`.
fn embed(spec: &TextSpec, ckpt: &Checkpoint, ids: &[i64]) -> Result<Vec<f32>, TextError> {
    let (w, len) = (spec.width, ids.len());
    if len == 0 || len > spec.context_length {
        return Err(TextError::Length {
            got: len,
            context: spec.context_length,
        });
    }
    if spec.fixed_length && len != spec.context_length {
        return Err(TextError::FixedLength {
            got: len,
            context: spec.context_length,
        });
    }
    let table = ckpt.get("token_embedding.weight")?;
    let positions = ckpt.get("positional_embedding")?;
    let mut x = Vec::with_capacity(len * w);
    for (at, id) in ids.iter().enumerate() {
        let row = usize::try_from(*id)
            .ok()
            .filter(|r| *r < spec.vocab_size)
            .ok_or(TextError::TokenOutOfRange {
                id: *id,
                at,
                vocab: spec.vocab_size,
            })?;
        x.extend(
            table[row * w..(row + 1) * w]
                .iter()
                .zip(&positions[at * w..(at + 1) * w])
                .map(|(a, b)| a + b),
        );
    }
    Ok(x)
}

/// Residual block `i`: attention (masked when the tower is causal) and the MLP, each after its layer norm.
fn block(spec: &TextSpec, ckpt: &Checkpoint, x: &[f32], i: usize) -> Result<Vec<f32>, LoadError> {
    let (w, p) = (spec.width, format!("transformer.resblocks.{i}"));
    let h = norm(spec, ckpt, x, &format!("{p}.ln_1"))?;
    let qkv = linear(
        &h,
        w,
        ckpt.get(&format!("{p}.attn.in_proj_weight"))?,
        ckpt.get(&format!("{p}.attn.in_proj_bias"))?,
    );
    let part = |from: usize| -> Vec<f32> {
        qkv.chunks(3 * w)
            .flat_map(|row| row[from..from + w].iter().copied())
            .collect()
    };
    let ctx = attention_masked(
        (&part(0), &part(w), &part(2 * w)),
        spec.heads,
        spec.head_dim(),
        (spec.head_dim() as f64).powf(-0.5),
        spec.causal,
    );
    let out = linear(
        &ctx,
        w,
        ckpt.get(&format!("{p}.attn.out_proj.weight"))?,
        ckpt.get(&format!("{p}.attn.out_proj.bias"))?,
    );
    let x = add(x, &out);
    let h = norm(spec, ckpt, &x, &format!("{p}.ln_2"))?;
    let h = gelu(&linear(
        &h,
        w,
        ckpt.get(&format!("{p}.mlp.c_fc.weight"))?,
        ckpt.get(&format!("{p}.mlp.c_fc.bias"))?,
    ));
    let h = linear(
        &h,
        spec.mlp_width(),
        ckpt.get(&format!("{p}.mlp.c_proj.weight"))?,
        ckpt.get(&format!("{p}.mlp.c_proj.bias"))?,
    );
    Ok(add(&x, &h))
}

/// The position of the first largest id: the end-of-text token is the largest id of the
/// vocabulary, which is what the source's `argmax` pooling relies on.
#[must_use]
pub fn eot_position(ids: &[i64]) -> usize {
    ids.iter()
        .enumerate()
        .fold(
            (0, i64::MIN),
            |best, (at, id)| if *id > best.1 { (at, *id) } else { best },
        )
        .0
}
