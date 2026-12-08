//! The whole vision tower as `core/vision_encoder/pe.py` computes it, on the checkpoint's own
//! tensors: interleaved rotary pairs, the fused `in_proj`, the `PyTorch` layouts. The lowering
//! applies the shipped channel permutation and re-lays the weights; this is the model it is
//! judged against, stage by stage.

use super::ops::{add, attention, gelu, l2_normalize, layer_norm, linear, rope_interleaved};
use crate::SpecError;
use crate::arch::PeSpec;
use crate::weights::tables::{interpolate_grid, rope_tables_interleaved};
use crate::weights::{Checkpoint, LoadError};

/// Every stage of one image's pass, the values the lowering's [`crate::arch::Stop`]s end at.
#[derive(Debug, Clone, PartialEq)]
pub struct Stages {
    /// After `ln_pre`, `[tokens][width]`.
    pub embedded: Vec<f32>,
    /// The residual stream after each block, `[tokens][width]`.
    pub blocks: Vec<Vec<f32>>,
    /// After `ln_post`, `[tokens][width]`.
    pub normed: Vec<f32>,
    /// The pooling head's result, `[width]`.
    pub pooled: Vec<f32>,
    /// The embedding, L2-normalised, `[output_dim]`.
    pub embedding: Vec<f32>,
}

/// Why the reference could not run.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReferenceError {
    /// The size is not a bucket.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// A tensor is missing.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// The image is not `3 * size * size` bytes.
    #[error("an image of side {size} has {want} bytes, got {got}")]
    Image {
        /// The side.
        size: usize,
        /// Bytes expected.
        want: usize,
        /// Bytes given.
        got: usize,
    },
}

/// One image (planar `uint8`, `[3][size][size]`) through the model at the bucket of side `size`.
///
/// # Errors
///
/// [`ReferenceError`] for a size that is not a bucket, a missing tensor or an image of the wrong
/// size.
pub fn forward(
    spec: &PeSpec,
    ckpt: &Checkpoint,
    size: usize,
    image: &[u8],
) -> Result<Stages, ReferenceError> {
    let bucket = spec.bucket(size)?;
    if image.len() != 3 * size * size {
        return Err(ReferenceError::Image {
            size,
            want: 3 * size * size,
            got: image.len(),
        });
    }
    let eps = spec.ln_eps;
    let w = spec.width;
    let norm = |x: &[f32], prefix: &str| -> Result<Vec<f32>, LoadError> {
        Ok(layer_norm(
            x,
            w,
            (
                ckpt.get(&format!("{prefix}.weight"))?,
                ckpt.get(&format!("{prefix}.bias"))?,
            ),
            eps,
        ))
    };
    let mut x = patch_tokens(spec, ckpt, size, image)?;
    let pretrain = spec.grid(spec.pretrain_image_size).unwrap_or(0);
    let positions = ckpt.get("positional_embedding")?;
    let patch_pos = interpolate_grid(&positions[w..], pretrain, bucket.grid, w);
    let table: Vec<f32> = positions[..w].iter().chain(&patch_pos).copied().collect();
    x = add(&x, &table);
    let embedded = norm(&x, "ln_pre")?;
    x.clone_from(&embedded);
    let (cos, sin) = rope_tables_interleaved(spec.head_dim(), bucket.grid, spec.rope_theta);
    let mut blocks = Vec::with_capacity(spec.layers);
    for i in 0..spec.layers {
        let block = format!("transformer.resblocks.{i}");
        let n1 = norm(&x, &format!("{block}.ln_1"))?;
        let branch = self_attention(spec, ckpt, &format!("{block}.attn"), &n1, (&cos, &sin))?;
        x = add(&x, &branch);
        let n2 = norm(&x, &format!("{block}.ln_2"))?;
        x = add(&x, &mlp(ckpt, &format!("{block}.mlp"), &n2, w)?);
        blocks.push(x.clone());
    }
    let normed = norm(&x, "ln_post")?;
    let pooled = attention_pool(spec, ckpt, &normed)?;
    let projected = linear(
        &pooled,
        w,
        &transpose(ckpt.get("proj")?, w, spec.output_dim),
        &vec![0.0; spec.output_dim],
    );
    Ok(Stages {
        embedded,
        blocks,
        normed,
        pooled,
        embedding: l2_normalize(&projected, 1e-12),
    })
}

/// The class token and the patch convolution of the normalised image: `[tokens][width]` with the
/// class embedding in row 0 and the patches (no bias) after it.
fn patch_tokens(
    spec: &PeSpec,
    ckpt: &Checkpoint,
    size: usize,
    image: &[u8],
) -> Result<Vec<f32>, LoadError> {
    let (w, p) = (spec.width, spec.patch_size);
    let g = size / p;
    let conv = ckpt.get("conv1.weight")?;
    let pixel = |c: usize, y: usize, x: usize| -> f32 {
        (f32::from(image[(c * size + y) * size + x]) / 255.0 - 0.5) / 0.5
    };
    let mut out = ckpt.get("class_embedding")?.to_vec();
    for gy in 0..g {
        for gx in 0..g {
            for o in 0..w {
                let mut acc = 0.0f64;
                for c in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            acc += f64::from(conv[((o * 3 + c) * p + ky) * p + kx])
                                * f64::from(pixel(c, gy * p + ky, gx * p + kx));
                        }
                    }
                }
                out.push(acc as f32);
            }
        }
    }
    Ok(out)
}

/// `SelfAttention.forward` on the normalised tokens, rotary pairs interleaved.
fn self_attention(
    spec: &PeSpec,
    ckpt: &Checkpoint,
    prefix: &str,
    x: &[f32],
    tables: (&[f32], &[f32]),
) -> Result<Vec<f32>, LoadError> {
    let (w, hd) = (spec.width, spec.head_dim());
    let qkv = linear(
        x,
        w,
        ckpt.get(&format!("{prefix}.in_proj_weight"))?,
        ckpt.get(&format!("{prefix}.in_proj_bias"))?,
    );
    let part = |i: usize| -> Vec<f32> {
        qkv.chunks(3 * w)
            .flat_map(|row| row[i * w..(i + 1) * w].iter().copied())
            .collect()
    };
    let q = rope_interleaved(&part(0), spec.heads, hd, tables);
    let k = rope_interleaved(&part(1), spec.heads, hd, tables);
    let ctx = attention((&q, &k, &part(2)), spec.heads, hd, (hd as f64).powf(-0.5));
    Ok(linear(
        &ctx,
        w,
        ckpt.get(&format!("{prefix}.out_proj.weight"))?,
        ckpt.get(&format!("{prefix}.out_proj.bias"))?,
    ))
}

/// `Linear -> GELU -> Linear` under `prefix`.
fn mlp(ckpt: &Checkpoint, prefix: &str, x: &[f32], w: usize) -> Result<Vec<f32>, LoadError> {
    let fc_bias = ckpt.get(&format!("{prefix}.c_fc.bias"))?;
    let hidden = gelu(&linear(
        x,
        w,
        ckpt.get(&format!("{prefix}.c_fc.weight"))?,
        fc_bias,
    ));
    Ok(linear(
        &hidden,
        fc_bias.len(),
        ckpt.get(&format!("{prefix}.c_proj.weight"))?,
        ckpt.get(&format!("{prefix}.c_proj.bias"))?,
    ))
}

/// `AttentionPooling.forward`: one learned query over the tokens through `nn.MultiheadAttention`,
/// then the residual MLP.
fn attention_pool(spec: &PeSpec, ckpt: &Checkpoint, tokens: &[f32]) -> Result<Vec<f32>, LoadError> {
    let w = spec.width;
    let weight = ckpt.get("attn_pool.attn.in_proj_weight")?;
    let bias = ckpt.get("attn_pool.attn.in_proj_bias")?;
    let rows = |i: usize| {
        (
            &weight[i * w * w..(i + 1) * w * w],
            &bias[i * w..(i + 1) * w],
        )
    };
    let (wq, bq) = rows(0);
    let q = linear(ckpt.get("attn_pool.probe")?, w, wq, bq);
    let (wk, bk) = rows(1);
    let (wv, bv) = rows(2);
    let k = linear(tokens, w, wk, bk);
    let v = linear(tokens, w, wv, bv);
    let heads = spec.pool_heads;
    let ctx = attention(
        (&q, &k, &v),
        heads,
        w / heads,
        ((w / heads) as f64).powf(-0.5),
    );
    let out = linear(
        &ctx,
        w,
        ckpt.get("attn_pool.attn.out_proj.weight")?,
        ckpt.get("attn_pool.attn.out_proj.bias")?,
    );
    let normed = layer_norm(
        &out,
        w,
        (
            ckpt.get("attn_pool.layernorm.weight")?,
            ckpt.get("attn_pool.layernorm.bias")?,
        ),
        spec.ln_eps,
    );
    Ok(add(&out, &mlp(ckpt, "attn_pool.mlp", &normed, w)?))
}

/// `[rows][cols]` to `[cols][rows]`.
fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| values[r * cols + c]))
        .collect()
}
