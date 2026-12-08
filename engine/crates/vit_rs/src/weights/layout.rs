//! The program's weights from the checkpoint's tensors: the kernels' layouts and the tables made
//! at load. The checkpoint stays as `PyTorch` has it; one file serves every bucket and precision.

use super::tables::{head_permutation, interpolate_grid, rope_tables_half_split};
use super::{Checkpoint, LoadError};
use crate::arch::{Bucket, PeSpec, WeightSource};

/// Little-endian `f32` values of a safetensors tensor's bytes.
#[must_use]
pub fn f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The weight `source` names, in the layout the program's step reads.
///
/// # Errors
///
/// [`LoadError::Tensor`] when a tensor the source needs is not in the checkpoint.
pub fn build(
    source: &WeightSource,
    ckpt: &Checkpoint,
    spec: &PeSpec,
    bucket: Bucket,
) -> Result<Vec<f32>, LoadError> {
    let w = spec.width;
    Ok(match source {
        WeightSource::Plain(name) => ckpt.get(name)?.to_vec(),
        WeightSource::PatchWeight => patch_weight(ckpt.get("conv1.weight")?, w, spec.patch_size),
        WeightSource::PatchBias => patch_bias(ckpt.get("conv1.weight")?, w),
        WeightSource::ClsRow => ckpt
            .get("class_embedding")?
            .iter()
            .zip(ckpt.get("positional_embedding")?)
            .map(|(c, p)| c + p)
            .collect(),
        WeightSource::PatchPositions => {
            let grid = spec.grid(spec.pretrain_image_size).unwrap_or(0);
            interpolate_grid(
                &ckpt.get("positional_embedding")?[w..],
                grid,
                bucket.grid,
                w,
            )
        }
        WeightSource::RopeCos => {
            rope_tables_half_split(spec.head_dim(), bucket.grid, spec.rope_theta).0
        }
        WeightSource::RopeSin => {
            rope_tables_half_split(spec.head_dim(), bucket.grid, spec.rope_theta).1
        }
        WeightSource::QkvWeight(name) => permute_qk(ckpt.get(name)?, spec, w),
        WeightSource::QkvBias(name) => permute_qk(ckpt.get(name)?, spec, 1),
        WeightSource::PoolQuery => pool_query(ckpt, w)?,
        WeightSource::PoolKvWeight => ckpt.get("attn_pool.attn.in_proj_weight")?[w * w..].to_vec(),
        WeightSource::PoolKvBias => ckpt.get("attn_pool.attn.in_proj_bias")?[w..].to_vec(),
        WeightSource::ProjWeight => transpose(ckpt.get("proj")?, w, spec.output_dim),
        WeightSource::Zeros => vec![0.0; spec.output_dim],
    })
}

/// `[oc][c][ky][kx]` to `[oc][ky][kx][c]`, doubled: the `uint8` first layer divides by 255 and the
/// model's own scaling is `x / 127.5 - 1`.
fn patch_weight(conv: &[f32], oc: usize, p: usize) -> Vec<f32> {
    let mut out = vec![0.0; oc * p * p * 3];
    for o in 0..oc {
        for c in 0..3 {
            for tap in 0..p * p {
                out[(o * p * p + tap) * 3 + c] = 2.0 * conv[(o * 3 + c) * p * p + tap];
            }
        }
    }
    out
}

/// Minus the sum of each filter's `3 * p * p` taps, accumulated in f64.
fn patch_bias(conv: &[f32], oc: usize) -> Vec<f32> {
    conv.chunks(conv.len() / oc)
        .map(|filter| -filter.iter().map(|v| f64::from(*v)).sum::<f64>() as f32)
        .collect()
}

/// The rows of `in_proj_weight` (`columns` wide) or entries of `in_proj_bias` (`columns` = 1)
/// with the query and key channels of every head in the shipped order: even channels, then odd
/// (`export/pe_rope_layout.py::_qk_column_order`, which permutes the columns of the transposed
/// weight that `PyTorch` stores as rows). The value rows are untouched.
fn permute_qk(values: &[f32], spec: &PeSpec, columns: usize) -> Vec<f32> {
    let (w, hd) = (spec.width, spec.head_dim());
    let order = head_permutation(hd);
    let mut out = values.to_vec();
    for section in 0..2 {
        for head in 0..spec.heads {
            for (j, source) in order.iter().enumerate() {
                let to = section * w + head * hd + j;
                let from = section * w + head * hd + source;
                out[to * columns..(to + 1) * columns]
                    .copy_from_slice(&values[from * columns..(from + 1) * columns]);
            }
        }
    }
    out
}

/// `probe * Wq^T + bq`, accumulated in f64.
fn pool_query(ckpt: &Checkpoint, w: usize) -> Result<Vec<f32>, LoadError> {
    let probe = ckpt.get("attn_pool.probe")?;
    let weight = ckpt.get("attn_pool.attn.in_proj_weight")?;
    let bias = ckpt.get("attn_pool.attn.in_proj_bias")?;
    Ok((0..w)
        .map(|o| {
            let dot: f64 = (0..w)
                .map(|i| f64::from(probe[i]) * f64::from(weight[o * w + i]))
                .sum();
            (dot + f64::from(bias[o])) as f32
        })
        .collect())
}

/// `[rows][cols]` to `[cols][rows]`.
fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| values[r * cols + c]))
        .collect()
}
