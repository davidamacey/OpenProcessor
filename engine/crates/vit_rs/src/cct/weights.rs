//! The program's weights from the checkpoint's tensors: the kernels' layouts and the constants
//! made at load. The checkpoint stays as the converter wrote it (`export/weights/identity_text.py`).

use super::graph::CctWeight;
use super::spec::CctSpec;
use crate::arch::builder::WeightPlan;
use crate::weights::{Checkpoint, LoadError};

fn missing(what: &str, reason: String) -> LoadError {
    LoadError::Tensor {
        name: what.to_owned(),
        reason,
    }
}

/// The weights of a program (a lowering's `weights`, in order).
///
/// # Errors
///
/// [`LoadError::Tensor`] for a tensor the program needs that the checkpoint lacks, or a built
/// weight whose length is not the one the program declared.
pub fn build(
    plan: &[WeightPlan<CctWeight>],
    ckpt: &Checkpoint,
    spec: &CctSpec,
) -> Result<Vec<Vec<f32>>, LoadError> {
    plan.iter()
        .map(|weight| {
            let values = one(&weight.source, weight.len, ckpt, spec)?;
            if values.len() == weight.len {
                Ok(values)
            } else {
                Err(missing(
                    &format!("{:?}", weight.source),
                    format!(
                        "{} values, the program declares {}",
                        values.len(),
                        weight.len
                    ),
                ))
            }
        })
        .collect()
}

fn one(
    source: &CctWeight,
    len: usize,
    ckpt: &Checkpoint,
    spec: &CctSpec,
) -> Result<Vec<f32>, LoadError> {
    let norm = |prefix: &str, part: &str| ckpt.get(&format!("{prefix}.{part}"));
    Ok(match source {
        CctWeight::Plain(name) => ckpt.get(name)?.to_vec(),
        CctWeight::ConvKernel { name, oc, ic, k } => conv_kernel(ckpt.get(name)?, (*oc, *ic, *k)),
        CctWeight::Blur { name, c } => blur(ckpt.get(name)?, *c),
        CctWeight::DytScale { prefix, c } => vec![2.0 * norm(prefix, "alpha")?[0]; *c],
        CctWeight::DytGain { prefix, .. } => {
            norm(prefix, "weight")?.iter().map(|g| 2.0 * g).collect()
        }
        CctWeight::DytShift { prefix, .. } => norm(prefix, "bias")?
            .iter()
            .zip(norm(prefix, "weight")?)
            .map(|(beta, gamma)| beta - gamma)
            .collect(),
        CctWeight::Zeros => vec![0.0; len],
        CctWeight::ReducerQueries => reducer_queries(ckpt, spec)?,
    })
}

/// `[oc][ic][ky][kx]` to `[oc][ky][kx][ic]`.
fn conv_kernel(kernel: &[f32], (oc, ic, k): (usize, usize, usize)) -> Vec<f32> {
    let mut out = vec![0.0; kernel.len()];
    for o in 0..oc {
        for c in 0..ic {
            for tap in 0..k * k {
                out[(o * k * k + tap) * ic + c] = kernel[(o * ic + c) * k * k + tap];
            }
        }
    }
    out
}

/// `[c][1][3][3]` to `[ky * 3 + kx][c]`, the depthwise layout.
fn blur(kernel: &[f32], c: usize) -> Vec<f32> {
    let mut out = vec![0.0; kernel.len()];
    for ch in 0..c {
        for tap in 0..9 {
            out[tap * c + ch] = kernel[ch * 9 + tap];
        }
    }
    out
}

/// `query * Wq^T + bq`, accumulated in f64: what the learned queries become after the query
/// projection, which does not depend on the image.
fn reducer_queries(ckpt: &Checkpoint, spec: &CctSpec) -> Result<Vec<f32>, LoadError> {
    let w = spec.width;
    let query = ckpt.get("reducer.query")?;
    let (weight, bias) = (
        ckpt.get("reducer.attn.q.weight")?,
        ckpt.get("reducer.attn.q.bias")?,
    );
    Ok(query
        .chunks(w)
        .flat_map(|row| {
            (0..w).map(move |o| {
                let dot: f64 = (0..w)
                    .map(|i| f64::from(row[i]) * f64::from(weight[o * w + i]))
                    .sum();
                (dot + f64::from(bias[o])) as f32
            })
        })
        .collect())
}
