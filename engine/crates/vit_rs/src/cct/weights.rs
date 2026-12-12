//! The program's weights from the checkpoint's tensors: the kernels' layouts and the constants
//! made at load. The checkpoint stays as the converter wrote it (`export/weights/plate_reader.py`).

use super::graph::{CctWeight, HeadPad};
use super::spec::CctSpec;
use gpu_runtime::checkpoint::{build_weights, layout};

use crate::arch::builder::WeightPlan;
use crate::weights::{Checkpoint, LoadError};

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
    build_weights(
        plan,
        |w| (&w.source, w.len),
        |source, len| one(source, len, ckpt, spec),
    )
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
        CctWeight::HeadRows { name, pad, cols } => pad_rows(ckpt.get(name)?, *pad, *cols),
        CctWeight::HeadCols { name, pad } => pad_cols(ckpt.get(name)?, *pad),
        CctWeight::Zeros => vec![0.0; len],
        CctWeight::ReducerQueries(pad) => pad_cols(&reducer_queries(ckpt, spec)?, *pad),
    })
}

/// `[groups * from][cols]` as `[groups * to][cols]`: each head's rows, then `to - from` zero rows.
/// A tensor that is not `groups * from * cols` long comes out of the wrong length, which the caller
/// ([`build_weights`]) refuses by name.
pub(super) fn pad_rows(x: &[f32], pad: HeadPad, cols: usize) -> Vec<f32> {
    let HeadPad { from, to, .. } = pad;
    let mut out = Vec::with_capacity(x.len() / from.max(1) * to);
    for head in x.chunks((from * cols).max(1)) {
        out.extend_from_slice(head);
        out.resize(out.len() + to.saturating_sub(from) * cols, 0.0);
    }
    out
}

/// `[rows][groups * from]` as `[rows][groups * to]`: each head's columns, then `to - from` zero
/// columns. A wrong length is refused by the caller as for [`pad_rows`].
pub(super) fn pad_cols(x: &[f32], pad: HeadPad) -> Vec<f32> {
    let HeadPad { groups, from, to } = pad;
    let mut out = Vec::with_capacity(x.len() / from.max(1) * to);
    for row in x.chunks((groups * from).max(1)) {
        for head in row.chunks(from.max(1)) {
            out.extend_from_slice(head);
            out.resize(out.len() + to.saturating_sub(from), 0.0);
        }
    }
    out
}

/// `[oc][ic][ky][kx]` to `[oc][ky][kx][ic]`.
fn conv_kernel(kernel: &[f32], (oc, ic, k): (usize, usize, usize)) -> Vec<f32> {
    layout::dense_taps(kernel, (oc, ic, k * k), ic)
}

/// `[c][1][3][3]` to `[ky * 3 + kx][c]`, the depthwise layout.
fn blur(kernel: &[f32], c: usize) -> Vec<f32> {
    layout::depthwise_taps(kernel, (c, 9), c)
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
