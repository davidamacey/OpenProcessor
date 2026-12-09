//! The kernels' weight layouts from the checkpoint's.
//!
//! `[oc][ic][ky][kx]` (`PyTorch` `OIHW`) becomes `[oc][ky][kx][wc]` (`OHWI`), where `wc` is `ic`
//! rounded up to a multiple of 8 and the padding is zero: an implicit GEMM reads each output
//! channel's taps as one contiguous row, and the FP16 path (card P2.3) needs the row length a
//! multiple of 8. A depthwise filter `[c][1][ky][kx]` becomes `[ky * k + kx][wc]` so the channel
//! is the fast axis, as in the NHWC activations. A bias is kept. A linear layer's `[n][k]` is already the
//! kernel's layout (`F.linear`'s); its `n` outputs are padded to a multiple of four with zero weights and a
//! minus-infinity bias (cuBLASLt's 16-byte alignment), so a softmax over the padded logits is the softmax
//! over the real ones.

use crate::arch::{WeightLayout, WeightPlan};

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

/// `values` (the checkpoint's tensor `plan`) in the kernel's layout.
#[must_use]
pub fn relayout(values: &[f32], plan: &WeightPlan) -> Vec<f32> {
    match plan.layout {
        WeightLayout::Bias => values.to_vec(),
        WeightLayout::Dense { wc } => dense(values, &plan.shape, wc),
        WeightLayout::Depthwise { wc } => depthwise(values, &plan.shape, wc),
        WeightLayout::Transposed2 { wc } => transposed2(values, &plan.shape, wc),
        WeightLayout::Linear { n_pad } => {
            let mut out = values.to_vec();
            out.resize(n_pad * plan.shape[1], 0.0);
            out
        }
        WeightLayout::LinearBias { n_pad } => {
            let mut out = values.to_vec();
            out.resize(n_pad, f32::NEG_INFINITY);
            out
        }
    }
}

/// `[o][i][kh][kw]` to `[o][kh][kw][wc]`.
fn dense(values: &[f32], shape: &[usize], wc: usize) -> Vec<f32> {
    let (o, i, kh, kw) = (shape[0], shape[1], shape[2], shape[3]);
    let mut out = vec![0.0; o * kh * kw * wc];
    for oc in 0..o {
        for ic in 0..i {
            for ky in 0..kh {
                for kx in 0..kw {
                    out[((oc * kh + ky) * kw + kx) * wc + ic] =
                        values[((oc * i + ic) * kh + ky) * kw + kx];
                }
            }
        }
    }
    out
}

/// `[ic][oc][2][2]` to `[tap][oc][wc]`, `tap = a * 2 + b`.
fn transposed2(values: &[f32], shape: &[usize], wc: usize) -> Vec<f32> {
    let (ic, oc) = (shape[0], shape[1]);
    let mut out = vec![0.0; 4 * oc * wc];
    for c in 0..ic {
        for o in 0..oc {
            for tap in 0..4 {
                out[(tap * oc + o) * wc + c] = values[(c * oc + o) * 4 + tap];
            }
        }
    }
    out
}

/// `[c][1][kh][kw]` to `[kh * kw][wc]`.
fn depthwise(values: &[f32], shape: &[usize], wc: usize) -> Vec<f32> {
    let (c, kh, kw) = (shape[0], shape[2], shape[3]);
    let mut out = vec![0.0; kh * kw * wc];
    for ch in 0..c {
        for tap in 0..kh * kw {
            out[tap * wc + ch] = values[ch * kh * kw + tap];
        }
    }
    out
}
