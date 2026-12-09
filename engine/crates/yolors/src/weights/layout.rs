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

use gpu_runtime::checkpoint::layout;

use crate::arch::{WeightLayout, WeightPlan};

/// `values` (the checkpoint's tensor `plan`) in the kernel's layout.
#[must_use]
pub fn relayout(values: &[f32], plan: &WeightPlan) -> Vec<f32> {
    match plan.layout {
        WeightLayout::Bias => values.to_vec(),
        WeightLayout::Dense { wc } => dense(values, &plan.shape, wc),
        WeightLayout::Depthwise { wc } => depthwise(values, &plan.shape, wc),
        WeightLayout::Transposed2 { wc } => {
            layout::transposed_phases(values, (plan.shape[0], plan.shape[1]), wc)
        }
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
    layout::dense_taps(values, (o, i, kh * kw), wc)
}

/// `[c][1][kh][kw]` to `[kh * kw][wc]`.
fn depthwise(values: &[f32], shape: &[usize], wc: usize) -> Vec<f32> {
    layout::depthwise_taps(values, (shape[0], shape[2] * shape[3]), wc)
}
