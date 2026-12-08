// SPDX-License-Identifier: AGPL-3.0-or-later
//! Layer norm over rows: `out = (x - mean) * rstd * w + b`.
//!
//! FP32 mean and biased variance, two passes over the row, `1 / sqrt(var + eps)` as ONNX Runtime's
//! `LayerNormalization` and `torch.nn.functional.layer_norm` define it, one rounding on the store.
//! Same algorithm as the sibling transcription project's `wenc_layernorm`
//! (`engine/kernels/ot-whisper-kernels/src/wenc.rs`, `release/v0.8.0`, commit `748d2d78e`,
//! Apache-2.0), on elements, in either precision, and with an exact reciprocal square root instead
//! of libdevice's `rsqrtf`, so the area needs no libdevice.

use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

use crate::common::{Act, MAX_WARPS, block_sum};

#[inline(always)]
fn run<A: Act>(x: &[A], w: &[A], b: &[A], out: &mut DisjointSlice<A>, d: u32, eps: f32) {
    static mut SCRATCH: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to the block's shared array; only `block_sum` touches it.
    let scratch = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) };
    let d = d as usize;
    let row = thread::blockIdx_x() as usize * d;
    let (tid, threads) = (
        thread::threadIdx_x() as usize,
        thread::blockDim_x() as usize,
    );
    // SAFETY: the launcher checks `x` and `out` hold whole rows and `w`, `b` one row; rows are
    // disjoint across blocks and a thread writes only the elements it reads.
    let (xr, outr) = unsafe { (x.as_ptr().add(row), out.as_mut_ptr().add(row)) };
    let mut sum = 0.0f32;
    let mut i = tid;
    while i < d {
        // SAFETY: `i < d`, inside the row.
        sum += unsafe { *xr.add(i) }.load();
        i += threads;
    }
    // SAFETY: every thread of the block reaches this call; `scratch` is the block's.
    let mean = unsafe { block_sum(sum, scratch) } / d as f32;
    let mut var = 0.0f32;
    let mut i = tid;
    while i < d {
        // SAFETY: as above.
        let centred = unsafe { *xr.add(i) }.load() - mean;
        var += centred * centred;
        i += threads;
    }
    // SAFETY: as above.
    let variance = unsafe { block_sum(var, scratch) } / d as f32;
    let rstd = 1.0 / (variance + eps).sqrt();
    let mut i = tid;
    while i < d {
        // SAFETY: as above; this thread owns element `i` of `out`.
        unsafe {
            let value = (*xr.add(i)).load();
            *outr.add(i) = A::store((value - mean) * rstd * w[i].load() + b[i].load());
        }
        i += threads;
    }
}

/// Layer norm over FP16 rows of `d`: one block per row, [`super::ROW_THREADS`] threads.
#[kernel]
pub fn norm_layernorm_f16(
    x: &[u16],
    w: &[u16],
    b: &[u16],
    mut out: DisjointSlice<u16>,
    d: u32,
    eps: f32,
) {
    run(x, w, b, &mut out, d, eps);
}

/// Layer norm over FP32 rows of `d`: one block per row, [`super::ROW_THREADS`] threads.
#[kernel]
pub fn norm_layernorm_f32(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    mut out: DisjointSlice<f32>,
    d: u32,
    eps: f32,
) {
    run(x, w, b, &mut out, d, eps);
}
