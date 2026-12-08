// SPDX-License-Identifier: AGPL-3.0-or-later
//! Row L2 normalisation: `out = x / max(sqrt(sum x^2), eps)`.
//!
//! The definition of `torch.nn.functional.normalize(x, p=2, dim=-1, eps=1e-12)`, which ends the
//! PE-Core image encoder (`encode_image(..., normalize=True)`). FP32 sum of squares in the block
//! order of [`crate::common::block_sum`], one division per element, one rounding on the store.

use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

use crate::common::{Act, MAX_WARPS, block_sum};

#[inline(always)]
fn run<A: Act>(x: &[A], out: &mut DisjointSlice<A>, d: u32, eps: f32) {
    static mut SCRATCH: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to the block's shared array; only `block_sum` touches it.
    let scratch = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) };
    let d = d as usize;
    let row = thread::blockIdx_x() as usize * d;
    let (tid, threads) = (
        thread::threadIdx_x() as usize,
        thread::blockDim_x() as usize,
    );
    // SAFETY: the launcher checks `x` and `out` hold whole rows; rows are disjoint across blocks
    // and a thread writes only the elements it reads.
    let (xr, outr) = unsafe { (x.as_ptr().add(row), out.as_mut_ptr().add(row)) };
    let mut squares = 0.0f32;
    let mut i = tid;
    while i < d {
        // SAFETY: `i < d`, inside the row.
        let value = unsafe { *xr.add(i) }.load();
        squares += value * value;
        i += threads;
    }
    // SAFETY: every thread of the block reaches this call; `scratch` is the block's.
    let norm = unsafe { block_sum(squares, scratch) }.sqrt();
    let denominator = norm.max(eps);
    let mut i = tid;
    while i < d {
        // SAFETY: as above; this thread owns element `i` of `out`.
        unsafe { *outr.add(i) = A::store((*xr.add(i)).load() / denominator) };
        i += threads;
    }
}

/// L2 normalisation of FP16 rows of `d`: one block per row, [`super::ROW_THREADS`] threads.
#[kernel]
pub fn norm_l2_f16(x: &[u16], mut out: DisjointSlice<u16>, d: u32, eps: f32) {
    run(x, &mut out, d, eps);
}

/// L2 normalisation of FP32 rows of `d`: one block per row, [`super::ROW_THREADS`] threads.
#[kernel]
pub fn norm_l2_f32(x: &[f32], mut out: DisjointSlice<f32>, d: u32, eps: f32) {
    run(x, &mut out, d, eps);
}
