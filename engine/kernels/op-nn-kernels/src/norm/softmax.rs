// SPDX-License-Identifier: AGPL-3.0-or-later
//! Softmax over rows: `exp(x - max) / sum(exp(x - max))`.
//!
//! FP32 inside, one rounding on the store. A row whose maximum is `-inf` (every element masked)
//! gives NaN, as PyTorch's does; the caller masks with a finite value when it wants zeros.

use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

use crate::common::{Act, MAX_WARPS, block_max, block_sum};

#[inline(always)]
fn run<A: Act>(x: &[A], out: &mut DisjointSlice<A>, d: u32) {
    static mut SCRATCH: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to the block's shared array; only the block reductions touch it.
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
    let mut largest = f32::NEG_INFINITY;
    let mut i = tid;
    while i < d {
        // SAFETY: `i < d`, inside the row.
        largest = largest.max(unsafe { *xr.add(i) }.load());
        i += threads;
    }
    // SAFETY: every thread of the block reaches this call; `scratch` is the block's.
    let largest = unsafe { block_max(largest, scratch) };
    let mut sum = 0.0f32;
    let mut i = tid;
    while i < d {
        // SAFETY: as above.
        sum += (unsafe { *xr.add(i) }.load() - largest).exp();
        i += threads;
    }
    // SAFETY: as above.
    let sum = unsafe { block_sum(sum, scratch) };
    let mut i = tid;
    while i < d {
        // SAFETY: as above; this thread owns element `i` of `out`.
        unsafe {
            *outr.add(i) = A::store(((*xr.add(i)).load() - largest).exp() / sum);
        }
        i += threads;
    }
}

/// Softmax over FP16 rows of `d`: one block per row, [`super::ROW_THREADS`] threads.
#[kernel]
pub fn norm_softmax_f16(x: &[u16], mut out: DisjointSlice<u16>, d: u32) {
    run(x, &mut out, d);
}

/// Softmax over FP32 rows of `d`: one block per row, [`super::ROW_THREADS`] threads.
#[kernel]
pub fn norm_softmax_f32(x: &[f32], mut out: DisjointSlice<f32>, d: u32) {
    run(x, &mut out, d);
}
