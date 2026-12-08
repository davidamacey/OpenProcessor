// SPDX-License-Identifier: AGPL-3.0-or-later
//! Position-sensitive attention of `Attention` in Ultralytics' `nn/modules/block.py` (the module
//! inside `PSABlock`, `C2PSA` and the `attn` form of `C3k2`).
//!
//! The input is the fused `qkv` 1x1 convolution's output, `[tokens][heads][2 * key_dim +
//! head_dim]` on the channel axis: per head, `key_dim` query channels, `key_dim` key channels,
//! `head_dim` value channels. For one query token and head, with `scale = key_dim^-0.5`:
//!
//! ```text
//! s_j = sum_d (q_d * scale) * k_jd          (d ascending)
//! p_j = exp(s_j - max s) / sum_j exp(s_j - max s)
//! ctx_e = sum_j v_je * p_j                  (j ascending)
//! ```
//!
//! which is `(v @ softmax((q * scale)^T @ k)^T)` of the module. The kernel also copies the value
//! channels to `v_out` in head-major channel order: the module's positional encoding is a
//! depthwise convolution over `v.reshape(B, C, H, W)`, which in this layout is that copy. One
//! block per `(query, head, image)` keeps a query's result independent of the rest of the launch.
//! The sums are fixed-order; the reductions use `common::block_max` and `block_sum`, whose order
//! `gpu_nn::reference::emulate::block_sum` mirrors. A FlashAttention-style fused form is a later
//! card (P2.3); this is the FP32 oracle path, after the sibling's `nattn` structure.

use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

use super::ATTN_THREADS;
use crate::common::{MAX_WARPS, block_max, block_sum};

/// Most tokens (`H * W`) one head attends over: 16 KiB of scores in shared memory. A 640 input has
/// 400 tokens at stride 32; the launcher refuses a larger map with a typed error.
pub const MAX_TOKENS: usize = 4096;

/// Attention over `n` tokens; grid `(n, heads, batch)` of [`ATTN_THREADS`] threads.
///
/// `qkv` holds channel `head * (2 * key_dim + head_dim) + part * ... + d` of token `t` of image
/// `i` at `i * qkv_img + t * qkv_pix + ...`; `ctx` and `v_out` are written at channel
/// `head * head_dim + e` of their views. `head_dim` must be at most [`ATTN_THREADS`].
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_attn_f32(
    qkv: &[f32],
    mut ctx: DisjointSlice<f32>,
    mut v_out: DisjointSlice<f32>,
    n: u32,
    key_dim: u32,
    head_dim: u32,
    scale: f32,
    qkv_pix: u32,
    qkv_img: u32,
    ctx_pix: u32,
    ctx_img: u32,
    v_pix: u32,
    v_img: u32,
) {
    static mut SCORES: SharedArray<f32, MAX_TOKENS> = SharedArray::UNINIT;
    static mut SCRATCH: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
    // SAFETY: raw pointers to this block's shared arrays: `SCORES` is written per slot by one
    // thread and read after a barrier inside the reductions, `SCRATCH` only by them.
    let scores = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let scratch = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) };
    let (query, head, image) = (
        thread::blockIdx_x() as usize,
        thread::blockIdx_y() as usize,
        thread::blockIdx_z() as usize,
    );
    let tid = thread::threadIdx_x() as usize;
    let (n, kd, hd) = (n as usize, key_dim as usize, head_dim as usize);
    let (pix, img) = (qkv_pix as usize, qkv_img as usize);
    let span = 2 * kd + hd;
    let first = image * img + head * span;
    let q = first + query * pix;

    let mut largest = f32::NEG_INFINITY;
    let mut j = tid;
    while j < n {
        let k = first + j * pix + kd;
        let mut s = 0.0f32;
        let mut d = 0;
        while d < kd {
            s += (qkv[q + d] * scale) * qkv[k + d];
            d += 1;
        }
        // SAFETY: `j < n <= MAX_TOKENS` (the launcher checks) and one thread writes each slot.
        unsafe { scores.add(j).write(s) };
        largest = largest.max(s);
        j += ATTN_THREADS;
    }
    // SAFETY: every thread of the block calls the reductions; `scratch` is the block's.
    let largest = unsafe { block_max(largest, scratch) };
    let mut sum = 0.0f32;
    let mut j = tid;
    while j < n {
        // SAFETY: slot `j` was written by this thread above.
        let e = (unsafe { scores.add(j).read() } - largest).exp();
        unsafe { scores.add(j).write(e) };
        sum += e;
        j += ATTN_THREADS;
    }
    // SAFETY: as above; the reduction's barriers order the writes before the reads below.
    let total = unsafe { block_sum(sum, scratch) };
    if tid < hd {
        let mut acc = 0.0f32;
        let mut j = 0;
        while j < n {
            // SAFETY: `j < n`; every slot was written before the barrier in `block_sum`.
            let p = unsafe { scores.add(j).read() } / total;
            acc += qkv[first + j * pix + 2 * kd + tid] * p;
            j += 1;
        }
        let value = qkv[q + 2 * kd + tid];
        let channel = head * hd + tid;
        let c = image * ctx_img as usize + query * ctx_pix as usize + channel;
        let v = image * v_img as usize + query * v_pix as usize + channel;
        // SAFETY: the launcher sized both outputs for `batch * n` tokens of at least
        // `heads * head_dim` channels; this thread owns channel `tid` of this head's token.
        unsafe {
            *ctx.as_mut_ptr().add(c) = acc;
            *v_out.as_mut_ptr().add(v) = value;
        }
    }
}
