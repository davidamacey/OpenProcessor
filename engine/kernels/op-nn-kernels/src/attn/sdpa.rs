// SPDX-License-Identifier: AGPL-3.0-or-later
//! Scaled dot-product attention with an online softmax (the FlashAttention recurrence), one warp
//! per query row, FP32 or FP16 storage.
//!
//! For one head, one query `q` and keys and values `k_j`, `v_j` (`torch.nn.functional.
//! scaled_dot_product_attention`, no dropout; with `causal` the mask of `is_causal=True`):
//!
//! ```text
//! s_j   = scale * sum_d q_d * k_jd
//! m'    = max(m, s_j);  p = exp(s_j - m');  l = l * exp(m - m') + p
//! acc   = acc * exp(m - m') + p * v_j          (j ascending)
//! out   = acc / l
//! ```
//!
//! so no score matrix is kept and any key count fits. A causal launch (`causal != 0`, `lq == lk`:
//! self-attention) lets query `i` see the keys `0..=i` only, which is a shorter loop, not a mask
//! added to the scores. The lane `l` of the warp owns the channels
//! `l, l + 32, l + 64, l + 96` of the head that lie below `head_dim`, so a head is 1 to
//! [`MAX_HEAD_DIM`] channels wide (a lane past the end of a 56-wide head holds one channel fewer,
//! past a 28-wide head none, and adds 0 to the dot product); a score is the lanes' partial dot
//! products added by an xor butterfly over the warp, so every lane holds the same score and the
//! same running state. The query, key and value rows are read
//! through a view each (`pix`, `img` strides, the head's first channel `head * head_dim`); the
//! keys and values share one layout, because they always come from one fused product (the `qkv`
//! buffer of a block, the key and value product of the pooling head). A query row's result depends on that row only: batch
//! invariant by construction. The tensor-core `mma` form of the sibling transcription project's
//! `nattn_flash_lens_h64` is the measured speed arm (card P3.1 gate), not built here.

use cuda_device::{DisjointSlice, kernel, thread, warp};

use super::{MAX_HEAD_DIM, SDPA_WARPS};
use crate::common::Act;

/// Channels one lane holds at the widest head.
const MAX_PER_LANE: usize = MAX_HEAD_DIM / 32;

#[inline(always)]
fn run<A: Act>(
    (q, k, v): (&[A], &[A], &[A]),
    out: &mut DisjointSlice<A>,
    (lq, lk, head_dim): (u32, u32, u32),
    (scale, causal): (f32, u32),
    strides: [u32; 6],
) {
    // `(pix, img)` of the query view, of the shared key and value view, and of the output.
    let [q_pix, q_img, kv_pix, kv_img, o_pix, o_img] = strides;
    let (q_pix, q_img) = (q_pix as usize, q_img as usize);
    let (kv_pix, kv_img) = (kv_pix as usize, kv_img as usize);
    let (o_pix, o_img) = (o_pix as usize, o_img as usize);
    let lane = warp::lane_id() as usize;
    let query = thread::blockIdx_x() as usize * SDPA_WARPS + thread::threadIdx_x() as usize / 32;
    let (head, image) = (thread::blockIdx_y() as usize, thread::blockIdx_z() as usize);
    if query >= lq as usize {
        return;
    }
    let hd = head_dim as usize;
    let keys = if causal != 0 {
        (lk as usize).min(query + 1)
    } else {
        lk as usize
    };
    let per_lane = hd.div_ceil(32);
    let q_at = image * q_img + query * q_pix + head * hd + lane;
    let mut qv = [0.0f32; MAX_PER_LANE];
    let mut t = 0;
    while t < per_lane {
        if lane + 32 * t < hd {
            qv[t] = q[q_at + 32 * t].load();
        }
        t += 1;
    }
    let kv_first = image * kv_img + head * hd + lane;
    let mut acc = [0.0f32; MAX_PER_LANE];
    let (mut running_max, mut running_sum) = (f32::NEG_INFINITY, 0.0f32);
    let mut j = 0;
    while j < keys {
        let k_row = kv_first + j * kv_pix;
        let mut dot = 0.0f32;
        let mut t = 0;
        while t < per_lane {
            if lane + 32 * t < hd {
                dot += qv[t] * k[k_row + 32 * t].load();
            }
            t += 1;
        }
        let mut offset = 16u32;
        while offset > 0 {
            dot += warp::shuffle_xor_f32(dot, offset);
            offset >>= 1;
        }
        let score = dot * scale;
        let new_max = running_max.max(score);
        let correction = (running_max - new_max).exp();
        let weight = (score - new_max).exp();
        running_sum = running_sum * correction + weight;
        let v_row = kv_first + j * kv_pix;
        let mut t = 0;
        while t < per_lane {
            if lane + 32 * t < hd {
                acc[t] = acc[t] * correction + weight * v[v_row + 32 * t].load();
            }
            t += 1;
        }
        running_max = new_max;
        j += 1;
    }
    let o_at = image * o_img + query * o_pix + head * hd + lane;
    let mut t = 0;
    while t < per_lane {
        if lane + 32 * t < hd {
            // SAFETY: the launcher checks `out` covers `batch` images of `lq` rows of at least
            // `heads * head_dim` channels at these strides; this lane owns channel
            // `lane + 32 * t` of this query's head, which is inside it.
            unsafe { *out.as_mut_ptr().add(o_at + 32 * t) = A::store(acc[t] / running_sum) };
        }
        t += 1;
    }
}

/// Attention over FP16 values. Grid `(ceil(lq / SDPA_WARPS), heads, batch)` of `32 * SDPA_WARPS`
/// threads. The launcher checks `lk >= 1`, `lq == lk` when `causal`, `head_dim` from 1 to
/// [`MAX_HEAD_DIM`] and every view against its strides.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn attn_sdpa_f16(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    mut out: DisjointSlice<u16>,
    lq: u32,
    lk: u32,
    head_dim: u32,
    scale: f32,
    causal: u32,
    q_pix: u32,
    q_img: u32,
    kv_pix: u32,
    kv_img: u32,
    o_pix: u32,
    o_img: u32,
) {
    let strides = [q_pix, q_img, kv_pix, kv_img, o_pix, o_img];
    run(
        (q, k, v),
        &mut out,
        (lq, lk, head_dim),
        (scale, causal),
        strides,
    );
}

/// Attention over FP32 values; see [`attn_sdpa_f16`].
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn attn_sdpa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mut out: DisjointSlice<f32>,
    lq: u32,
    lk: u32,
    head_dim: u32,
    scale: f32,
    causal: u32,
    q_pix: u32,
    q_img: u32,
    kv_pix: u32,
    kv_img: u32,
    o_pix: u32,
    o_img: u32,
) {
    let strides = [q_pix, q_img, kv_pix, kv_img, o_pix, o_img];
    run(
        (q, k, v),
        &mut out,
        (lq, lk, head_dim),
        (scale, causal),
        strides,
    );
}
