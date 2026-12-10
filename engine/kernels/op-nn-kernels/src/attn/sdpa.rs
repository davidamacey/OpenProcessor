// SPDX-License-Identifier: AGPL-3.0-or-later
//! Scaled dot-product attention with an online softmax (the FlashAttention recurrence), FP32 or
//! FP16 storage, key and value rows staged in shared memory for many query rows at once.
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
//! added to the scores.
//!
//! Each query row is one warp's: the lane `l` owns the channels `l, l + 32, l + 64, l + 96` of the
//! head that lie below `head_dim`, so a head is 1 to [`MAX_HEAD_DIM`] channels wide (a lane past
//! the end of a 56-wide head holds one channel fewer, past a 28-wide head none, and adds 0 to the
//! dot product); a score is the lanes' partial dot products (channels ascending) added by an xor
//! butterfly over the warp, so every lane holds the same score and the same running state. The
//! query, key and value rows are read through a view each (`pix`, `img` strides, the head's first
//! channel `head * head_dim`); the keys and values share one layout, because they always come from
//! one fused product (the `qkv` buffer of a block, the key and value product of the pooling head).
//!
//! Tiled (CUDA C++ Best Practices Guide, "Shared Memory"; the K/V tiling of FlashAttention, Dao et
//! al. 2022, Algorithm 1): a block of [`SDPA_WARPS`] warps owns `SDPA_WARPS * SDPA_QUERIES` query
//! rows of one head of one image, warp `w` the rows `w + SDPA_WARPS * s`. The block stages the
//! keys and values in tiles of [`SDPA_TILE_FLOATS`] floats each (rows of `32 * ceil(head_dim /
//! 32)`, lane `l`'s channels where it reads them, so neither the coalesced load nor the read has a
//! bank conflict), and every warp reads each staged row for its [`SDPA_QUERIES`] rows, against one
//! read from global memory per warp and row before. Unlike FlashAttention, which forms a tile of
//! scores and folds it into the running state once per tile, each query here keeps the exact
//! per-key sequence above: keys ascending, one rescale per key, the same partial products, the
//! same butterfly and the same rounding of every step. The tiling changes which thread loads a
//! value and where it is read from, never what a query row adds or in which order, so the output
//! is the same bits as the one-warp-per-row form and a query row's result depends on that row
//! only: batch invariant by construction. The tensor-core `mma` form of the sibling transcription
//! project's `nattn_flash_lens_h64` is the measured speed arm (card P3.1 gate), not built here.

use cuda_device::{DisjointSlice, DynamicSharedArray, kernel, thread, warp};

use super::{MAX_HEAD_DIM, SDPA_QUERIES, SDPA_TILE_FLOATS, SDPA_WARPS};
use crate::common::Act;

/// Channels one lane holds at the widest head.
const MAX_PER_LANE: usize = MAX_HEAD_DIM / 32;

#[inline(always)]
#[expect(
    clippy::too_many_lines,
    reason = "one function because the shared-memory pointer does not cross a call"
)]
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
    let (lq, lk) = (lq as usize, lk as usize);
    let lane = warp::lane_id() as usize;
    let w = thread::threadIdx_x() as usize / 32;
    let first = thread::blockIdx_x() as usize * SDPA_WARPS * SDPA_QUERIES;
    let (head, image) = (thread::blockIdx_y() as usize, thread::blockIdx_z() as usize);
    let hd = head_dim as usize;
    // A staged row holds `32 * per_lane` floats; lane `l` writes and reads `l + 32 t` of it.
    let row = 32 * hd.div_ceil(32);
    let tile_keys = SDPA_TILE_FLOATS / row;
    let k_tile: *mut f32 = DynamicSharedArray::<f32>::get();
    // SAFETY: the launcher sizes dynamic shared memory for two tiles of `SDPA_TILE_FLOATS`
    // floats, keys then values.
    let v_tile = unsafe { k_tile.add(SDPA_TILE_FLOATS) };

    // This warp's rows; a row past `lq` sees no key, so it takes part in the staging and the
    // barriers and changes no state.
    let mut keys = [0usize; SDPA_QUERIES];
    let mut qv = [[0.0f32; MAX_PER_LANE]; SDPA_QUERIES];
    let mut s = 0;
    while s < SDPA_QUERIES {
        let query = first + w + SDPA_WARPS * s;
        if query < lq {
            keys[s] = if causal != 0 { lk.min(query + 1) } else { lk };
            let q_at = image * q_img + query * q_pix + head * hd + lane;
            let mut t = 0;
            while t < MAX_PER_LANE {
                if lane + 32 * t < hd {
                    qv[s][t] = q[q_at + 32 * t].load();
                }
                t += 1;
            }
        }
        s += 1;
    }
    // The keys any row of the block sees: the last row's under a causal mask.
    let last = lq.min(first + SDPA_WARPS * SDPA_QUERIES) - 1;
    let block_keys = if causal != 0 { lk.min(last + 1) } else { lk };

    let kv_first = image * kv_img + head * hd + lane;
    let mut acc = [[0.0f32; MAX_PER_LANE]; SDPA_QUERIES];
    let mut running_max = [f32::NEG_INFINITY; SDPA_QUERIES];
    let mut running_sum = [0.0f32; SDPA_QUERIES];
    let mut j0 = 0;
    while j0 < block_keys {
        let count = tile_keys.min(block_keys - j0);
        // Warp `w` stages the tile rows `w, w + SDPA_WARPS, ..`, each lane its own channels.
        let mut r = w;
        while r < count {
            let at = kv_first + (j0 + r) * kv_pix;
            let mut t = 0;
            while t < MAX_PER_LANE {
                if lane + 32 * t < hd {
                    let (kx, vx) = (k[at + 32 * t].load(), v[at + 32 * t].load());
                    // SAFETY: `r < tile_keys` and `lane + 32 t < row`, so the slot is inside
                    // each tile; one writer per slot between two barriers.
                    unsafe {
                        *k_tile.add(r * row + lane + 32 * t) = kx;
                        *v_tile.add(r * row + lane + 32 * t) = vx;
                    }
                }
                t += 1;
            }
            r += SDPA_WARPS;
        }
        thread::sync_threads();

        let mut jj = 0;
        while jj < count {
            let j = j0 + jj;
            let staged = jj * row + lane;
            // Every row's partial dot product, then every row's butterfly: independent rows
            // interleave, each in its own order.
            let mut dot = [0.0f32; SDPA_QUERIES];
            let mut vx = [0.0f32; MAX_PER_LANE];
            let mut t = 0;
            while t < MAX_PER_LANE {
                if lane + 32 * t < hd {
                    // SAFETY: slots of row `jj < count` staged before the barrier above.
                    let kx = unsafe { *k_tile.add(staged + 32 * t) };
                    // SAFETY: as above.
                    vx[t] = unsafe { *v_tile.add(staged + 32 * t) };
                    let mut s = 0;
                    while s < SDPA_QUERIES {
                        dot[s] += qv[s][t] * kx;
                        s += 1;
                    }
                }
                t += 1;
            }
            let mut offset = 16u32;
            while offset > 0 {
                let mut s = 0;
                while s < SDPA_QUERIES {
                    dot[s] += warp::shuffle_xor_f32(dot[s], offset);
                    s += 1;
                }
                offset >>= 1;
            }
            let mut s = 0;
            while s < SDPA_QUERIES {
                if j < keys[s] {
                    let score = dot[s] * scale;
                    let new_max = running_max[s].max(score);
                    let correction = (running_max[s] - new_max).exp();
                    let weight = (score - new_max).exp();
                    running_sum[s] = running_sum[s] * correction + weight;
                    let mut t = 0;
                    while t < MAX_PER_LANE {
                        if lane + 32 * t < hd {
                            acc[s][t] = acc[s][t] * correction + weight * vx[t];
                        }
                        t += 1;
                    }
                    running_max[s] = new_max;
                }
                s += 1;
            }
            jj += 1;
        }
        // The next tile overwrites the staged rows.
        thread::sync_threads();
        j0 += tile_keys;
    }

    let mut s = 0;
    while s < SDPA_QUERIES {
        let query = first + w + SDPA_WARPS * s;
        if query < lq {
            let o_at = image * o_img + query * o_pix + head * hd + lane;
            let mut t = 0;
            while t < MAX_PER_LANE {
                if lane + 32 * t < hd {
                    // SAFETY: the launcher checks `out` covers `batch` images of `lq` rows of at
                    // least `heads * head_dim` channels at these strides; this lane owns channel
                    // `lane + 32 * t` of this query's head, which is inside it.
                    unsafe {
                        *out.as_mut_ptr().add(o_at + 32 * t) = A::store(acc[s][t] / running_sum[s]);
                    };
                }
                t += 1;
            }
        }
        s += 1;
    }
}

/// Attention over FP16 values. Grid `(ceil(lq / (SDPA_WARPS * SDPA_QUERIES)), heads, batch)` of
/// `32 * SDPA_WARPS` threads, with `2 * SDPA_TILE_FLOATS` floats of dynamic shared memory. The
/// launcher checks `lk >= 1`, `lq == lk` when `causal`, `head_dim` from 1 to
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
