// SPDX-License-Identifier: Apache-2.0
//! Selection over rows: arg-max and top-k.
//!
//! Scores are row-major `[rows, d]`. Per row the result is the best score(s), ordered by score
//! descending and ties by the lower index. A NaN is never selected; a row with nothing selectable
//! (empty, all NaN) answers `(u32::MAX, -inf)`. `-0.0` and `+0.0` are equal (a tie, broken by
//! index), and the score written out is the input's own value, so a host reference compares
//! bit for bit.
//!
//! Source: `engine/kernels/ot-engine-kernels/src/topk.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`, Apache-2.0). `norm_topk_*` are its two passes unchanged
//! but for the names; `norm_argmax_*` reduce the same keys over a row in one block.
//!
//! Top-k is two passes, no sort of a whole row and no library call:
//!
//! 1. [`norm_topk_chunks`]: one block per `(chunk, row)`. The block stages [`CHUNK`] keys in shared
//!    memory and writes the chunk's `k` best keys, best first.
//! 2. [`norm_topk_merge`]: one block per row reduces the row's `chunks * k` candidates to the
//!    final `k` and writes `(id, score bits)` pairs.
//!
//! Each pass selects by threshold: round `r` takes the largest key strictly below round `r - 1`'s
//! winner. Keys are unique (the index is part of the key), so `k` block-wide max reductions give
//! exactly the `k` best in order. The cost is `k` scans of a chunk held in shared memory, cheap
//! for the small `k` a detector's candidate list asks for; the host caps `k` at [`MAX_K`].

use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};

use crate::common::Act;

/// Threads per block of every kernel here; the host launches exactly this many.
pub const THREADS: usize = super::ROW_THREADS;
/// Warps per block.
const WARPS: usize = THREADS / 32;
/// Scores per chunk in [`norm_topk_chunks`]: 8 per thread, 16 KiB of keys in shared memory.
pub const CHUNK: usize = 2048;
/// The largest `k` the host accepts: each rank costs one scan of the chunk.
pub const MAX_K: usize = 512;

/// The key of a slot that holds no selectable score: NaN, past the row's end, or padding.
const EMPTY: u64 = 0;
/// A bound above every real key; the first round takes the plain maximum.
const UNBOUNDED: u64 = u64::MAX;
/// The sign bit of an f32.
const SIGN: u32 = 0x8000_0000;
/// The bits of `-inf`, the score of a padding slot.
const NEG_INF_BITS: u32 = 0xff80_0000;

/// Orders `(score, index)` as one `u64`: larger key = higher score, then lower index.
///
/// The high word is the score mapped to an order-preserving unsigned value (negative floats
/// have all bits flipped, positive ones the sign bit set), with `-0.0` folded onto `+0.0`. The
/// low word is `!index`, so a lower index makes a larger key. The smallest real key (`-inf`
/// at index `u32::MAX - 1`) is above [`EMPTY`], which NaN maps to.
#[inline(always)]
fn sort_key(score: f32, index: u32) -> u64 {
    if score.is_nan() {
        return EMPTY;
    }
    let bits = if score == 0.0 { 0 } else { score.to_bits() };
    let ordered = if bits & SIGN != 0 { !bits } else { bits | SIGN };
    ((ordered as u64) << 32) | (!index) as u64
}

/// The maximum of `value` over the whole block, returned to every thread.
///
/// Every thread of the block must call it (it has two barriers). `scratch` holds [`WARPS`]
/// slots; every thread reads the warp partials in the same order, so all get the same value.
#[inline(always)]
fn block_max(value: u64, scratch: *mut u64) -> u64 {
    let mut best = value;
    let mut offset = 16u32;
    while offset > 0 {
        let other = warp::shuffle_xor_u64(best, offset);
        if other > best {
            best = other;
        }
        offset >>= 1;
    }
    let warp_index = thread::threadIdx_x() as usize / 32;
    if warp::lane_id() == 0 {
        // SAFETY: `warp_index < WARPS` because the block has `THREADS` threads.
        unsafe { scratch.add(warp_index).write(best) };
    }
    thread::sync_threads();

    let mut total = EMPTY;
    let mut w = 0;
    while w < WARPS {
        // SAFETY: every warp wrote its slot before the barrier above.
        let partial = unsafe { scratch.add(w).read() };
        if partial > total {
            total = partial;
        }
        w += 1;
    }
    // The slots are rewritten by the next reduction.
    thread::sync_threads();
    total
}

/// The best `(index, value)` of each row: one block per row of `d`, [`THREADS`] threads.
///
/// `index[row]` is the lowest index of the row's maximum; `value[row]` is that score as FP32.
/// `index` and `value` hold one slot per row.
#[inline(always)]
fn argmax<A: Act>(x: &[A], index: &mut DisjointSlice<u32>, value: &mut DisjointSlice<f32>, d: u32) {
    static mut WARP_BEST: SharedArray<u64, WARPS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to this block's shared array, touched only inside `block_max`.
    let warp_best = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WARP_BEST) };
    let row = thread::blockIdx_x() as usize;
    let tid = thread::threadIdx_x() as usize;
    let d = d as usize;
    let mut best = EMPTY;
    let mut i = tid;
    while i < d {
        let key = sort_key(x[row * d + i].load(), i as u32);
        if key > best {
            best = key;
        }
        i += THREADS;
    }
    let winner = block_max(best, warp_best);
    if tid == 0 && row < index.len() && row < value.len() {
        let (id, score) = if winner == EMPTY {
            (u32::MAX, f32::NEG_INFINITY)
        } else {
            let id = !(winner as u32);
            (id, x[row * d + id as usize].load())
        };
        // SAFETY: `row` is inside both outputs (checked above), and only thread 0 of this row's
        // block writes this row's slots.
        unsafe {
            *index.as_mut_ptr().add(row) = id;
            *value.as_mut_ptr().add(row) = score;
        }
    }
}

/// Arg-max over FP16 rows of `d`.
#[kernel]
pub fn norm_argmax_f16(
    x: &[u16],
    mut index: DisjointSlice<u32>,
    mut value: DisjointSlice<f32>,
    d: u32,
) {
    argmax(x, &mut index, &mut value, d);
}

/// Arg-max over FP32 rows of `d`.
#[kernel]
pub fn norm_argmax_f32(
    x: &[f32],
    mut index: DisjointSlice<u32>,
    mut value: DisjointSlice<f32>,
    d: u32,
) {
    argmax(x, &mut index, &mut value, d);
}

/// Pass 1: the `k` best keys of one chunk of one row.
///
/// Launch a grid of `(chunks, rows)` blocks of [`THREADS`] threads with
/// `chunks = ceil(n / CHUNK)`. `scores` is `[rows, n]`. Block `(c, r)` covers scores
/// `[c * CHUNK, min((c + 1) * CHUNK, n))` of row `r` and writes its keys, best first, to
/// `partial[(r * chunks + c) * k + j]` for `j < k`; a chunk with fewer than `k` selectable
/// scores writes [`EMPTY`] in the remaining slots. `partial` holds at least `rows * chunks * k`
/// keys and `k <= MAX_K`.
#[kernel]
pub fn norm_topk_chunks(
    scores: &[f32],
    n: u32,
    chunks: u32,
    k: u32,
    mut partial: DisjointSlice<u64>,
) {
    static mut KEYS: SharedArray<u64, CHUNK, 16> = SharedArray::UNINIT;
    static mut WARP_BEST: SharedArray<u64, WARPS> = SharedArray::UNINIT;
    // SAFETY: raw pointers to this block's shared arrays; `KEYS` is written once before the
    // first barrier and only read after it, `WARP_BEST` is touched only inside `block_max`.
    let keys = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
    let warp_best = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WARP_BEST) };

    let chunk = thread::blockIdx_x() as usize;
    let row = thread::blockIdx_y() as usize;
    let tid = thread::threadIdx_x() as usize;
    let n = n as usize;
    let start = chunk * CHUNK;
    let row_base = row * n;

    let mut i = tid;
    while i < CHUNK {
        let column = start + i;
        let key = if column < n {
            sort_key(scores[row_base + column], column as u32)
        } else {
            EMPTY
        };
        // SAFETY: `i < CHUNK`, and each slot is written by exactly one thread.
        unsafe { keys.add(i).write(key) };
        i += THREADS;
    }
    thread::sync_threads();

    let k = k as usize;
    let out_base = (row * chunks as usize + chunk) * k;
    let capacity = partial.len();
    let mut bound = UNBOUNDED;
    let mut rank = 0;
    while rank < k {
        let mut best = EMPTY;
        let mut i = tid;
        while i < CHUNK {
            // SAFETY: `i < CHUNK`; every slot was written before the barrier above.
            let key = unsafe { keys.add(i).read() };
            if key < bound && key > best {
                best = key;
            }
            i += THREADS;
        }
        let winner = block_max(best, warp_best);
        let slot = out_base + rank;
        if tid == 0 && slot < capacity {
            // SAFETY: `slot` is in bounds, and only thread 0 of this block writes this
            // block's `k` slots.
            unsafe { *partial.get_unchecked_mut(slot) = winner };
        }
        bound = winner;
        rank += 1;
    }
}

/// Pass 2: the final `k` of each row from its chunks' candidates.
///
/// Launch `rows` blocks of [`THREADS`] threads after [`norm_topk_chunks`] on the same stream, with
/// the same `n`, `chunks` and `k`. Writes, for row `r` and rank `j < k`,
/// `out[2 * (r * k + j)] = id` and `out[2 * (r * k + j) + 1] = score bits`: the score is
/// re-read from `scores`, so its bits are the input's. Padding is `(u32::MAX, -inf)`. `out`
/// holds at least `2 * rows * k` words, so the host reads the result with one copy.
#[kernel]
pub fn norm_topk_merge(
    scores: &[f32],
    n: u32,
    chunks: u32,
    k: u32,
    partial: &[u64],
    mut out: DisjointSlice<u32>,
) {
    static mut WARP_BEST: SharedArray<u64, WARPS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to this block's shared array, touched only inside `block_max`.
    let warp_best = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WARP_BEST) };

    let row = thread::blockIdx_x() as usize;
    let tid = thread::threadIdx_x() as usize;
    let n = n as usize;
    let k = k as usize;
    let candidates = chunks as usize * k;
    let base = row * candidates;
    let capacity = out.len();
    let mut bound = UNBOUNDED;
    let mut rank = 0;
    while rank < k {
        let mut best = EMPTY;
        let mut i = tid;
        while i < candidates {
            let key = partial[base + i];
            if key < bound && key > best {
                best = key;
            }
            i += THREADS;
        }
        let winner = block_max(best, warp_best);
        let slot = 2 * (row * k + rank);
        if tid == 0 && slot + 1 < capacity {
            let (id, bits) = if winner == EMPTY {
                (u32::MAX, NEG_INF_BITS)
            } else {
                let id = !(winner as u32);
                (id, scores[row * n + id as usize].to_bits())
            };
            // SAFETY: both slots are in bounds, and only thread 0 of this row's block writes
            // this row's `2 * k` words.
            unsafe {
                *out.get_unchecked_mut(slot) = id;
                *out.get_unchecked_mut(slot + 1) = bits;
            }
        }
        bound = winner;
        rank += 1;
    }
}
