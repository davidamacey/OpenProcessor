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
//! (`release/v0.8.0`, commit `748d2d78e`, Apache-2.0) for the key and `norm_argmax_{f16,f32}`, which
//! reduce the keys over a row in one block. [`norm_argmax_small_f32`] takes the maximum of the same keys
//! with one thread per row, the form of a narrow row (a detector's classes). Top-k is
//! [`norm_topk_select`] (plan 06 K2), which replaced the sibling's two passes of `k` block-wide maxima
//! each by an exact radix select over the ordered scores, with the ties broken by index in a counting
//! pass. No atomics: the builder's lint refuses the generic address a shared atomic reaches the
//! instruction with.

use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};

use crate::common::{Act, NO_INDEX};

/// Threads per block of every kernel here; the host launches exactly this many.
pub const THREADS: usize = super::ROW_THREADS;
const _: () = assert!(THREADS == BINS, "a thread zeroes and walks one bin");
/// Warps per block.
const WARPS: usize = THREADS / 32;
/// The largest `k` the host accepts: the selected keys of a row sit in one block's scratch.
pub const MAX_K: usize = 512;
/// The largest `n` the top-k takes: its per-tile counters are sized for it.
pub const MAX_N: usize = 65_536;
/// Bits of a radix digit: 256 counters, and 4 passes over a 32-bit ordered score.
const DIGIT_BITS: u32 = 8;
/// Counters of one pass.
const BINS: usize = 1 << DIGIT_BITS;
/// Passes over the 32-bit ordered score, most significant digit first.
const PASSES: u32 = 32 / DIGIT_BITS;
/// Scores a warp reads at once, and the tiles of a row: one warp-wide tile per warp per round.
const TILE: usize = 32;
/// Tiles a row of [`MAX_N`] scores makes.
const MAX_TILES: usize = MAX_N / TILE;

/// The key of a slot that holds no selectable score: NaN, past the row's end, or padding.
const EMPTY: u64 = 0;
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
            (NO_INDEX, f32::NEG_INFINITY)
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

/// Arg-max over FP32 rows of `d`, one thread per row: the form of a narrow row (a detector's classes, one
/// to a few hundred), where the block of [`THREADS`] threads per row of [`norm_argmax_f32`] leaves most
/// threads with nothing to read. The maximum of the same [`sort_key`]s under the same `>`, scanned in index
/// order, so the outputs are that entry's bit for bit: `index[row]` the lowest index of the row's maximum,
/// `value[row]` that score read again from `x`, and `(u32::MAX, -inf)` for a row with nothing selectable.
/// `index` and `value` hold one slot per row and a thread past the last row writes nothing. The maximum is
/// one `u64` held in a register, so the entry keeps no stack memory.
#[kernel]
pub fn norm_argmax_small_f32(
    x: &[f32],
    mut index: DisjointSlice<u32>,
    mut value: DisjointSlice<f32>,
    d: u32,
) {
    let row = thread::index_1d().get();
    if row >= index.len() || row >= value.len() {
        return;
    }
    let d = d as usize;
    let base = row * d;
    let mut best = EMPTY;
    let mut i = 0;
    while i < d {
        let key = sort_key(x[base + i], i as u32);
        if key > best {
            best = key;
        }
        i += 1;
    }
    let (id, score) = if best == EMPTY {
        (NO_INDEX, f32::NEG_INFINITY)
    } else {
        let id = !(best as u32);
        (id, x[base + id as usize])
    };
    // SAFETY: `row` is inside both outputs (checked above), and only this thread writes this row's slots.
    unsafe {
        *index.as_mut_ptr().add(row) = id;
        *value.as_mut_ptr().add(row) = score;
    }
}

/// The order-preserving unsigned value of a score (the high word of [`sort_key`]): larger is higher,
/// `-0.0` is `+0.0`, and a NaN is 0, below every real score.
#[inline(always)]
fn ordered(score: f32) -> u32 {
    if score.is_nan() {
        return 0;
    }
    let bits = if score == 0.0 { 0 } else { score.to_bits() };
    if bits & SIGN != 0 { !bits } else { bits | SIGN }
}

/// The `k` best scores of each row: one block per row of `n` scores, [`THREADS`] threads.
///
/// `scores` is `[rows, n]`, `1 <= n <= MAX_N`; `partial` is a scratch of at least `rows * k` keys (the
/// launcher sizes it with `TopkSizes`) holding each row's selected keys between the pass that writes
/// them and the pass that ranks them; `out` receives, for row `r` and rank `j < k`,
/// `out[2 * (r * k + j)]` = the index and `out[2 * (r * k + j) + 1]` = the score's bits, re-read from
/// `scores` so they are the input's own (`-0.0` keeps its sign). Ranks past the last selectable score
/// hold `(u32::MAX, -inf)`. `1 <= k <= MAX_K`; `out` holds `2 * rows * k` words.
///
/// Exact radix select (Alabi, Blanchard, Gordon and Steinbach, "Fast k-selection algorithms for
/// graphics processing units", ACM JEA 17, 2012), with no atomics (the builder's lint refuses a
/// shared atomic's generic address):
///
/// 1. [`PASSES`] passes find the `min(k, n)`-th largest ordered score `T` and `r`, how many of the
///    scores equal to `T` it needs (the lowest indices win a tie). Pass `p` counts, among the scores
///    whose higher digits equal the prefix found so far, how many have each value of digit `p`: a
///    warp reads 32 scores, `match.any` groups the lanes with the same digit and the lowest lane of
///    each group adds the group's size to its warp's histogram; the warps' histograms are summed and
///    thread 0 walks the bins down from 255 until the counts reach the remaining rank.
/// 2. A count pass over the same tiles records, per tile of 32 scores, how many are above `T` and how
///    many equal it. Thread 0 turns those into the slot where each tile starts writing and the number
///    of ties before it, so the tile takes ties while fewer than `r` came before it.
/// 3. A write pass puts each kept score's 64-bit key (ordered score, then the complement of the index)
///    at its slot of `partial`, a warp ranking its lanes with a vote.
/// 4. Every kept key's rank is the number of kept keys above it; the key goes to that rank's pair.
#[kernel]
pub fn norm_topk_select(
    scores: &[f32],
    n: u32,
    k: u32,
    mut partial: DisjointSlice<u64>,
    mut out: DisjointSlice<u32>,
) {
    static mut WARP_HIST: SharedArray<u32, { WARPS * BINS }> = SharedArray::UNINIT;
    static mut TOTAL: SharedArray<u32, BINS> = SharedArray::UNINIT;
    static mut STATE: SharedArray<u32, 3> = SharedArray::UNINIT;
    static mut ABOVE: SharedArray<u32, { MAX_TILES }> = SharedArray::UNINIT;
    static mut EQUAL: SharedArray<u32, { MAX_TILES }> = SharedArray::UNINIT;
    // SAFETY: raw pointers to this block's shared arrays. Every cell is written by the thread that
    // owns it or by thread 0 between two barriers, and read after the second one.
    let (hist, total, state, above, equal) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut WARP_HIST),
            SharedArray::as_raw_mut_ptr(&raw mut TOTAL),
            SharedArray::as_raw_mut_ptr(&raw mut STATE),
            SharedArray::as_raw_mut_ptr(&raw mut ABOVE),
            SharedArray::as_raw_mut_ptr(&raw mut EQUAL),
        )
    };
    let row = thread::blockIdx_x() as usize;
    let tid = thread::threadIdx_x() as usize;
    let (warp_index, lane) = (tid / 32, warp::lane_id());
    let (n, k) = (n as usize, k as usize);
    let base = row * n;
    let wanted = if k < n { k } else { n };
    let rounds = n.div_ceil(THREADS);

    // SAFETY (every shared access below): the indices are below the arrays' lengths (`tid` and `bin`
    // below `BINS`, tiles below `rounds * WARPS <= MAX_TILES` because `n <= MAX_N`).
    unsafe {
        if tid == 0 {
            state.write(0);
            state.add(1).write(wanted as u32);
        }
        let mut pass = 0;
        while pass < PASSES {
            let shift = 32 - DIGIT_BITS * (pass + 1);
            let mut j = 0;
            while j < WARPS {
                hist.add(tid + j * BINS).write(0);
                j += 1;
            }
            thread::sync_threads();
            let prefix = state.read();
            let mut round = 0;
            while round < rounds {
                let i = round * THREADS + warp_index * TILE + lane as usize;
                let value = if i < n { ordered(scores[base + i]) } else { 0 };
                let wanted_here = i < n
                    && (pass == 0 || ((u64::from(value ^ prefix)) >> (shift + DIGIT_BITS)) == 0);
                let digit = (value >> shift) & (BINS as u32 - 1);
                let group =
                    warp::match_any_sync(u32::MAX, if wanted_here { digit } else { u32::MAX });
                if wanted_here && group.trailing_zeros() == lane {
                    let cell = hist.add(warp_index * BINS + digit as usize);
                    cell.write(cell.read() + group.count_ones());
                }
                round += 1;
            }
            thread::sync_threads();
            let mut sum = 0u32;
            let mut j = 0;
            while j < WARPS {
                sum += hist.add(j * BINS + tid).read();
                j += 1;
            }
            total.add(tid).write(sum);
            thread::sync_threads();
            if tid == 0 {
                let remaining = state.add(1).read();
                let mut bin = BINS - 1;
                let mut at_least = 0u32;
                loop {
                    let here = total.add(bin).read();
                    if bin == 0 || at_least + here >= remaining {
                        break;
                    }
                    at_least += here;
                    bin -= 1;
                }
                state.write(prefix | ((bin as u32) << shift));
                state.add(1).write(remaining - at_least);
            }
            thread::sync_threads();
            pass += 1;
        }

        // `threshold` is the `wanted`-th largest ordered score; `take` how many scores equal to it
        // are wanted (none when the threshold is a NaN's 0: every real score is then kept).
        let threshold = state.read();
        let take = if threshold == 0 {
            0
        } else {
            state.add(1).read()
        };
        let mut round = 0;
        while round < rounds {
            let i = round * THREADS + warp_index * TILE + lane as usize;
            let value = if i < n { ordered(scores[base + i]) } else { 0 };
            let live = i < n;
            let higher = warp::ballot(live && value > threshold && value > 0).count_ones();
            let ties = warp::ballot(live && value == threshold && value > 0).count_ones();
            if lane == 0 {
                above.add(round * WARPS + warp_index).write(higher);
                equal.add(round * WARPS + warp_index).write(ties);
            }
            round += 1;
        }
        thread::sync_threads();
        let tiles = rounds * WARPS;
        if tid == 0 {
            let (mut slot, mut ties_before) = (0u32, 0u32);
            let mut t = 0;
            while t < tiles {
                let (higher, ties) = (above.add(t).read(), equal.add(t).read());
                let takes = if take > ties_before {
                    let wanted_ties = take - ties_before;
                    if wanted_ties < ties {
                        wanted_ties
                    } else {
                        ties
                    }
                } else {
                    0
                };
                above.add(t).write(slot);
                equal.add(t).write(ties_before);
                slot += higher + takes;
                ties_before += ties;
                t += 1;
            }
            state.add(2).write(slot);
        }
        thread::sync_threads();
    }

    let keys = partial.as_mut_ptr();
    let staged = row * k;
    // SAFETY: `above` and `equal` now hold each tile's first slot and the ties before it.
    let (threshold, take) = unsafe { (state.read(), state.add(1).read()) };
    let take = if threshold == 0 { 0 } else { take };
    let mut round = 0;
    while round < rounds {
        let i = round * THREADS + warp_index * TILE + lane as usize;
        let live = i < n;
        let value = if live { ordered(scores[base + i]) } else { 0 };
        let is_above = live && value > threshold && value > 0;
        let is_tie = live && value == threshold && value > 0;
        let ties = warp::ballot(is_tie);
        // SAFETY: the tile index is below `rounds * WARPS`, written before the barrier above.
        let (first_slot, ties_before) = unsafe {
            (
                above.add(round * WARPS + warp_index).read(),
                equal.add(round * WARPS + warp_index).read(),
            )
        };
        let tie_rank = ties_before + (ties & warp::lanemask_lt()).count_ones();
        let keep = is_above || (is_tie && tie_rank < take);
        let kept = warp::ballot(keep);
        if keep {
            let slot = first_slot as usize + (kept & warp::lanemask_lt()).count_ones() as usize;
            let key = (u64::from(value) << 32) | u64::from(!(i as u32));
            if slot < k && staged + slot < partial.len() {
                // SAFETY: `staged + slot < partial.len()`; the slot is this lane's alone.
                unsafe { keys.add(staged + slot).write(key) };
            }
        }
        round += 1;
    }
    thread::sync_threads();

    // SAFETY: thread 0 wrote the kept count before the barrier that precedes the write pass.
    let count = unsafe { state.add(2).read() } as usize;
    let count = if count < k { count } else { k };
    let capacity = out.len();
    let mut j = tid;
    while j < count {
        // SAFETY: every slot below `count` was written before the barrier above and is in bounds.
        let key = unsafe { keys.add(staged + j).read() };
        let mut above_it = 0usize;
        let mut other = 0;
        while other < count {
            // SAFETY: as above.
            if unsafe { keys.add(staged + other).read() } > key {
                above_it += 1;
            }
            other += 1;
        }
        let id = !(key as u32);
        let slot = 2 * (row * k + above_it);
        if slot + 1 < capacity {
            // SAFETY: both words are in bounds; ranks are a permutation of `0..count`, so no other
            // thread writes this pair.
            unsafe {
                *out.get_unchecked_mut(slot) = id;
                *out.get_unchecked_mut(slot + 1) = scores[base + id as usize].to_bits();
            }
        }
        j += THREADS;
    }
    let mut rank = count + tid;
    while rank < k {
        let slot = 2 * (row * k + rank);
        if slot + 1 < capacity {
            // SAFETY: both words are in bounds and this thread owns the rank.
            unsafe {
                *out.get_unchecked_mut(slot) = NO_INDEX;
                *out.get_unchecked_mut(slot + 1) = NEG_INF_BITS;
            }
        }
        rank += THREADS;
    }
}
