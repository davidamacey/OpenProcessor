//! Oracles of the arg-max and top-k kernels.
//!
//! Per row: the best score(s), ordered by score descending and ties by the lower index. A NaN is
//! never selected; `-0.0` and `+0.0` tie. The score returned is the input's own value, so the
//! kernel's bits compare directly.

use std::cmp::Ordering;

/// The `(index, score)` that a row with nothing selectable (empty, all NaN) answers, and the
/// padding of a top-k row shorter than `k`.
pub const NONE: (u32, f32) = (u32::MAX, f32::NEG_INFINITY);

/// The selectable entries of one row, best first.
fn ranked(row: &[f32]) -> Vec<(u32, f32)> {
    let mut entries: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .filter(|(_, score)| !score.is_nan())
        .map(|(i, score)| (i as u32, *score))
        .collect();
    entries.sort_by(|(ai, a), (bi, b)| match b.partial_cmp(a) {
        Some(Ordering::Equal) | None => ai.cmp(bi),
        Some(other) => other,
    });
    entries
}

/// The best `(index, score)` of each row of `d` scores.
///
/// # Panics
///
/// When `d` is zero or `x` is not whole rows.
pub fn argmax(x: &[f32], d: usize) -> Vec<(u32, f32)> {
    topk(x, d, 1)
}

/// The `k` best `(index, score)` of each row of `d` scores, best first, `k` entries per row,
/// padded with [`NONE`].
///
/// # Panics
///
/// When `d` is zero or `x` is not whole rows.
pub fn topk(x: &[f32], d: usize, k: usize) -> Vec<(u32, f32)> {
    assert!(d > 0 && x.len().is_multiple_of(d), "select shape");
    let mut out = Vec::with_capacity(x.len() / d * k);
    for row in x.chunks(d) {
        let mut best = ranked(row);
        best.resize(k, NONE);
        out.extend(best.into_iter().take(k));
    }
    out
}

/// The order-preserving unsigned value of a score (`norm::select::ordered`): larger is higher, `-0.0`
/// is `+0.0`, and a NaN is 0, below every real score.
#[must_use]
pub fn ordered(score: f32) -> u32 {
    if score.is_nan() {
        return 0;
    }
    let bits = if score == 0.0 { 0 } else { score.to_bits() };
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// The best `(index, score)` of each row of `d` scores as `norm_argmax_small_f32` computes it: one scan
/// in index order keeping the largest key (the ordered score, then the complement of the index; a NaN
/// has none), and the score read again from the row, so it is the input's own bits.
///
/// # Panics
///
/// When `d` is zero or `x` is not whole rows.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn argmax_small(x: &[f32], d: usize) -> Vec<(u32, f32)> {
    assert!(d > 0 && x.len().is_multiple_of(d), "select shape");
    x.chunks(d)
        .map(|row| {
            let mut best = 0u64;
            for (i, score) in row.iter().enumerate() {
                if !score.is_nan() {
                    best = best.max((u64::from(ordered(*score)) << 32) | u64::from(!(i as u32)));
                }
            }
            if best == 0 {
                NONE
            } else {
                let id = !(best as u32);
                (id, row[id as usize])
            }
        })
        .collect()
}

/// The `rank`-th largest of `values` (1 is the largest) by the kernel's radix select, and how many of
/// the values equal to it the rank needs: four passes of a 256-bin histogram over the values whose
/// higher digits equal the prefix found so far, the digit taken where the counts from the top bin
/// reach the remaining rank. Returns `(threshold, ties wanted)`.
///
/// # Panics
///
/// When `rank` is zero or above `values.len()`.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn kth_ordered(values: &[u32], rank: usize) -> (u32, usize) {
    assert!((1..=values.len()).contains(&rank), "rank in range");
    let (mut prefix, mut remaining) = (0u32, rank);
    for pass in 0..4u32 {
        let shift = 24 - 8 * pass;
        let mut bins = [0usize; 256];
        for value in values {
            if pass == 0 || u64::from(value ^ prefix) >> (shift + 8) == 0 {
                bins[((value >> shift) & 255) as usize] += 1;
            }
        }
        let (mut bin, mut at_least) = (255usize, 0usize);
        while bin > 0 && at_least + bins[bin] < remaining {
            at_least += bins[bin];
            bin -= 1;
        }
        prefix |= (bin as u32) << shift;
        remaining -= at_least;
    }
    (prefix, remaining)
}

/// The top `k` of every row of `d` scores as `norm_topk_select` computes them: the threshold and the
/// ties wanted from [`kth_ordered`] over the ordered scores; the scores above the threshold (and above
/// a NaN's 0) are kept, and so are the first `ties wanted` equal to it in index order; each kept key's
/// rank is the number of kept keys above it (the ordered score, then the lower index), and the ranks
/// past the last kept key are padded with [`NONE`]. The score of an entry is the input's own value.
///
/// # Panics
///
/// As [`topk`].
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn topk_radix(x: &[f32], d: usize, k: usize) -> Vec<(u32, f32)> {
    assert!(d > 0 && x.len().is_multiple_of(d), "select shape");
    let mut out = Vec::with_capacity(x.len() / d * k);
    for row in x.chunks(d) {
        let values: Vec<u32> = row.iter().map(|score| ordered(*score)).collect();
        let (threshold, ties_wanted) = kth_ordered(&values, k.min(d));
        // A threshold of 0 is a NaN's: fewer real scores than wanted, all of them kept.
        let take = if threshold == 0 { 0 } else { ties_wanted };
        let mut ties = 0;
        let mut kept: Vec<u64> = Vec::new();
        for (i, value) in values.iter().enumerate() {
            let keep = *value > threshold && *value > 0 || {
                let tie = *value == threshold && *value > 0;
                ties += usize::from(tie);
                tie && ties <= take
            };
            if keep {
                kept.push((u64::from(*value) << 32) | u64::from(!(i as u32)));
            }
        }
        let mut ranked = vec![NONE; k];
        for key in &kept {
            let rank = kept.iter().filter(|other| *other > key).count();
            if rank < k {
                let id = !(*key as u32);
                ranked[rank] = (id, row[id as usize]);
            }
        }
        out.extend(ranked);
    }
    out
}

/// The indexes of the rows of `src` (rows of `width` floats) whose `key` column is at or above
/// `floor`, in row order. A NaN is not at or above anything. The oracle of `norm_rows_above_f32`,
/// which writes the same rows in no fixed order.
///
/// # Panics
///
/// When `width` is zero, `key` is not inside a row or `src` is not whole rows.
#[must_use]
pub fn rows_above(src: &[f32], width: usize, key: usize, floor: f32) -> Vec<usize> {
    assert!(key < width && src.len().is_multiple_of(width));
    src.chunks_exact(width)
        .enumerate()
        .filter(|(_, row)| row[key] >= floor)
        .map(|(i, _)| i)
        .collect()
}
