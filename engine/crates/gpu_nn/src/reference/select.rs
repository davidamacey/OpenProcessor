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
