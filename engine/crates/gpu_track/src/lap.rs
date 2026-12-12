//! The linear assignment of the `ByteTrack` and `BoT-SORT` modes: an optimal matching of tracks to
//! detections under a cost limit.
//!
//! `ByteTrack` (Zhang et al., ECCV 2022; `yolox/tracker/matching.py` `linear_assignment`) solves
//! `1 - IoU` costs with `lap.lapjv(cost, extend_cost=True, cost_limit=thresh)` and keeps the pairs the
//! solver assigns. This module does the same with `pathfinding`'s Kuhn-Munkres solver
//! (`pathfinding::kuhn_munkres::kuhn_munkres_min`, version 4.17.0, Apache-2.0 OR MIT) instead of a
//! hand-written one. Why that crate and not `lapjv` 0.3.0: both are permissively licensed, but the
//! `lapjv` crate pulls in `ndarray` (and its numeric stack) for a square `f64` matrix this module would
//! have to pad itself, and `pathfinding` adds two small crates and takes a rectangular matrix whose rows
//! do not outnumber its columns, which the padding below arranges.
//!
//! The solver takes integer weights, so a cost is scaled by [`SCALE`] and rounded; costs here are
//! distances in `[0, 1]`, for which a millionth is far below the noise of a box.
//!
//! **The limit.** A pair is valid when its cost is finite and at most `limit`. Every row also has a
//! private "unmatched" column that costs a hair more than `limit`, so the minimum-cost matching takes a
//! pair exactly when it lowers the total against leaving the row alone, and a valid pair is always
//! preferred to leaving the row unmatched at equal cost. The objective is the sum of the matched
//! costs plus `limit + 1e-6` for every unmatched row; `lapjv` with `extend_cost` charges `limit / 2`
//! for each unmatched row and each unmatched column, which differs by a constant for a fixed matrix.

use pathfinding::kuhn_munkres::kuhn_munkres_min;
use pathfinding::matrix::{Matrix, MatrixFormatError};

use crate::assoc::Matching;

/// Costs are multiplied by this and rounded to an integer for the solver.
pub const SCALE: f64 = 1_000_000.0;

/// The largest limit accepted: with it, the sum over any realistic number of rows stays far inside `i64`.
pub const MAX_LIMIT: f32 = 1000.0;

/// Why an assignment was refused.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LapError {
    /// The limit is not a finite number in `[0, MAX_LIMIT]`.
    #[error("limit {0} is not a finite number in [0, 1000]")]
    Limit(f32),
    /// A cost is negative: costs are distances, so this is a caller's bug.
    #[error("cost {cost} at row {row}, column {col} is negative")]
    Negative {
        /// The row of the pair.
        row: usize,
        /// The column of the pair.
        col: usize,
        /// The cost received.
        cost: f32,
    },
    /// The solver's matrix could not be built; the layout is fixed here, so this is a defect.
    #[error("the solver's cost matrix is malformed: {0}")]
    Matrix(#[from] MatrixFormatError),
}

/// Matches `rows` to `cols` at the lowest total cost, leaving a row or column unmatched when every
/// pair it could take costs more than `limit`. `cost(row, col)` is `None` for a pair that must not
/// match; a `NaN` or infinite cost counts as `None`.
///
/// The matching's pairs are in row order; unmatched rows and columns ascend.
///
/// # Errors
/// [`LapError::Limit`] for a limit outside `[0, MAX_LIMIT]`, [`LapError::Negative`] for a negative
/// cost.
pub fn assign(
    rows: usize,
    cols: usize,
    limit: f32,
    cost: impl Fn(usize, usize) -> Option<f32>,
) -> Result<Matching, LapError> {
    if !limit.is_finite() || !(0.0..=MAX_LIMIT).contains(&limit) {
        return Err(LapError::Limit(limit));
    }
    if rows == 0 || cols == 0 {
        return Ok(Matching {
            pairs: Vec::new(),
            unmatched_rows: (0..rows).collect(),
            unmatched_cols: (0..cols).collect(),
        });
    }
    let limit_scaled = scale(limit);
    let unmatched = limit_scaled + 1;
    let mut weights = Vec::with_capacity(rows * (cols + rows));
    for row in 0..rows {
        for col in 0..cols {
            weights.push(match cost(row, col).filter(|c| c.is_finite()) {
                Some(c) if c < 0.0 => return Err(LapError::Negative { row, col, cost: c }),
                Some(c) if scale(c) <= limit_scaled => scale(c),
                _ => unmatched,
            });
        }
        weights.extend(std::iter::repeat_n(unmatched, rows));
    }
    // One private dummy column per row, so the matrix has at least as many columns as rows.
    let matrix = Matrix::from_vec(rows, cols + rows, weights)?;
    let (_, assigned) = kuhn_munkres_min(&matrix);
    let mut pairs = Vec::new();
    let mut col_taken = vec![false; cols];
    let mut row_taken = vec![false; rows];
    for (row, &col) in assigned.iter().enumerate() {
        if col < cols && matrix[(row, col)] <= limit_scaled {
            pairs.push((row, col));
            row_taken[row] = true;
            col_taken[col] = true;
        }
    }
    let free = |taken: &[bool]| (0..taken.len()).filter(|&i| !taken[i]).collect();
    Ok(Matching {
        pairs,
        unmatched_rows: free(&row_taken),
        unmatched_cols: free(&col_taken),
    })
}

fn scale(cost: f32) -> i64 {
    (f64::from(cost) * SCALE).round() as i64
}
