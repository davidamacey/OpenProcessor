//! The assignment adapter over `pathfinding`'s Kuhn-Munkres solver: optimal where the greedy matcher
//! is not, a cost limit as `ByteTrack`'s `linear_assignment` has it, rectangular and degenerate inputs.

use gpu_track::lap::{LapError, assign};

fn matrix(rows: &[&[Option<f32>]]) -> impl Fn(usize, usize) -> Option<f32> {
    let data: Vec<Vec<Option<f32>>> = rows.iter().map(|r| r.to_vec()).collect();
    move |r, c| data[r][c]
}

fn some(values: &[f32]) -> Vec<Option<f32>> {
    values.iter().map(|v| Some(*v)).collect()
}

#[test]
fn the_assignment_is_optimal_where_a_greedy_pass_is_not() {
    // Greedy takes the cheapest pair (0.1) and is left with 0.9; the optimum is 0.2 + 0.15.
    let m = [some(&[0.1, 0.2]), some(&[0.15, 0.9])];
    let rows: Vec<&[Option<f32>]> = m.iter().map(Vec::as_slice).collect();
    let result = assign(2, 2, 1.0, matrix(&rows)).unwrap();
    assert_eq!(result.pairs, [(0, 1), (1, 0)]);
    assert!(result.unmatched_rows.is_empty() && result.unmatched_cols.is_empty());
}

#[test]
fn pairs_over_the_limit_are_left_unmatched() {
    let m = [some(&[0.3, 0.9]), some(&[0.95, 0.85])];
    let rows: Vec<&[Option<f32>]> = m.iter().map(Vec::as_slice).collect();
    let result = assign(2, 2, 0.8, matrix(&rows)).unwrap();
    assert_eq!(result.pairs, [(0, 0)]);
    assert_eq!(result.unmatched_rows, [1]);
    assert_eq!(result.unmatched_cols, [1]);
}

#[test]
fn two_pairs_inside_the_limit_beat_one_cheaper_pair() {
    // Taking (0, 0) at 0.5 would leave row 1 with nothing it may match.
    let m = [some(&[0.5, 0.6]), vec![Some(0.55), None]];
    let rows: Vec<&[Option<f32>]> = m.iter().map(Vec::as_slice).collect();
    let result = assign(2, 2, 0.8, matrix(&rows)).unwrap();
    assert_eq!(result.pairs, [(0, 1), (1, 0)]);
}

#[test]
fn a_pair_at_exactly_the_limit_is_kept() {
    let m = [some(&[0.8])];
    let rows: Vec<&[Option<f32>]> = m.iter().map(Vec::as_slice).collect();
    assert_eq!(assign(1, 1, 0.8, matrix(&rows)).unwrap().pairs, [(0, 0)]);
}

#[test]
fn more_rows_than_columns_and_the_reverse() {
    let tall = [some(&[0.2, 0.9]), some(&[0.9, 0.1]), some(&[0.3, 0.3])];
    let rows: Vec<&[Option<f32>]> = tall.iter().map(Vec::as_slice).collect();
    let result = assign(3, 2, 0.8, matrix(&rows)).unwrap();
    assert_eq!(result.pairs, [(0, 0), (1, 1)]);
    assert_eq!(result.unmatched_rows, [2]);
    let wide = [some(&[0.9, 0.2, 0.7]), some(&[0.1, 0.9, 0.7])];
    let rows: Vec<&[Option<f32>]> = wide.iter().map(Vec::as_slice).collect();
    let result = assign(2, 3, 0.8, matrix(&rows)).unwrap();
    assert_eq!(result.pairs, [(0, 1), (1, 0)]);
    assert_eq!(result.unmatched_cols, [2]);
}

#[test]
fn a_forbidden_or_non_finite_pair_is_never_assigned() {
    let m = [
        vec![None, Some(f32::NAN)],
        vec![Some(f32::INFINITY), Some(0.1)],
    ];
    let rows: Vec<&[Option<f32>]> = m.iter().map(Vec::as_slice).collect();
    let result = assign(2, 2, 0.8, matrix(&rows)).unwrap();
    assert_eq!(result.pairs, [(1, 1)]);
    assert_eq!(result.unmatched_rows, [0]);
    assert_eq!(result.unmatched_cols, [0]);
}

#[test]
fn an_empty_side_gives_an_empty_matching() {
    let result = assign(0, 3, 0.8, |_, _| Some(0.1)).unwrap();
    assert!(result.pairs.is_empty() && result.unmatched_cols == [0, 1, 2]);
    let result = assign(2, 0, 0.8, |_, _| Some(0.1)).unwrap();
    assert!(result.pairs.is_empty() && result.unmatched_rows == [0, 1]);
}

#[test]
fn a_bad_limit_and_a_negative_cost_are_refused() {
    for limit in [f32::NAN, f32::INFINITY, -0.1, 1000.5] {
        assert!(matches!(
            assign(1, 1, limit, |_, _| Some(0.1)),
            Err(LapError::Limit(_))
        ));
    }
    assert!(matches!(
        assign(1, 1, 0.8, |_, _| Some(-0.2)),
        Err(LapError::Negative { row: 0, col: 0, .. })
    ));
}

/// The objective the adapter minimises: the matched costs plus the limit for every unmatched row.
fn objective(cost: &[Vec<Option<f32>>], limit: f32, pairs: &[(usize, usize)], rows: usize) -> f64 {
    let matched: f64 = pairs
        .iter()
        .map(|&(r, c)| f64::from(cost[r][c].expect("a matched pair has a cost")))
        .sum();
    matched + f64::from(limit) * (rows - pairs.len()) as f64
}

fn best(cost: &[Vec<Option<f32>>], limit: f32, row: usize, taken: &mut Vec<bool>) -> f64 {
    if row == cost.len() {
        return 0.0;
    }
    let mut value = f64::from(limit) + best(cost, limit, row + 1, taken);
    for col in 0..taken.len() {
        if let Some(c) = cost[row][col].filter(|c| *c <= limit)
            && !taken[col]
        {
            taken[col] = true;
            value = value.min(f64::from(c) + best(cost, limit, row + 1, taken));
            taken[col] = false;
        }
    }
    value
}

#[test]
fn it_matches_an_exhaustive_search_on_small_random_matrices() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    for case in 0..200 {
        let (rows, cols) = (1 + case % 5, 1 + (case / 5) % 5);
        let cost: Vec<Vec<Option<f32>>> = (0..rows)
            .map(|_| {
                (0..cols)
                    .map(|_| {
                        let v = next();
                        (v > 0.15).then_some(v * 1.2)
                    })
                    .collect()
            })
            .collect();
        let limit = 0.9;
        let result = assign(rows, cols, limit, |r, c| cost[r][c]).unwrap();
        let ours = objective(&cost, limit, &result.pairs, rows);
        let optimum = best(&cost, limit, 0, &mut vec![false; cols]);
        assert!(
            (ours - optimum).abs() < 1e-4,
            "case {case}: {ours} against the optimum {optimum}"
        );
    }
}
