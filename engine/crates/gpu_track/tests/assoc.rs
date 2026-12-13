//! `IoU`, size similarity, the weighted pair score and the greedy matcher, against hand-worked cases.

use gpu_track::BBox;
use gpu_track::assoc::{Candidate, ScoreRule, greedy_match, iou, match_boxes, size_similarity};

const A: BBox = BBox::new(0.0, 0.0, 10.0, 10.0);

fn near(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

#[test]
fn iou_of_identical_half_overlapping_and_disjoint_boxes() {
    near(iou(&A, &A), 1.0);
    // Intersection 5 x 10 = 50, union 100 + 100 - 50 = 150.
    near(iou(&A, &BBox::new(5.0, 0.0, 10.0, 10.0)), 1.0 / 3.0);
    near(iou(&A, &BBox::new(20.0, 0.0, 10.0, 10.0)), 0.0);
    // Touching edges share no area.
    near(iou(&A, &BBox::new(10.0, 0.0, 10.0, 10.0)), 0.0);
    near(iou(&A, &BBox::new(0.0, 0.0, 0.0, 10.0)), 0.0);
}

#[test]
fn size_similarity_is_the_smaller_area_over_the_larger() {
    near(
        size_similarity(&A, &BBox::new(50.0, 50.0, 20.0, 20.0)),
        0.25,
    );
    near(size_similarity(&BBox::new(0.0, 0.0, 20.0, 20.0), &A), 0.25);
    near(size_similarity(&A, &A), 1.0);
    near(size_similarity(&A, &BBox::new(0.0, 0.0, 0.0, 0.0)), 0.0);
}

fn rule() -> ScoreRule {
    ScoreRule {
        weight_iou: 0.5,
        weight_size: 0.5,
        min_iou: 0.2,
        min_size: 0.3,
        min_overall: 0.6,
        weight_visual: 0.0,
        min_visual: 0.0,
        weight_reid: 0.0,
        min_reid: 0.0,
    }
}

#[test]
fn the_score_is_the_weighted_sum_of_the_valid_terms() {
    // iou 1/3, size similarity 1: 0.5 / 3 + 0.5.
    let b = BBox::new(5.0, 0.0, 10.0, 10.0);
    near(rule().score(&A, &b).unwrap(), 0.5 / 3.0 + 0.5);
}

#[test]
fn a_pair_under_any_threshold_has_no_score() {
    let b = BBox::new(5.0, 0.0, 10.0, 10.0);
    assert!(
        ScoreRule {
            min_overall: 0.7,
            ..rule()
        }
        .score(&A, &b)
        .is_none()
    );
    assert!(
        ScoreRule {
            min_iou: 0.4,
            ..rule()
        }
        .score(&A, &b)
        .is_none()
    );
    // Size similarity 0.25 is under 0.3.
    assert!(rule().score(&A, &BBox::new(0.0, 0.0, 20.0, 20.0)).is_none());
}

#[test]
fn boxes_that_do_not_overlap_never_match_even_at_zero_thresholds() {
    let open = ScoreRule::iou_only(0.0);
    assert!(open.score(&A, &BBox::new(30.0, 30.0, 10.0, 10.0)).is_none());
    near(open.score(&A, &A).unwrap(), 1.0);
}

fn c(row: usize, col: usize, score: f32) -> Candidate {
    Candidate { row, col, score }
}

#[test]
fn greedy_takes_the_best_pair_first_even_when_another_pairing_scores_more() {
    // Optimal assignment would be (0,1) + (1,0) = 1.65; greedy takes 0.9 first, then is left with 0.1.
    let m = greedy_match(
        vec![c(0, 0, 0.9), c(0, 1, 0.8), c(1, 0, 0.85), c(1, 1, 0.1)],
        2,
        2,
    );
    assert_eq!(m.pairs, vec![(0, 0), (1, 1)]);
    assert!(m.unmatched_rows.is_empty() && m.unmatched_cols.is_empty());
}

#[test]
fn greedy_lists_the_leftovers_ascending_and_breaks_ties_by_index() {
    let m = greedy_match(vec![c(2, 1, 0.5), c(0, 1, 0.5), c(1, 3, 0.2)], 4, 4);
    assert_eq!(m.pairs, vec![(0, 1), (1, 3)]);
    assert_eq!(m.unmatched_rows, vec![2, 3]);
    assert_eq!(m.unmatched_cols, vec![0, 2]);
}

#[test]
fn greedy_ignores_non_finite_scores_and_handles_empty_sides() {
    let m = greedy_match(vec![c(0, 0, f32::NAN)], 1, 1);
    assert!(m.pairs.is_empty());
    assert_eq!(m.unmatched_rows, vec![0]);
    let none = greedy_match(Vec::new(), 0, 3);
    assert_eq!(none.unmatched_cols, vec![0, 1, 2]);
}

#[test]
fn match_boxes_scores_every_pair_and_honours_the_allowed_test() {
    let rows = [A, BBox::new(100.0, 100.0, 10.0, 10.0)];
    let cols = [
        BBox::new(101.0, 100.0, 10.0, 10.0),
        BBox::new(1.0, 0.0, 10.0, 10.0),
    ];
    let m = match_boxes(&ScoreRule::iou_only(0.3), &rows, &cols, |_, _| true);
    assert_eq!(m.pairs.len(), 2);
    assert!(m.pairs.contains(&(0, 1)) && m.pairs.contains(&(1, 0)));
    // Refusing (0, 1) (a class mismatch) leaves row 0 and column 1 free.
    let m = match_boxes(&ScoreRule::iou_only(0.3), &rows, &cols, |r, c| {
        (r, c) != (0, 1)
    });
    assert_eq!(m.pairs, vec![(1, 0)]);
    assert_eq!(m.unmatched_rows, vec![0]);
    assert_eq!(m.unmatched_cols, vec![1]);
}

#[test]
fn a_visual_similarity_is_a_floor_and_a_weighted_term_and_its_absence_is_no_term() {
    let b = BBox::new(5.0, 0.0, 10.0, 10.0);
    let visual = ScoreRule {
        weight_visual: 0.4,
        min_visual: 0.5,
        ..rule()
    };
    // Without a similarity the visual weight and floor do not apply.
    near(visual.score_with(&A, &b, None).unwrap(), 0.5 / 3.0 + 0.5);
    near(visual.score(&A, &b).unwrap(), 0.5 / 3.0 + 0.5);
    // With one it adds weight * similarity.
    near(
        visual.score_with(&A, &b, Some(0.8)).unwrap(),
        0.5 / 3.0 + 0.5 + 0.4 * 0.8,
    );
    // Under the floor the pair is refused whatever the rest scores.
    assert!(visual.score_with(&A, &b, Some(0.4)).is_none());
    // The visual term can lift a pair over the overall floor that overlap and size miss.
    let strict = ScoreRule {
        min_overall: 0.9,
        ..visual
    };
    assert!(strict.score_with(&A, &b, None).is_none());
    assert!(strict.score_with(&A, &b, Some(1.0)).is_some());
}

#[test]
fn match_boxes_visual_passes_each_pairs_similarity_to_the_score() {
    let rows = [A];
    let cols = [
        BBox::new(2.0, 0.0, 10.0, 10.0),
        BBox::new(3.0, 0.0, 10.0, 10.0),
    ];
    let rule = ScoreRule {
        weight_iou: 0.5,
        weight_size: 0.0,
        min_iou: 0.0,
        min_size: 0.0,
        min_overall: 0.0,
        weight_visual: 1.0,
        min_visual: 0.0,
        weight_reid: 0.0,
        min_reid: 0.0,
    };
    // Column 0 overlaps more, column 1 is the visually better pair.
    let m = gpu_track::assoc::match_boxes_visual(
        &rule,
        &rows,
        &cols,
        |_, _| true,
        |_, c| Some(if c == 1 { 0.9 } else { 0.1 }),
    );
    assert_eq!(m.pairs, vec![(0, 1)]);
}

#[test]
fn an_appearance_similarity_is_a_floor_and_a_weighted_term_and_its_absence_is_no_term() {
    let b = BBox::new(5.0, 0.0, 10.0, 10.0);
    let reid = ScoreRule {
        weight_reid: 0.4,
        min_reid: 0.5,
        ..rule()
    };
    // Without a similarity the weight and the floor do not apply, and score_with is the same call.
    near(
        reid.score_with_reid(&A, &b, None, None).unwrap(),
        0.5 / 3.0 + 0.5,
    );
    near(reid.score_with(&A, &b, None).unwrap(), 0.5 / 3.0 + 0.5);
    // With one it adds weight * similarity.
    near(
        reid.score_with_reid(&A, &b, None, Some(0.8)).unwrap(),
        0.5 / 3.0 + 0.5 + 0.4 * 0.8,
    );
    // Under the floor the pair is refused whatever the rest scores.
    assert!(reid.score_with_reid(&A, &b, None, Some(0.4)).is_none());
    // The term can lift a pair over the overall floor that overlap and size miss.
    let strict = ScoreRule {
        min_overall: 0.9,
        ..reid
    };
    assert!(strict.score_with_reid(&A, &b, None, None).is_none());
    assert!(strict.score_with_reid(&A, &b, None, Some(1.0)).is_some());
    // Both extra terms add up.
    let both = ScoreRule {
        weight_visual: 0.2,
        ..reid
    };
    near(
        both.score_with_reid(&A, &b, Some(0.5), Some(0.8)).unwrap(),
        0.5 / 3.0 + 0.5 + 0.2 * 0.5 + 0.4 * 0.8,
    );
}

#[test]
fn an_appearance_similarity_is_taken_as_zero_to_one() {
    let b = BBox::new(5.0, 0.0, 10.0, 10.0);
    let reid = ScoreRule {
        weight_reid: 0.4,
        ..rule()
    };
    // The documentation's similarity is in [0, 1]: an opposite feature adds nothing, it does not subtract.
    near(
        reid.score_with_reid(&A, &b, None, Some(-0.7)).unwrap(),
        0.5 / 3.0 + 0.5,
    );
    near(
        reid.score_with_reid(&A, &b, None, Some(3.0)).unwrap(),
        0.5 / 3.0 + 0.5 + 0.4,
    );
}

#[test]
fn match_boxes_reid_passes_each_pairs_appearance_to_the_score() {
    let rows = [A];
    let cols = [
        BBox::new(2.0, 0.0, 10.0, 10.0),
        BBox::new(3.0, 0.0, 10.0, 10.0),
    ];
    let rule = ScoreRule {
        weight_iou: 0.5,
        weight_size: 0.0,
        min_iou: 0.0,
        min_size: 0.0,
        min_overall: 0.0,
        weight_visual: 0.0,
        min_visual: 0.0,
        weight_reid: 1.0,
        min_reid: 0.0,
    };
    // Column 0 overlaps more, column 1 is the better match in appearance.
    let m = gpu_track::assoc::match_boxes_reid(
        &rule,
        &rows,
        &cols,
        |_, _| true,
        |_, _| None,
        |_, c| Some(if c == 1 { 0.9 } else { 0.1 }),
    );
    assert_eq!(m.pairs, vec![(0, 1)]);
}
