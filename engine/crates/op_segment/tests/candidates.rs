//! How the instances of one prompt become candidates.

use op_segment::{
    DEFAULT_MIN_SCORE, Detected, MAX_CANDIDATES, PromptSpec, Rules, SegmentError, build_candidates,
};

const W: usize = 40;
const H: usize = 20;

fn filled() -> Vec<u8> {
    let mut mask = vec![0_u8; W * H];
    for y in 4..12 {
        for x in 5..25 {
            mask[y * W + x] = 1;
        }
    }
    mask
}

fn detected(mask: &[u8], score: f32) -> Detected<'_> {
    Detected {
        score,
        bbox_px: [5.0, 4.0, 25.0, 12.0],
        mask,
    }
}

fn rules(min_score: f32, max_candidates: usize) -> Rules {
    Rules {
        min_score,
        max_candidates,
    }
}

#[test]
fn candidates_are_best_first_and_equal_scores_keep_the_models_order() {
    let mask = filled();
    let mut a = detected(&mask, 0.7);
    a.bbox_px = [0.0, 0.0, 10.0, 10.0];
    let mut b = detected(&mask, 0.9);
    b.bbox_px = [10.0, 0.0, 20.0, 10.0];
    let mut c = detected(&mask, 0.7);
    c.bbox_px = [20.0, 0.0, 30.0, 10.0];
    let got = build_candidates(&[a, b, c], W, H, rules(0.5, 10), false).unwrap();
    let firsts: Vec<f64> = got.iter().map(|c| c.bbox_norm[0]).collect();
    assert_eq!(firsts, [0.25, 0.0, 0.5]);
    assert_eq!(got[0].score.to_bits(), 0.9_f32.to_bits());
}

#[test]
fn min_score_is_a_strict_floor() {
    let mask = filled();
    let dets = [
        detected(&mask, 0.6),
        detected(&mask, 0.8),
        detected(&mask, 0.55),
    ];
    let got = build_candidates(&dets, W, H, rules(0.6, 10), false).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].score.to_bits(), 0.8_f32.to_bits());
    let got = build_candidates(&dets, W, H, rules(DEFAULT_MIN_SCORE, 10), false).unwrap();
    assert_eq!(got.len(), 3);
}

#[test]
fn the_candidate_count_is_capped_at_the_request_and_at_128() {
    let mask = filled();
    let dets: Vec<Detected<'_>> = (0..200)
        .map(|i| detected(&mask, 0.6 + i as f32 / 1000.0))
        .collect();
    assert_eq!(
        build_candidates(&dets, W, H, rules(0.5, 4), false)
            .unwrap()
            .len(),
        4
    );
    let got = build_candidates(&dets, W, H, rules(0.5, 500), false).unwrap();
    assert_eq!(got.len(), MAX_CANDIDATES);
    assert!(got.windows(2).all(|w| w[0].score >= w[1].score));
}

#[test]
fn degenerate_boxes_are_dropped_before_the_count_is_taken() {
    let mask = filled();
    let mut flat = detected(&mask, 0.99);
    flat.bbox_px = [10.0, 5.0, 10.0, 9.0];
    let mut outside = detected(&mask, 0.98);
    outside.bbox_px = [50.0, 5.0, 60.0, 9.0];
    let mut nan = detected(&mask, 0.97);
    nan.bbox_px = [f32::NAN, 5.0, 60.0, 9.0];
    let good = detected(&mask, 0.6);
    let got = build_candidates(&[flat, outside, nan, good], W, H, rules(0.5, 1), false).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].score.to_bits(), 0.6_f32.to_bits());
}

#[test]
fn boxes_are_clamped_to_the_frame() {
    let mask = filled();
    let mut wide = detected(&mask, 0.9);
    wide.bbox_px = [-10.0, -5.0, 60.0, 30.0];
    let got = build_candidates(&[wide], W, H, rules(0.5, 4), false).unwrap();
    assert_eq!(got[0].bbox_norm, [0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn rectangularity_is_there_and_the_polygon_only_when_asked() {
    let mask = filled();
    let dets = [detected(&mask, 0.9)];
    let without = build_candidates(&dets, W, H, rules(0.5, 4), false).unwrap();
    assert!((without[0].mask_iou - 1.0).abs() < 1e-12);
    assert!(without[0].mask_polygon.is_none());
    let with = build_candidates(&dets, W, H, rules(0.5, 4), true).unwrap();
    assert_eq!(with[0].mask_polygon.as_ref().map(Vec::len), Some(4));
}

#[test]
fn a_mask_of_the_wrong_size_is_an_error_not_a_panic() {
    let short = vec![1_u8; 10];
    let err = build_candidates(&[detected(&short, 0.9)], W, H, rules(0.5, 4), false).unwrap_err();
    assert!(matches!(err, SegmentError::Model(_)), "{err}");
}

#[test]
fn prompts_are_validated() {
    assert!(PromptSpec::new("a car").validate().is_ok());
    let bad = |edit: fn(&mut PromptSpec)| {
        let mut spec = PromptSpec::new("a car");
        edit(&mut spec);
        spec.validate().is_err()
    };
    assert!(bad(|s| s.text = "   ".into()));
    assert!(bad(|s| s.text = "x".repeat(513)));
    assert!(bad(|s| s.max_candidates = 0));
    assert!(bad(|s| s.max_candidates = 129));
    assert!(bad(|s| s.min_score = 1.5));
    assert!(bad(|s| s.min_score = f32::NAN));
}
