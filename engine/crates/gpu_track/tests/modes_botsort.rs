//! `BoT-SORT` mode on scenes worked out by hand: the fused overlap and appearance cost, its two gates,
//! and the refusals of features that do not fit.

use std::sync::Arc;

use gpu_track::BBox;
use gpu_track::appearance::Feature;
use gpu_track::ids::IdSource;
use gpu_track::modes::botsort::{BotSort, BotSortParams};
use gpu_track::modes::{FeatureTracker, ModeError};
use gpu_track::sort::{Detection, FrameResult};

const DIM: usize = 3;

fn tracker(params: BotSortParams) -> BotSort {
    BotSort::new(params, Arc::new(IdSource::new())).expect("valid settings")
}

fn with_reid(match_thresh: f32) -> BotSortParams {
    BotSortParams {
        feature_dim: Some(DIM),
        match_thresh,
        ..BotSortParams::default()
    }
}

fn det(left: f32, score: f32) -> Detection {
    Detection {
        bbox: BBox::new(left, 100.0, 50.0, 100.0),
        class_id: 0,
        confidence: score,
    }
}

fn feature(cosine_to_x: f32) -> Feature {
    let rest = (1.0 - cosine_to_x * cosine_to_x).sqrt();
    Feature::new(vec![cosine_to_x, rest, 0.0], DIM).expect("a valid feature")
}

fn ids(result: &FrameResult) -> Vec<u64> {
    result.reports.iter().map(|r| r.id).collect()
}

/// A target at x = 100 that has been seen three times with the feature (1, 0, 0), static.
fn settled(params: BotSortParams) -> BotSort {
    let mut t = tracker(params);
    for _ in 0..3 {
        let result = t
            .step(&[det(100.0, 0.9)], &[Some(feature(1.0))])
            .expect("a settled target steps");
        assert_eq!(ids(&result), [1]);
    }
    t
}

#[test]
fn appearance_rescues_a_pair_the_overlap_alone_would_refuse_when_the_look_agrees() {
    // 16 px to the right: IoU 0.52, score 0.7 -> overlap cost 0.64, over the first limit of 0.4.
    // A cosine of 0.9 makes the appearance cost 0.05, under the floor of 0.25.
    let mut t = settled(with_reid(0.4));
    let result = t.step(&[det(116.0, 0.7)], &[Some(feature(0.9))]).unwrap();
    assert_eq!(ids(&result), [1]);
}

#[test]
fn a_look_under_the_appearance_floor_gives_no_help() {
    // The same pair with a cosine of 0.3: appearance cost 0.35 is over the floor of 0.25, so the
    // overlap cost stands and the pair is refused; the detection starts a target instead.
    let mut t = settled(with_reid(0.4));
    let result = t.step(&[det(116.0, 0.7)], &[Some(feature(0.3))]).unwrap();
    assert!(ids(&result).is_empty());
    assert_eq!(t.live(), 2);
}

#[test]
fn appearance_never_pairs_boxes_that_do_not_overlap_enough() {
    // 40 px to the right: IoU 0.11, so 1 - IoU is over the proximity limit of 0.5 and an identical
    // look counts for nothing; with the limit raised it does.
    let mut t = settled(with_reid(0.4));
    assert!(ids(&t.step(&[det(140.0, 0.7)], &[Some(feature(1.0))]).unwrap()).is_empty());
    let mut loose = settled(BotSortParams {
        proximity_thresh: 0.95,
        ..with_reid(0.4)
    });
    let result = loose
        .step(&[det(140.0, 0.7)], &[Some(feature(1.0))])
        .unwrap();
    assert_eq!(ids(&result), [1]);
}

#[test]
fn without_appearance_the_overlap_cost_decides() {
    let mut t = tracker(BotSortParams {
        match_thresh: 0.4,
        ..BotSortParams::default()
    });
    for _ in 0..3 {
        t.step(&[det(100.0, 0.9)], &[None]).expect("steps");
    }
    assert!(ids(&t.step(&[det(116.0, 0.7)], &[None]).unwrap()).is_empty());
}

#[test]
fn a_weak_detection_keeps_a_target_as_in_bytetrack() {
    let mut t = tracker(BotSortParams::default());
    for frame in 0..10 {
        // Scores 0.4 on frames 4 to 7: under the high threshold (0.6), over the low one (0.1).
        let score = if (4..8).contains(&frame) { 0.4 } else { 0.9 };
        let result = t.step(&[det(100.0, score)], &[None]).unwrap();
        assert_eq!(ids(&result), [1], "frame {frame}");
    }
}

#[test]
fn features_that_do_not_fit_are_refused() {
    let mut t = tracker(with_reid(0.8));
    assert_eq!(
        t.step(&[det(100.0, 0.9)], &[]).unwrap_err(),
        ModeError::FeatureCount {
            detections: 1,
            features: 0
        }
    );
    let wrong = Some(Feature::new(vec![1.0, 0.0], 2).unwrap());
    assert!(matches!(
        t.step(&[det(100.0, 0.9)], std::slice::from_ref(&wrong)),
        Err(ModeError::Feature(_))
    ));
    let mut off = tracker(BotSortParams::default());
    assert_eq!(
        off.step(&[det(100.0, 0.9)], &[wrong]).unwrap_err(),
        ModeError::UnexpectedFeature
    );
}

#[test]
fn bad_settings_are_refused() {
    for params in [
        BotSortParams {
            track_high_thresh: 0.05,
            ..BotSortParams::default()
        },
        BotSortParams {
            alpha: 1.0,
            feature_dim: Some(DIM),
            ..BotSortParams::default()
        },
        BotSortParams {
            appearance_thresh: 1.5,
            ..BotSortParams::default()
        },
        BotSortParams {
            max_targets: 0,
            ..BotSortParams::default()
        },
    ] {
        assert!(BotSort::new(params, Arc::new(IdSource::new())).is_err());
    }
}

#[test]
fn with_the_reid_tensor_on_a_frame_reports_each_targets_feature_and_an_ended_targets_summary() {
    let mut params = with_reid(0.8);
    params.output_tensor = true;
    let mut t = settled(params);
    let result = t.step(&[det(100.0, 0.9)], &[Some(feature(1.0))]).unwrap();
    assert_eq!(result.features, [(1, feature(1.0))]);
    let mut ended = Vec::new();
    for _ in 0..60 {
        let result = t.step(&[], &[]).unwrap();
        assert!(result.features.is_empty(), "no feature without a detection");
        ended.extend(result.ended_appearance);
    }
    assert_eq!(ended, [(1, feature(1.0))]);
}

#[test]
fn with_the_reid_tensor_off_nothing_of_appearance_is_reported() {
    let mut t = settled(with_reid(0.8));
    let result = t.step(&[det(100.0, 0.9)], &[Some(feature(1.0))]).unwrap();
    assert!(result.features.is_empty());
    for _ in 0..60 {
        assert!(t.step(&[], &[]).unwrap().ended_appearance.is_empty());
    }
}
