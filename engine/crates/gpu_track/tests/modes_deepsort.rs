//! The `DeepSORT`-equivalent mode on scenes worked out by hand: the Mahalanobis gate, the appearance
//! floor, the settings it refuses.

use std::sync::Arc;

use gpu_track::BBox;
use gpu_track::appearance::Feature;
use gpu_track::config::TrackerConfig;
use gpu_track::ids::IdSource;
use gpu_track::modes::deepsort::{DeepSort, DeepSortParams};
use gpu_track::modes::{FeatureTracker, ModeError};
use gpu_track::sort::{Detection, FrameResult};

const DIM: usize = 3;

fn config(extra: &str) -> TrackerConfig {
    TrackerConfig::parse(&format!(
        "%YAML:1.0
BaseConfig:
  minDetectorConfidence: 0.05
  checkClassMatch: 1
TargetManagement:
  maxTargetsPerStream: 150
  minIouDiff4NewTarget: 0.7
  probationAge: 2
  maxShadowTrackingAge: 20
  earlyTerminationAge: 1
DataAssociator:
  associationMatcherType: 1
  minMatchingScore4Overall: 0.3
  minMatchingScore4SizeSimilarity: 0.3
  minMatchingScore4Iou: 0.2
  matchingScoreWeight4SizeSimilarity: 0.2
  matchingScoreWeight4Iou: 0.4
  tentativeDetectorConfidence: 0.3
  minMatchingScore4TentativeIou: 0.5
StateEstimator:
  stateEstimatorType: 2
  useAspectRatio: 1
  noiseWeightVar4Loc: 0.05
  noiseWeightVar4Vel: 0.00625
{extra}"
    ))
    .expect("the test configuration parses")
}

fn tracker(params: DeepSortParams) -> DeepSort {
    DeepSort::new(&config(""), params, Arc::new(IdSource::new())).expect("valid settings")
}

fn det(left: f32) -> Detection {
    Detection {
        bbox: BBox::new(left, 100.0, 50.0, 100.0),
        class_id: 0,
        confidence: 0.9,
    }
}

fn feature(cosine_to_x: f32) -> Feature {
    let rest = (1.0 - cosine_to_x * cosine_to_x).sqrt();
    Feature::new(vec![cosine_to_x, rest, 0.0], DIM).expect("a valid feature")
}

fn ids(result: &FrameResult) -> Vec<u64> {
    result.reports.iter().map(|r| r.id).collect()
}

fn params() -> DeepSortParams {
    DeepSortParams::new(DIM, 0.4, 0.5)
}

/// A target at x = 100 seen six times with the feature (1, 0, 0), static and confirmed.
fn settled(params: DeepSortParams) -> DeepSort {
    let mut t = tracker(params);
    let mut last = FrameResult::default();
    for _ in 0..6 {
        last = t
            .step(&[det(100.0)], &[Some(feature(1.0))])
            .expect("a settled target steps");
    }
    assert_eq!(ids(&last), [1]);
    t
}

#[test]
fn a_pair_outside_the_mahalanobis_gate_is_refused_and_inside_it_is_matched() {
    // 12 px to the right: overlap and size are fine (IoU 0.61); the squared distance is what differs.
    for (gate, expected) in [
        (None, vec![1]),
        (Some(1.0), vec![]),
        (Some(9.4877), vec![1]),
    ] {
        let mut t = settled(DeepSortParams {
            mahalanobis: gate,
            ..params()
        });
        let result = t.step(&[det(112.0)], &[Some(feature(1.0))]).unwrap();
        assert_eq!(ids(&result), expected, "gate {gate:?}");
    }
}

#[test]
fn a_far_detection_is_refused_by_the_default_gate_though_the_overlap_would_pass() {
    // 30 px to the right: IoU 0.25, over every overlap floor, but several noise widths away.
    let mut gated = settled(params());
    assert!(ids(&gated.step(&[det(130.0)], &[Some(feature(1.0))]).unwrap()).is_empty());
    let mut open = settled(DeepSortParams {
        mahalanobis: None,
        ..params()
    });
    assert_eq!(
        ids(&open.step(&[det(130.0)], &[Some(feature(1.0))]).unwrap()),
        [1]
    );
}

#[test]
fn a_pair_under_the_appearance_floor_is_refused_however_much_it_overlaps() {
    // Same place, a feature at right angles: similarity 0, under the floor of 0.5. The detection
    // overlaps the target fully, so it does not start a second one either.
    let mut t = settled(params());
    let result = t.step(&[det(100.0)], &[Some(feature(0.0))]).unwrap();
    assert!(ids(&result).is_empty());
    assert_eq!(t.live(), 1);
    let mut same = settled(params());
    assert_eq!(
        ids(&same.step(&[det(100.0)], &[Some(feature(0.95))]).unwrap()),
        [1]
    );
}

#[test]
fn a_detection_without_a_feature_is_scored_on_overlap_and_size() {
    let mut t = settled(params());
    assert_eq!(ids(&t.step(&[det(100.0)], &[None]).unwrap()), [1]);
}

#[test]
fn features_that_do_not_fit_are_refused() {
    let mut t = tracker(params());
    assert_eq!(
        t.step(&[det(100.0)], &[]).unwrap_err(),
        ModeError::FeatureCount {
            detections: 1,
            features: 0
        }
    );
    let wrong = Some(Feature::new(vec![1.0, 0.0], 2).unwrap());
    assert!(matches!(
        t.step(&[det(100.0)], &[wrong]),
        Err(ModeError::Feature(_))
    ));
}

#[test]
fn settings_and_files_the_mode_cannot_run_are_refused() {
    let ids = || Arc::new(IdSource::new());
    for bad in [
        DeepSortParams::new(0, 0.4, 0.5),
        DeepSortParams::new(DIM, 0.0, 0.5),
        DeepSortParams::new(DIM, 0.4, 1.5),
        DeepSortParams {
            mahalanobis: Some(-1.0),
            ..params()
        },
        DeepSortParams {
            history: 0,
            ..params()
        },
    ] {
        assert!(DeepSort::new(&config(""), bad, ids()).is_err(), "{bad:?}");
    }
    let greedy = TrackerConfig::parse(
        "%YAML:1.0\nDataAssociator:\n  associationMatcherType: 0\nStateEstimator:\n  stateEstimatorType: 2\n  useAspectRatio: 1\n  noiseWeightVar4Loc: 0.05\n  noiseWeightVar4Vel: 0.00625\n",
    )
    .unwrap();
    assert!(DeepSort::new(&greedy, params(), ids()).is_err());
    let simple =
        TrackerConfig::parse("%YAML:1.0\nDataAssociator:\n  associationMatcherType: 1\n").unwrap();
    assert!(DeepSort::new(&simple, params(), ids()).is_err());
}

#[test]
fn with_the_reid_tensor_on_a_frame_reports_each_targets_feature_and_an_ended_targets_summary() {
    let mut on = params();
    on.output_tensor = true;
    let mut t = settled(on);
    let result = t.step(&[det(100.0)], &[Some(feature(1.0))]).unwrap();
    assert_eq!(result.features, [(1, feature(1.0))]);
    let mut ended = Vec::new();
    for _ in 0..40 {
        let result = t.step(&[], &[]).unwrap();
        assert!(result.features.is_empty(), "no feature without a detection");
        ended.extend(result.ended_appearance);
    }
    assert_eq!(ended, [(1, feature(1.0))]);
}

#[test]
fn with_the_reid_tensor_off_nothing_of_appearance_is_reported() {
    let mut t = settled(params());
    let result = t.step(&[det(100.0)], &[Some(feature(1.0))]).unwrap();
    assert!(result.features.is_empty());
    for _ in 0..40 {
        assert!(t.step(&[], &[]).unwrap().ended_appearance.is_empty());
    }
}
