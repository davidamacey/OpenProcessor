//! The `NvSORT`-equivalent tracker on synthetic scenes: probation, shadow tracking, the cascade, the
//! new-target rules, the target cap and frames the detector skipped.

use gpu_track::BBox;
use gpu_track::config::TrackerConfig;
use gpu_track::sort::{Detection, FrameResult, SortTracker};

fn config(matcher: u32, max_targets: u32) -> TrackerConfig {
    config_with_estimator(matcher, max_targets, 1)
}

fn config_with_estimator(matcher: u32, max_targets: u32, estimator: u32) -> TrackerConfig {
    TrackerConfig::parse(&format!(
        "%YAML:1.0
BaseConfig:
  minDetectorConfidence: 0.05
  checkClassMatch: 1
TargetManagement:
  maxTargetsPerStream: {max_targets}
  minIouDiff4NewTarget: 0.7
  probationAge: 2
  maxShadowTrackingAge: 3
  earlyTerminationAge: 1
DataAssociator:
  associationMatcherType: {matcher}
  minMatchingScore4Overall: 0.3
  minMatchingScore4SizeSimilarity: 0.3
  minMatchingScore4Iou: 0.2
  matchingScoreWeight4SizeSimilarity: 0.4
  matchingScoreWeight4Iou: 0.6
  tentativeDetectorConfidence: 0.3
  minMatchingScore4TentativeIou: 0.5
StateEstimator:
  stateEstimatorType: {estimator}
"
    ))
    .expect("the test configuration parses")
}

fn tracker() -> SortTracker {
    SortTracker::new(config(1, 150))
}

fn det(left: f32, top: f32, class_id: i32, confidence: f32) -> Detection {
    Detection {
        bbox: BBox::new(left, top, 50.0, 100.0),
        class_id,
        confidence,
    }
}

/// A person walking right at 5 px per frame.
fn walker(frame: u32) -> Detection {
    det(100.0 + 5.0 * frame as f32, 100.0, 0, 0.9)
}

fn ids(r: &FrameResult) -> Vec<u64> {
    r.reports.iter().map(|t| t.id).collect()
}

#[test]
fn a_target_is_reported_once_its_probation_is_over() {
    let mut t = tracker();
    assert!(t.step(&[walker(0)]).reports.is_empty()); // age 1
    assert!(t.step(&[walker(1)]).reports.is_empty()); // age 2, not above probationAge 2
    let r = t.step(&[walker(2)]); // age 3
    assert_eq!(ids(&r), vec![1]);
    assert_eq!(r.reports[0].age, 3);
    assert_eq!(r.reports[0].detection, Some(0));
    assert_eq!(r.reports[0].class_id, 0);
    for f in 3..8 {
        assert_eq!(ids(&t.step(&[walker(f)])), vec![1]);
    }
}

#[test]
fn a_gap_inside_the_shadow_age_keeps_the_id() {
    let mut t = tracker();
    for f in 0..4 {
        t.step(&[walker(f)]);
    }
    for _ in 4..7 {
        // Three frames without a detection: shadow age 3, not above maxShadowTrackingAge 3.
        let r = t.step(&[]);
        assert!(r.reports.is_empty() && r.terminated.is_empty());
    }
    assert_eq!(t.live(), 1);
    let r = t.step(&[walker(7)]);
    assert_eq!(ids(&r), vec![1]);
    assert_eq!(r.reports[0].detection, Some(0));
}

#[test]
fn a_gap_past_the_shadow_age_ends_the_target_once_and_a_return_is_a_new_id() {
    let mut t = tracker();
    for f in 0..4 {
        t.step(&[walker(f)]);
    }
    for _ in 0..3 {
        t.step(&[]);
    }
    let r = t.step(&[]); // the fourth frame without a detection
    assert_eq!(r.terminated, vec![1]);
    assert_eq!(t.live(), 0);
    assert!(t.step(&[]).terminated.is_empty());
    for f in 9..12 {
        t.step(&[walker(f)]);
    }
    assert_eq!(ids(&t.step(&[walker(12)])), vec![2]);
}

#[test]
fn a_target_that_was_never_reported_ends_quietly_on_its_first_miss() {
    let mut t = tracker();
    t.step(&[walker(0)]);
    assert_eq!(t.live(), 1);
    let r = t.step(&[]); // shadow age 1 reaches earlyTerminationAge 1 during probation
    assert!(r.reports.is_empty() && r.terminated.is_empty());
    assert_eq!(t.live(), 0);
}

#[test]
fn two_objects_keep_their_own_ids() {
    let mut t = tracker();
    let mut last = FrameResult::default();
    for f in 0..8 {
        let left = 600.0 - 5.0 * f as f32;
        last = t.step(&[walker(f), det(left, 300.0, 0, 0.8)]);
    }
    assert_eq!(ids(&last), vec![1, 2]);
    assert_eq!(last.reports[0].detection, Some(0));
    assert_eq!(last.reports[1].detection, Some(1));
}

#[test]
fn only_same_class_objects_are_associated_and_compared_for_a_duplicate() {
    let mut t = tracker();
    // Same place, two classes: both start a target (the duplicate check is per class).
    t.step(&[det(100.0, 100.0, 0, 0.9), det(100.0, 100.0, 1, 0.9)]);
    assert_eq!(t.live(), 2);
    // The same class twice: the second box is a duplicate of the first and is discarded.
    let mut t = tracker();
    t.step(&[det(100.0, 100.0, 0, 0.9), det(102.0, 100.0, 0, 0.9)]);
    assert_eq!(t.live(), 1);
}

#[test]
fn a_new_target_is_discarded_at_the_cap() {
    let mut t = SortTracker::new(config(1, 2));
    t.step(&[
        det(0.0, 0.0, 0, 0.9),
        det(200.0, 0.0, 0, 0.9),
        det(400.0, 0.0, 0, 0.9),
    ]);
    assert_eq!(t.live(), 2);
}

#[test]
fn detections_below_the_floor_are_ignored_and_tentative_ones_start_nothing() {
    let mut t = tracker();
    t.step(&[det(100.0, 100.0, 0, 0.01)]);
    assert_eq!(t.live(), 0);
    // 0.2 is between minDetectorConfidence 0.05 and tentativeDetectorConfidence 0.3.
    t.step(&[det(100.0, 100.0, 0, 0.2)]);
    assert_eq!(t.live(), 0);
}

#[test]
fn a_tentative_detection_keeps_an_active_target_alive_by_overlap_alone() {
    let mut t = tracker();
    for f in 0..4 {
        t.step(&[walker(f)]);
    }
    // Next position is 120, 100; a tentative (confidence 0.2) box shifted 10 px has IoU 0.67.
    let r = t.step(&[det(130.0, 100.0, 0, 0.2)]);
    assert_eq!(ids(&r), vec![1]);
    assert_eq!(r.reports[0].detection, Some(0));
    assert!((r.reports[0].confidence - 0.2).abs() < 1e-6);
    // A tentative box too far away does not match: the target goes to shadow and is not reported.
    let r = t.step(&[det(900.0, 100.0, 0, 0.2)]);
    assert!(r.reports.is_empty());
    assert_eq!(t.live(), 1);
}

#[test]
fn a_probation_target_is_matched_by_overlap_with_a_confirmed_detection() {
    // The third stage of the cascade: a size change that fails the size-similarity floor (0.3) of the
    // full score still overlaps (IoU 0.29 against the stage's floor 0.2). Without the stage the
    // first target dies on this frame and a second one starts, so id 1 would never be reported.
    let mut t = tracker();
    let big = Detection {
        bbox: BBox::new(100.0, 100.0, 90.0, 190.0),
        class_id: 0,
        confidence: 0.9,
    };
    t.step(&[det(100.0, 100.0, 0, 0.9)]);
    t.step(&[big]);
    assert_eq!(ids(&t.step(&[big])), vec![1]);
}

#[test]
fn a_frame_without_detections_moves_targets_by_their_velocity() {
    let mut t = tracker();
    let mut last = FrameResult::default();
    for f in 0..8 {
        last = t.step(&[walker(f)]);
    }
    let before = last.reports[0].bbox.left;
    let r = t.step_predict_only();
    assert_eq!(ids(&r), vec![1]);
    assert_eq!(r.reports[0].detection, None);
    let step = r.reports[0].bbox.left - before;
    assert!((step - 5.0).abs() < 1.5, "moved {step}");
    // No ageing: three predicted frames do not bring the target near termination.
    for _ in 0..10 {
        t.step_predict_only();
    }
    assert_eq!(t.live(), 1);
}

#[test]
fn the_greedy_matcher_tracks_two_walkers_too() {
    let mut t = SortTracker::new(config(0, 150));
    let mut last = FrameResult::default();
    for f in 0..8 {
        last = t.step(&[walker(f), det(600.0 - 5.0 * f as f32, 300.0, 0, 0.8)]);
    }
    assert_eq!(ids(&last), vec![1, 2]);
}

#[test]
fn the_same_input_gives_the_same_output() {
    let run = || {
        let mut t = tracker();
        (0..12)
            .map(|f| t.step(&[walker(f), det(600.0 - 5.0 * f as f32, 300.0, 0, 0.8)]))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

/// A face (class 1) standing still.
fn face(frame: u32) -> Detection {
    det(400.0 + frame as f32, 300.0, 1, 0.9)
}

#[test]
fn a_frame_only_some_detectors_ran_on_leaves_the_other_classes_alone() {
    let mut t = tracker();
    for f in 0..4 {
        t.step(&[walker(f), face(f)]);
    }
    // Ten frames on which only the face detector ran: the walker (class 0) is on a skipped frame
    // each time, so it neither ages toward its end (maxShadowTrackingAge is 3) nor loses its id.
    for f in 4..14 {
        let r = t.step_classes(&[face(f)], |class| class == 1);
        assert_eq!(ids(&r), vec![1, 2], "frame {f}");
        let walker_report = r.reports.iter().find(|x| x.class_id == 0).expect("walker");
        assert_eq!(walker_report.detection, None);
        let face_report = r.reports.iter().find(|x| x.class_id == 1).expect("face");
        assert_eq!(face_report.detection, Some(0));
    }
    // The walker is found again by the next frame both ran on.
    let r = t.step(&[walker(14), face(14)]);
    assert_eq!(ids(&r), vec![1, 2]);
    assert_eq!(r.reports[0].detection, Some(0));
}

#[test]
fn a_frame_every_detector_ran_on_is_an_ordinary_step() {
    let mut a = tracker();
    let mut b = tracker();
    for f in 0..8 {
        let x = a.step(&[walker(f), face(f)]);
        let y = b.step_classes(&[walker(f), face(f)], |_| true);
        assert_eq!(x, y);
    }
}

/// A person walking toward the camera: the box grows 6 px wide and 12 px tall a frame.
fn approaching(frame: u32) -> Detection {
    Detection {
        bbox: BBox::new(
            100.0,
            100.0,
            50.0 + 6.0 * frame as f32,
            100.0 + 12.0 * frame as f32,
        ),
        class_id: 0,
        confidence: 0.9,
    }
}

fn predicted_box_after_growth(estimator: u32) -> BBox {
    let mut t = SortTracker::new(config_with_estimator(1, 150, estimator));
    for f in 0..8 {
        t.step(&[approaching(f)]);
    }
    let r = t.step_predict_only();
    assert_eq!(ids(&r), vec![1]);
    r.reports[0].bbox
}

#[test]
fn the_regular_estimator_carries_a_growing_box_forward_through_a_skipped_frame() {
    let truth = approaching(8).bbox;
    let simple = predicted_box_after_growth(1);
    let regular = predicted_box_after_growth(2);
    // A filter with no size velocity lags a growing box by a wide margin; the regular one, which
    // has learned the growth, lands near where the box is.
    let (simple_error, regular_error) = (
        (truth.height - simple.height).abs(),
        (truth.height - regular.height).abs(),
    );
    assert!(simple_error > 20.0, "{simple:?} against {truth:?}");
    assert!(
        regular_error < simple_error / 2.0,
        "{regular:?} against {truth:?}"
    );
    assert!((truth.width - regular.width).abs() < (truth.width - simple.width).abs() / 2.0);
}
