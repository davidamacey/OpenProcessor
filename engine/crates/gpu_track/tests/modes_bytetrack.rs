//! `ByteTrack` mode on scenes worked out by hand: weak detections keep a target, a new target needs a
//! second sighting, the lost-track buffer, one id space.

use std::sync::Arc;

use gpu_track::BBox;
use gpu_track::ids::IdSource;
use gpu_track::modes::bytetrack::{ByteTrack, ByteTrackParams};
use gpu_track::sort::{Detection, FrameResult};

fn tracker() -> ByteTrack {
    ByteTrack::new(ByteTrackParams::default(), Arc::new(IdSource::new())).expect("valid defaults")
}

fn det(left: f32, top: f32, score: f32) -> Detection {
    Detection {
        bbox: BBox::new(left, top, 50.0, 100.0),
        class_id: 0,
        confidence: score,
    }
}

/// A person walking right at 4 px per frame.
fn walker(frame: u32, score: f32) -> Detection {
    det(100.0 + 4.0 * frame as f32, 100.0, score)
}

fn ids(result: &FrameResult) -> Vec<u64> {
    result.reports.iter().map(|r| r.id).collect()
}

#[test]
fn a_weak_detection_keeps_a_target_the_confident_pass_missed() {
    let mut t = tracker();
    let mut seen = Vec::new();
    for frame in 0..12 {
        // Scores 0.3 on frames 5 to 8: under the high threshold (0.5), over the low one (0.1).
        let score = if (5..9).contains(&frame) { 0.3 } else { 0.9 };
        seen.push(ids(&t.step(&[walker(frame, score)]).unwrap()));
    }
    assert!(seen.iter().all(|ids| ids == &[1]), "{seen:?}");
}

#[test]
fn a_weak_detection_never_starts_a_target() {
    let mut t = tracker();
    for frame in 0..6 {
        assert!(ids(&t.step(&[walker(frame, 0.3)]).unwrap()).is_empty());
    }
    assert_eq!(t.live(), 0);
}

#[test]
fn a_new_target_is_reported_from_its_second_sighting_except_in_the_first_frame() {
    let mut t = tracker();
    // Frame 1: the first frame's target is confirmed at once.
    assert_eq!(ids(&t.step(&[det(100.0, 100.0, 0.9)]).unwrap()), [1]);
    let other = |left: f32| det(left, 300.0, 0.9);
    assert_eq!(
        ids(&t.step(&[det(100.0, 100.0, 0.9), other(400.0)]).unwrap()),
        [1]
    );
    assert_eq!(
        ids(&t.step(&[det(100.0, 100.0, 0.9), other(402.0)]).unwrap()),
        [1, 2]
    );
}

#[test]
fn a_target_that_is_not_seen_again_in_its_second_frame_is_dropped_without_a_report() {
    let mut t = tracker();
    t.step(&[det(100.0, 100.0, 0.9)]).unwrap();
    // A ghost: confident for one frame, then gone. It takes an id and is never reported.
    t.step(&[det(100.0, 100.0, 0.9), det(600.0, 300.0, 0.9)])
        .unwrap();
    let result = t.step(&[det(100.0, 100.0, 0.9)]).unwrap();
    assert_eq!(ids(&result), [1]);
    assert!(result.terminated.is_empty());
    assert_eq!(t.live(), 1);
    // The next real target gets id 3: the ghost's id is spent.
    t.step(&[det(100.0, 100.0, 0.9), det(300.0, 300.0, 0.9)])
        .unwrap();
    let result = t
        .step(&[det(100.0, 100.0, 0.9), det(301.0, 300.0, 0.9)])
        .unwrap();
    assert_eq!(ids(&result), [1, 3]);
}

#[test]
fn the_lost_track_buffer_keeps_a_target_for_that_many_frames_and_no_longer() {
    let params = ByteTrackParams {
        lifecycle: gpu_track::lifecycle::LifecycleParams {
            max_shadow_tracking_age: 5,
            ..ByteTrackParams::default().lifecycle
        },
        ..ByteTrackParams::default()
    };
    for (gap, same) in [(5usize, true), (6, false)] {
        let mut t = ByteTrack::new(params, Arc::new(IdSource::new())).unwrap();
        for frame in 0..4 {
            t.step(&[walker(frame, 0.9)]).unwrap();
        }
        for _ in 0..gap {
            t.step(&[]).unwrap();
        }
        // The target would have moved on at its velocity; it is found again near where it ended.
        let found = det(100.0 + 4.0 * 3.0, 100.0, 0.9);
        let result = t.step(&[found]).unwrap();
        let mut ids_seen = ids(&result);
        if !same {
            // A target past the buffer is a new one, confirmed by its second sighting.
            assert!(ids_seen.is_empty(), "{ids_seen:?}");
            ids_seen = ids(&t.step(&[found]).unwrap());
        }
        assert_eq!(ids_seen == [1], same, "gap {gap}: {ids_seen:?}");
    }
}

#[test]
fn a_target_ended_after_a_report_is_listed_as_terminated() {
    let params = ByteTrackParams {
        lifecycle: gpu_track::lifecycle::LifecycleParams {
            max_shadow_tracking_age: 2,
            ..ByteTrackParams::default().lifecycle
        },
        ..ByteTrackParams::default()
    };
    let mut t = ByteTrack::new(params, Arc::new(IdSource::new())).unwrap();
    for frame in 0..3 {
        t.step(&[walker(frame, 0.9)]).unwrap();
    }
    let mut ended = Vec::new();
    for _ in 0..4 {
        ended.extend(t.step(&[]).unwrap().terminated);
    }
    assert_eq!(ended, [1]);
}

#[test]
fn classes_never_associate_when_checked_and_may_when_not() {
    for (check, expected) in [(true, vec![2]), (false, vec![1])] {
        let params = ByteTrackParams {
            check_class_match: check,
            ..ByteTrackParams::default()
        };
        let mut t = ByteTrack::new(params, Arc::new(IdSource::new())).unwrap();
        t.step(&[det(100.0, 100.0, 0.9)]).unwrap();
        // A class-5 detection 12 px to the right: overlap enough to match, too little to be a duplicate.
        let mut other = det(112.0, 100.0, 0.9);
        other.class_id = 5;
        t.step(&[other]).unwrap();
        let result = t.step(&[other]).unwrap();
        let mut got = ids(&result);
        got.sort_unstable();
        // Checked: target 1 (class 0) is missed and the class-5 detections make target 2.
        // Not checked: target 1 follows the class-5 detections.
        assert_eq!(got, expected, "check {check}");
    }
}

#[test]
fn two_trackers_sharing_an_id_source_never_share_an_id() {
    let ids_between = Arc::new(IdSource::new());
    let mut a = ByteTrack::new(ByteTrackParams::default(), Arc::clone(&ids_between)).unwrap();
    let mut b = ByteTrack::new(ByteTrackParams::default(), ids_between).unwrap();
    let first = ids(&a.step(&[det(100.0, 100.0, 0.9)]).unwrap());
    let second = ids(&b.step(&[det(100.0, 100.0, 0.9)]).unwrap());
    assert_eq!((first, second), (vec![1], vec![2]));
}

#[test]
fn a_class_with_no_detector_run_neither_ages_nor_is_matched() {
    let mut t = tracker();
    for _ in 0..3 {
        t.step(&[det(100.0, 100.0, 0.9)]).unwrap();
    }
    // 40 frames on which only class 7 ran: the class-0 target is not aged out (the buffer is 30).
    for _ in 0..40 {
        t.step_classes(&[], |class| class == 7).unwrap();
    }
    let result = t.step(&[det(100.0, 100.0, 0.9)]).unwrap();
    assert_eq!(ids(&result), [1]);
}

#[test]
fn a_frame_the_detector_skipped_moves_targets_without_ageing_them() {
    let mut t = tracker();
    for frame in 0..4 {
        t.step(&[walker(frame, 0.9)]).unwrap();
    }
    for _ in 0..40 {
        t.step_predict_only();
    }
    assert_eq!(t.live(), 1);
}

#[test]
fn bad_settings_are_refused() {
    for params in [
        ByteTrackParams {
            track_thresh: 0.05,
            ..ByteTrackParams::default()
        },
        ByteTrackParams {
            new_track_thresh: 0.3,
            ..ByteTrackParams::default()
        },
        ByteTrackParams {
            match_thresh: 1.5,
            ..ByteTrackParams::default()
        },
        ByteTrackParams {
            max_targets: 0,
            ..ByteTrackParams::default()
        },
    ] {
        assert!(ByteTrack::new(params, Arc::new(IdSource::new())).is_err());
    }
}
