//! The tracker with a visual tracker plugged in, against a scripted one: what it does with a
//! localization, a similarity and a confidence, with no pixels.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::path::Path;

use gpu_track::BBox;
use gpu_track::config::TrackerConfig;
use gpu_track::sort::{Detection, SortTracker};
use gpu_track::visual::{Localization, ResponseMap, Visual};

const SHIPPED_CONFIG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../video_engine/configs/tracker_nvdcf_perf.yml"
);

fn shipped() -> TrackerConfig {
    TrackerConfig::from_file(Path::new(SHIPPED_CONFIG)).expect("the shipped config reads")
}

/// A response map with one peak of 1 at the origin and nothing else, 4 frame pixels per sample:
/// a detection at the predicted centre has similarity 1, one 2 pixels away 0.5, further out 0.
fn sharp() -> ResponseMap {
    let mut values = vec![0.0f32; 64];
    values[0] = 1.0;
    ResponseMap::new(8, (4.0, 4.0), values, 1.0)
}

/// Answers from a script and records what it was asked.
#[derive(Default)]
struct Scripted {
    /// Target id -> (shift, confidence); a target not listed is not localized.
    answers: BTreeMap<u64, ((f32, f32), f32)>,
    localized: Vec<Vec<u64>>,
    learned: Vec<Vec<(u64, BBox)>>,
    forgotten: Vec<u64>,
}

impl Visual for Scripted {
    type Error = Infallible;

    fn localize(
        &mut self,
        targets: &[(u64, BBox)],
    ) -> Result<Vec<Option<Localization>>, Infallible> {
        self.localized.push(targets.iter().map(|t| t.0).collect());
        Ok(targets
            .iter()
            .map(|(id, _)| {
                self.answers
                    .get(id)
                    .map(|&(shift, confidence)| Localization {
                        shift,
                        confidence,
                        response: sharp(),
                    })
            })
            .collect())
    }

    fn learn(&mut self, targets: &[(u64, BBox)]) -> Result<(), Infallible> {
        self.learned.push(targets.to_vec());
        Ok(())
    }

    fn forget(&mut self, ids: &[u64]) {
        self.forgotten.extend_from_slice(ids);
    }
}

fn det(left: f32, top: f32) -> Detection {
    Detection {
        bbox: BBox::new(left, top, 80.0, 60.0),
        class_id: 2,
        confidence: 0.9,
    }
}

/// A tracker with one active target (id 1) at (100, 100) after three detections.
fn active() -> (SortTracker, Scripted) {
    let mut tracker = SortTracker::new(shipped());
    let mut visual = Scripted::default();
    for _ in 0..3 {
        tracker
            .step_with(&[det(100.0, 100.0)], &mut visual)
            .expect("infallible");
    }
    (tracker, visual)
}

#[test]
fn a_new_target_is_shown_to_the_visual_tracker_and_a_matched_one_keeps_learning() {
    let mut tracker = SortTracker::new(shipped());
    let mut visual = Scripted::default();
    tracker
        .step_with(&[det(100.0, 100.0)], &mut visual)
        .expect("infallible");
    assert_eq!(visual.learned.len(), 1);
    assert_eq!(visual.learned[0].len(), 1);
    assert_eq!(visual.learned[0][0].0, 1);
    // No target to localize on the first frame, one on the second.
    assert!(visual.localized.is_empty());
    visual.answers.insert(1, ((0.0, 0.0), 0.9));
    tracker
        .step_with(&[det(100.0, 100.0)], &mut visual)
        .expect("infallible");
    assert_eq!(visual.localized, vec![vec![1]]);
    assert_eq!(visual.learned.len(), 2);
}

#[test]
fn a_missed_target_the_visual_tracker_is_confident_of_stays_active_and_follows_it() {
    let (mut tracker, mut visual) = active();
    // The detector misses; the visual tracker sees the object 12 px to the right, confidence 0.8
    // (above minTrackerConfidence 0.4009).
    visual.answers.insert(1, ((12.0, 0.0), 0.8));
    let result = tracker.step_with(&[], &mut visual).expect("infallible");
    assert_eq!(result.reports.len(), 1, "still reported");
    let r = result.reports[0];
    assert_eq!((r.id, r.detection), (1, None));
    assert_eq!(r.tracker_confidence, Some(0.8));
    assert!(
        r.bbox.left > 105.0,
        "moved toward the localization: {}",
        r.bbox.left
    );
    // It learns on the box it settled on.
    assert_eq!(visual.learned.last().map(|l| l[0].0), Some(1));
}

#[test]
fn a_missed_target_the_visual_tracker_doubts_goes_inactive_and_is_not_learned_from() {
    let (mut tracker, mut visual) = active();
    let learned_before = visual.learned.len();
    visual.answers.insert(1, ((30.0, 0.0), 0.2));
    let result = tracker.step_with(&[], &mut visual).expect("infallible");
    assert!(
        result.reports.is_empty(),
        "inactive targets are not reported"
    );
    assert_eq!(
        visual.learned.len(),
        learned_before,
        "no learning in shadow mode"
    );
    // A doubtful localization is not a measurement: the box did not follow the shift.
    visual.answers.insert(1, ((0.0, 0.0), 0.2));
    let again = tracker
        .step_with(&[det(100.0, 100.0)], &mut visual)
        .expect("infallible");
    assert_eq!(again.reports[0].id, 1, "the same target is found again");
    assert_eq!(again.reports[0].detection, Some(0));
}

#[test]
fn a_target_the_visual_tracker_cannot_place_goes_inactive_at_once() {
    let (mut tracker, mut visual) = active();
    let result = tracker.step_with(&[], &mut visual).expect("infallible");
    assert!(result.reports.is_empty());
}

#[test]
fn the_visual_similarity_of_a_pair_is_a_floor_and_a_weight_of_its_score() {
    // One detection 20 px right of the target: overlap 0.6 and equal size, so the pair scores 0.65
    // on overlap and size and matches when no visual tracker answers. With an answer whose
    // response map is empty 20 px out, the similarity is 0, under minMatchingScore4VisualSimilarity
    // (0.5356): the pair is refused and the detection becomes a second target.
    let (mut plain, mut quiet) = active();
    let result = plain
        .step_with(&[det(120.0, 100.0)], &mut quiet)
        .expect("infallible");
    assert_eq!(result.reports[0].id, 1);
    assert_eq!(result.reports[0].detection, Some(0));

    let (mut tracker, mut visual) = active();
    visual.answers.insert(1, ((0.0, 0.0), 0.9));
    let result = tracker
        .step_with(&[det(120.0, 100.0)], &mut visual)
        .expect("infallible");
    let first = result
        .reports
        .iter()
        .find(|r| r.id == 1)
        .expect("target 1 is kept by its confidence");
    assert_eq!(first.detection, None, "the pair was refused");
    assert_eq!(
        tracker.live(),
        2,
        "the detection started a target of its own"
    );

    // The same detection at the predicted centre has similarity 1 and is matched.
    let (mut tracker, mut visual) = active();
    visual.answers.insert(1, ((0.0, 0.0), 0.9));
    let result = tracker
        .step_with(&[det(100.0, 100.0)], &mut visual)
        .expect("infallible");
    assert_eq!(result.reports[0].detection, Some(0));
}

#[test]
fn without_a_visual_answer_the_pair_is_scored_on_overlap_and_size() {
    // The same two detections and no localization: the better overlap wins.
    let (mut tracker, mut visual) = active();
    let result = tracker
        .step_with(&[det(112.0, 100.0), det(100.0, 100.0)], &mut visual)
        .expect("infallible");
    let first = result
        .reports
        .iter()
        .find(|r| r.id == 1)
        .expect("target 1 reported");
    assert_eq!(first.detection, Some(1));
}

#[test]
fn a_frame_the_detector_skipped_still_moves_a_confidently_tracked_target() {
    let (mut tracker, mut visual) = active();
    visual.answers.insert(1, ((8.0, 4.0), 0.9));
    let result = tracker
        .step_predict_only_with(&mut visual)
        .expect("infallible");
    assert_eq!(result.reports.len(), 1);
    let r = result.reports[0];
    assert!(r.bbox.left > 103.0 && r.bbox.top > 101.0, "{:?}", r.bbox);
    assert_eq!(r.detection, None);
    // A doubtful localization on a skipped frame: the target goes inactive and is not reported
    // (Gst-nvtracker, minTrackerConfidence), but it does not age: once the visual tracker is
    // confident again the same target is reported again.
    visual.answers.insert(1, ((0.0, 0.0), 0.1));
    let next = tracker
        .step_predict_only_with(&mut visual)
        .expect("infallible");
    assert!(
        next.reports.is_empty(),
        "a lost target is not reported on a frame without detections"
    );
    visual.answers.insert(1, ((0.0, 0.0), 0.9));
    let back = tracker
        .step_predict_only_with(&mut visual)
        .expect("infallible");
    assert_eq!(back.reports.len(), 1);
    assert_eq!(back.reports[0].id, 1);
}

#[test]
fn many_skipped_frames_of_doubt_do_not_age_a_target_toward_its_end() {
    let (mut tracker, mut visual) = active();
    visual.answers.insert(1, ((0.0, 0.0), 0.1));
    for _ in 0..200 {
        let r = tracker
            .step_predict_only_with(&mut visual)
            .expect("infallible");
        assert!(r.reports.is_empty());
    }
    assert_eq!(tracker.live(), 1, "shadow age counts detector frames only");
}

#[test]
fn an_ended_target_is_forgotten_by_the_visual_tracker() {
    let (mut tracker, mut visual) = active();
    // 52 frames the visual tracker cannot place it: maxShadowTrackingAge 51 ends it.
    for _ in 0..52 {
        tracker.step_with(&[], &mut visual).expect("infallible");
    }
    assert_eq!(visual.forgotten, vec![1]);
    assert_eq!(tracker.live(), 0);
}

#[test]
fn the_response_map_is_a_peak_ratio_that_falls_with_distance() {
    let map = sharp();
    assert!((map.similarity_at(0.0, 0.0) - 1.0).abs() < 1e-6);
    assert!((map.similarity_at(2.0, 0.0) - 0.5).abs() < 1e-6);
    assert_eq!(map.similarity_at(8.0, 0.0), 0.0);
    // Outside the map's span.
    assert_eq!(map.similarity_at(40.0, 0.0), 0.0);
}
