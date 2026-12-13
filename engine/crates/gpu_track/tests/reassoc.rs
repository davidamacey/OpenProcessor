//! Target re-association (plan 14 section 4.2a) on synthetic scenes: a person walks right at 6.5 px per
//! detector frame, leaves for a while and comes back. Without re-association the person comes back
//! as a new target; with it, on the projected path, as the same one.
//!
//! Timeline of the scenes (detector frames): the person is seen on frames 0..12 and lost on frame 12;
//! with `maxShadowTrackingAge: 15` the tracker ends it on frame 27 and, with
//! `maxTrackletMatchingTimeSearchRange: 20`, holds its tracklet until frame 47; a person back on frame
//! 42 is validated (probation 2) on frame 44.

use gpu_track::BBox;
use gpu_track::appearance::Feature;
use gpu_track::config::TrackerConfig;
use gpu_track::sort::{Detection, FrameResult, SortTracker};

const SPEED: f32 = 6.5;
const LOST_AT: usize = 12;

fn config(reassoc: bool, reid_type: u32) -> TrackerConfig {
    config_with(reassoc, reid_type, "")
}

fn config_with(reassoc: bool, reid_type: u32, trajectory: &str) -> TrackerConfig {
    let reid = if reid_type == 0 {
        String::new()
    } else {
        format!(
            "ReID:\n  reidType: {reid_type}\n  reidFeatureSize: 4\n  reidHistorySize: 10\n  outputReidTensor: 1\n"
        )
    };
    TrackerConfig::parse(&format!(
        "%YAML:1.0
BaseConfig:
  minDetectorConfidence: 0.05
  checkClassMatch: 1
TargetManagement:
  maxTargetsPerStream: 50
  minIouDiff4NewTarget: 0.7
  probationAge: 2
  maxShadowTrackingAge: 15
  earlyTerminationAge: 1
DataAssociator:
  associationMatcherType: 1
  minMatchingScore4Overall: 0.3
  minMatchingScore4SizeSimilarity: 0.3
  minMatchingScore4Iou: 0.2
  matchingScoreWeight4SizeSimilarity: 0.4
  matchingScoreWeight4Iou: 0.6
  tentativeDetectorConfidence: 0.3
  minMatchingScore4TentativeIou: 0.5
StateEstimator:
  stateEstimatorType: 1
{reid}TrajectoryManagement:
  enableReAssoc: {}
  minTrajectoryLength4Projection: 8
  prepLength4TrajectoryProjection: 6
  trajectoryProjectionLength: 60
  minTrackletMatchingScore: 0.4
  minMatchingScore4Overall: 0.3
  minMatchingScore4ReidSimilarity: 0.8
  maxAngle4TrackletMatching: 40
  maxTrackletMatchingTimeSearchRange: 20
{trajectory}",
        u8::from(reassoc)
    ))
    .expect("the test configuration parses")
}

const A: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
const B: [f32; 4] = [0.0, 1.0, 0.0, 0.0];

/// What one object is on one frame.
#[derive(Clone, Copy)]
struct Obj {
    bbox: BBox,
    class: i32,
    feature: Option<[f32; 4]>,
}

/// The person at `frame` on the line `y = 200`.
fn walker(frame: usize, feature: Option<[f32; 4]>) -> Obj {
    Obj {
        bbox: BBox::new(100.0 + SPEED * frame as f32, 200.0, 50.0, 100.0),
        class: 0,
        feature,
    }
}

/// The person back on `frame` moving off the line at `degrees` below it, from where the line is on `back`.
fn returned(frame: usize, back: usize, degrees: f32, feature: Option<[f32; 4]>) -> Obj {
    let step = (frame - back) as f32 * SPEED;
    let (sin, cos) = degrees.to_radians().sin_cos();
    Obj {
        bbox: BBox::new(
            100.0 + SPEED * back as f32 + step * cos,
            200.0 - step * sin,
            50.0,
            100.0,
        ),
        class: 0,
        feature,
    }
}

struct Scene {
    tracker: SortTracker,
    frames: Vec<FrameResult>,
}

impl Scene {
    fn new(config: TrackerConfig) -> Self {
        Self {
            tracker: SortTracker::new(config),
            frames: Vec::new(),
        }
    }

    fn step(&mut self, objects: &[Obj]) {
        let detections: Vec<Detection> = objects
            .iter()
            .map(|o| Detection {
                bbox: o.bbox,
                class_id: o.class,
                confidence: 0.9,
            })
            .collect();
        let features: Vec<Option<Feature>> = objects
            .iter()
            .map(|o| {
                o.feature
                    .map(|f| Feature::new(f.to_vec(), 4).expect("a test feature is valid"))
            })
            .collect();
        let result = self
            .tracker
            .step_features(&detections, &features)
            .expect("the features fit the configuration");
        self.frames.push(result);
    }

    /// Plays frames until `end`, asking `who` what is in each (nothing: an empty frame).
    fn play(&mut self, end: usize, who: impl Fn(usize) -> Option<Obj>) {
        while self.frames.len() < end {
            let objects: Vec<Obj> = who(self.frames.len()).into_iter().collect();
            self.step(&objects);
        }
    }

    fn reported(&self) -> Vec<(usize, u64)> {
        self.frames
            .iter()
            .enumerate()
            .flat_map(|(f, r)| r.reports.iter().map(move |t| (f, t.id)))
            .collect()
    }

    fn ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.reported().into_iter().map(|(_, id)| id).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn terminated(&self) -> Vec<(usize, u64)> {
        self.frames
            .iter()
            .enumerate()
            .flat_map(|(f, r)| r.terminated.iter().map(move |&id| (f, id)))
            .collect()
    }
}

/// The person is seen on `0..LOST_AT`, away until `back`, then comes back by `how` for 10 frames.
fn gap_scene(
    config: TrackerConfig,
    seen: Option<[f32; 4]>,
    back: usize,
    how: impl Fn(usize) -> Obj,
) -> Scene {
    let mut scene = Scene::new(config);
    scene.play(LOST_AT, |f| Some(walker(f, seen)));
    scene.play(back, |_| None);
    scene.play(back + 10, |f| Some(how(f)));
    scene
}

fn back_on_the_path(back: usize, feature: Option<[f32; 4]>) -> impl Fn(usize) -> Obj {
    move |f| returned(f, back, 0.0, feature)
}

#[test]
fn a_target_lost_for_30_frames_that_reappears_on_its_path_with_the_same_feature_keeps_its_id() {
    let scene = gap_scene(config(true, 2), Some(A), 42, back_on_the_path(42, Some(A)));
    assert_eq!(scene.ids(), vec![1], "{:?}", scene.reported());
    // Reported again from the frame it is validated on, and its feature comes out under the old id.
    let back: Vec<usize> = scene
        .reported()
        .into_iter()
        .filter(|&(f, _)| f >= LOST_AT)
        .map(|(f, _)| f)
        .collect();
    assert_eq!(back.first(), Some(&44));
    assert!(scene.frames[44].features.iter().any(|(id, _)| *id == 1));
    assert!(scene.terminated().is_empty(), "{:?}", scene.terminated());
}

#[test]
fn a_reappearing_target_with_another_feature_is_a_new_target() {
    let scene = gap_scene(config(true, 2), Some(A), 42, back_on_the_path(42, Some(B)));
    assert_eq!(scene.ids(), vec![1, 2]);
    // The target the tracker ended is reported ended when its tracklet leaves the store.
    assert_eq!(scene.terminated(), vec![(47, 1)]);
}

#[test]
fn the_same_scene_without_the_switch_gives_a_new_id() {
    // Guard: the configuration with enableReAssoc 0 is what it was.
    for reid_type in [0, 1] {
        let scene = gap_scene(
            config(false, reid_type),
            None,
            42,
            back_on_the_path(42, None),
        );
        assert_eq!(scene.ids(), vec![1, 2], "reidType {reid_type}");
        assert_eq!(scene.terminated(), vec![(27, 1)], "reidType {reid_type}");
    }
}

#[test]
fn motion_only_reassociation_finds_a_target_on_its_path() {
    let scene = gap_scene(config(true, 0), None, 42, back_on_the_path(42, None));
    assert_eq!(scene.ids(), vec![1], "{:?}", scene.reported());
    assert!(scene.terminated().is_empty());
}

#[test]
fn motion_only_reassociation_stops_at_the_angle_floor() {
    // maxAngle4TrackletMatching is 40: 30 degrees off the projected line is taken, 60 is not, though the
    // boxes of the first frames still overlap the projection.
    let on = |degrees| {
        gap_scene(config(true, 0), None, 42, move |f| {
            returned(f, 42, degrees, None)
        })
    };
    assert_eq!(on(30.0).ids(), vec![1]);
    assert_eq!(on(60.0).ids(), vec![1, 2]);
}

#[test]
fn appearance_alone_does_not_reassociate_a_target_that_comes_back_elsewhere() {
    // The same feature, but not on the path: a cut (somewhere else, standing) and a re-entry at the other
    // edge (opposite direction). The motion floors hold first.
    let cut = gap_scene(config(true, 2), Some(A), 42, |f| Obj {
        bbox: BBox::new(900.0, 400.0 - (f - 42) as f32, 50.0, 100.0),
        class: 0,
        feature: Some(A),
    });
    assert_eq!(cut.ids(), vec![1, 2], "a cut");
    let opposite = gap_scene(config(true, 2), Some(A), 42, |f| Obj {
        bbox: BBox::new(373.0 - (f - 42) as f32 * SPEED, 200.0, 50.0, 100.0),
        class: 0,
        feature: Some(A),
    });
    assert_eq!(opposite.ids(), vec![1, 2], "a re-entry");
}

#[test]
fn a_target_too_young_to_project_is_not_reassociated() {
    // Seen on 0..6 only: length 7 at its loss, minTrajectoryLength4Projection is 8.
    let mut scene = Scene::new(config(true, 0));
    scene.play(6, |f| Some(walker(f, None)));
    scene.play(36, |_| None);
    scene.play(46, |f| Some(returned(f, 36, 0.0, None)));
    assert_eq!(scene.ids(), vec![1, 2]);
}

#[test]
fn a_tracklet_is_not_kept_past_the_search_range() {
    // Back on frame 57: the target ended on 27 and its tracklet left the store on 47.
    let scene = gap_scene(config(true, 0), None, 57, back_on_the_path(57, None));
    assert_eq!(scene.ids(), vec![1, 2]);
    assert_eq!(scene.terminated(), vec![(47, 1)]);
}

#[test]
fn a_target_of_another_class_does_not_take_a_tracklet() {
    let scene = gap_scene(config(true, 0), None, 42, |f| Obj {
        class: 1,
        ..returned(f, 42, 0.0, None)
    });
    assert_eq!(scene.ids(), vec![1, 2]);
}

#[test]
fn a_target_that_ends_is_reported_ended_when_its_tracklet_leaves_the_store() {
    // Nobody comes back: without the switch the end is reported on frame 27, with it 20 frames later.
    let run = |reassoc| {
        let mut scene = Scene::new(config(reassoc, 0));
        scene.play(LOST_AT, |f| Some(walker(f, None)));
        scene.play(60, |_| None);
        scene.terminated()
    };
    assert_eq!(run(false), vec![(27, 1)]);
    assert_eq!(run(true), vec![(47, 1)]);
}

#[test]
fn a_released_target_reports_the_summary_of_its_appearance() {
    let mut scene = Scene::new(config(true, 2));
    scene.play(LOST_AT, |f| Some(walker(f, Some(A))));
    scene.play(60, |_| None);
    let frame = &scene.frames[47];
    assert_eq!(frame.terminated, vec![1]);
    assert_eq!(frame.ended_appearance.len(), 1);
    assert_eq!(frame.ended_appearance[0].0, 1);
}

#[test]
fn a_target_found_again_by_the_detector_drops_its_tracklet() {
    // Back on the path after 5 frames (inside the shadow age): the cascade takes it, no tracklet stays, and
    // when it is lost for good later the end is reported once, 20 frames after it ends.
    let mut scene = Scene::new(config(true, 0));
    scene.play(LOST_AT, |f| Some(walker(f, None)));
    scene.play(LOST_AT + 5, |_| None);
    scene.play(30, |f| Some(walker(f, None)));
    scene.play(80, |_| None);
    assert_eq!(scene.ids(), vec![1]);
    // Lost again on frame 30, ended on 45 (shadow age 15), released on 65.
    assert_eq!(scene.terminated(), vec![(65, 1)]);
}

#[test]
fn fusing_with_a_target_still_in_shadow_tracking_removes_it() {
    // The person walks slowly, then fast, and is lost: the tracker's own prediction (a long-run velocity)
    // falls behind where the fast walk leads, so the person returns beyond the shadow target's reach, on the
    // projection of the recent line.
    let at = |f: usize| {
        let slow = f.min(20) as f32 * 2.0;
        let fast = f.saturating_sub(20) as f32 * 12.0;
        100.0 + slow + fast
    };
    let obj = |f: usize| Obj {
        bbox: BBox::new(at(f), 200.0, 50.0, 100.0),
        class: 0,
        feature: None,
    };
    let mut scene = Scene::new(config(true, 0));
    scene.play(26, |f| Some(obj(f)));
    scene.play(37, |_| None);
    scene.play(39, |f| Some(obj(f)));
    // The shadow target (it ends on frame 41) and the newcomer on probation.
    assert_eq!(scene.tracker.live(), 2);
    scene.play(46, |f| Some(obj(f)));
    assert_eq!(scene.ids(), vec![1], "{:?}", scene.reported());
    assert_eq!(scene.tracker.live(), 1);
    assert!(scene.terminated().is_empty());
}
