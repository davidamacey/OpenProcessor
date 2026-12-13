//! Class groups, one tracker per group, one id space (plan 14 section 4.6): routing by class name,
//! each group's own settings, ids across groups, the expiry check per group, and the merged frame.

use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;

use gpu_track::BBox;
use gpu_track::appearance::Feature;
use gpu_track::classes::{ClassStepError, ClassTrackers, ClassesError, FrameInputError};
use gpu_track::config::TrackerConfig;
use gpu_track::ids::IdSource;
use gpu_track::profile::Profile;
use gpu_track::sort::{Detection, FrameResult, SortTracker};
use gpu_track::visual::{Localization, NoVisual, Visual};

/// The classes of the detector the tests stand in for: person is class 0, car class 1; the face class
/// follows them.
const PERSON: i32 = 0;
const CAR: i32 = 1;
const FACE: i32 = 2;

fn labels() -> Vec<String> {
    vec!["person".to_owned(), "car".to_owned()]
}

/// A tracker file: `probation` frames of probation, `max_targets` targets, `reid` the `ReID` group.
fn tracker_file(probation: u32, max_targets: u32, reid: &str) -> String {
    format!(
        "%YAML:1.0
BaseConfig:
  minDetectorConfidence: 0.05
  checkClassMatch: 1
TargetManagement:
  maxTargetsPerStream: {max_targets}
  minIouDiff4NewTarget: 0.7
  probationAge: {probation}
  maxShadowTrackingAge: 3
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
{reid}StateEstimator:
  stateEstimatorType: 1
"
    )
}

const REID_ON: &str = "ReID:
  reidType: 1
  reidFeatureSize: 2
  reidHistorySize: 4
  keepAspc: 0
";

/// Writes the tracker files into a folder of its own and reads the profile over them.
fn profile(test: &str, files: &[(&str, String)], text: &str) -> Profile {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("classes")
        .join(test);
    std::fs::create_dir_all(&dir).expect("the test folder is writable");
    for (name, body) in files {
        std::fs::write(dir.join(name), body).expect("the test file is writable");
    }
    Profile::parse(text, &dir).expect("the test profile parses")
}

/// A person group, a car group and a default group, each with its own tracker file.
fn three_groups(test: &str, person: &str, car: &str, default: &str) -> ClassTrackers {
    let text = "
[[group]]
name = \"person\"
classes = [\"person\"]
mode = \"cascade\"
tracker = \"person.yml\"

[[group]]
name = \"car\"
classes = [\"car\"]
mode = \"cascade\"
tracker = \"car.yml\"

[[group]]
name = \"default\"
mode = \"cascade\"
tracker = \"default.yml\"
";
    let files = [
        ("person.yml", person.to_owned()),
        ("car.yml", car.to_owned()),
        ("default.yml", default.to_owned()),
    ];
    let profile = profile(test, &files, text);
    ClassTrackers::new(&profile, &labels(), FACE).expect("the groups resolve")
}

fn det(left: f32, top: f32, class_id: i32) -> Detection {
    Detection {
        bbox: BBox::new(left, top, 50.0, 100.0),
        class_id,
        confidence: 0.9,
    }
}

fn ids(result: &FrameResult) -> Vec<u64> {
    result.reports.iter().map(|r| r.id).collect()
}

fn step(trackers: &mut ClassTrackers, detections: &[Detection]) -> FrameResult {
    trackers
        .step_classes(detections, |_| true)
        .expect("the frame is routable")
}

/// A person and a car standing still, at the same box.
fn pair() -> [Detection; 2] {
    [det(100.0, 100.0, PERSON), det(400.0, 100.0, CAR)]
}

#[test]
fn a_person_and_a_car_are_confirmed_after_their_own_probation_ages() {
    let plain = tracker_file(1, 150, "");
    let slow = tracker_file(4, 150, "");
    let mut trackers = three_groups("probation", &plain, &slow, &plain);
    let scene = pair();
    let mut seen: Vec<(Vec<i32>, u64)> = Vec::new();
    for frame in 1..=6u64 {
        let result = step(&mut trackers, &scene);
        seen.push((result.reports.iter().map(|r| r.class_id).collect(), frame));
    }
    // The person is reported from the second frame (probationAge 1), the car from the fifth (4).
    let first = |class: i32| {
        seen.iter()
            .find(|(classes, _)| classes.contains(&class))
            .map(|(_, frame)| *frame)
    };
    assert_eq!(first(PERSON), Some(2), "{seen:?}");
    assert_eq!(first(CAR), Some(5), "{seen:?}");
}

#[test]
fn ids_are_unique_and_increase_across_groups() {
    let file = tracker_file(1, 150, "");
    let mut trackers = three_groups("ids", &file, &file, &file);
    // Every second frame a new person and a new car join the scene, far from the others.
    let mut by_class: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
    let mut order = Vec::new();
    for frame in 0..10 {
        let mut scene = Vec::new();
        for i in 0..=(frame / 2) {
            let x = 100.0 + 150.0 * i as f32;
            scene.push(det(x, 100.0, PERSON));
            scene.push(det(x, 400.0, CAR));
        }
        for report in step(&mut trackers, &scene).reports {
            let list = &mut by_class[report.class_id as usize];
            if !list.contains(&report.id) {
                list.push(report.id);
                order.push(report.id);
            }
        }
    }
    // Five people and five cars: ten ids, none shared, drawn from one counter (1 to 10), and each
    // group's ids rise in the order its targets were made.
    let mut all: Vec<u64> = by_class.concat();
    all.sort_unstable();
    assert_eq!(all, (1..=10).collect::<Vec<u64>>(), "{by_class:?}");
    for list in &by_class {
        assert!(list.windows(2).all(|w| w[0] < w[1]), "{list:?}");
    }
}

#[test]
fn the_merged_report_is_in_id_order_with_detection_indices_of_the_whole_frame() {
    let file = tracker_file(1, 150, "");
    let mut trackers = three_groups("order", &file, &file, &file);
    // The car is detection 0 and the person detection 1, so the groups see them in the other order.
    let scene = [det(400.0, 100.0, CAR), det(100.0, 100.0, PERSON)];
    let mut last = FrameResult::default();
    for _ in 0..3 {
        last = step(&mut trackers, &scene);
    }
    let got = ids(&last);
    assert_eq!(got.len(), 2);
    assert!(got[0] < got[1], "{got:?}");
    for report in &last.reports {
        let index = report.detection.expect("both targets matched");
        assert_eq!(scene[index].class_id, report.class_id);
    }
}

#[test]
fn the_target_cap_is_per_group() {
    let capped = tracker_file(1, 1, "");
    let open = tracker_file(1, 150, "");
    let mut trackers = three_groups("cap", &capped, &open, &open);
    let scene = [
        det(100.0, 100.0, PERSON),
        det(400.0, 100.0, PERSON),
        det(100.0, 400.0, CAR),
        det(400.0, 400.0, CAR),
    ];
    step(&mut trackers, &scene);
    let result = step(&mut trackers, &scene);
    let classes: Vec<i32> = result.reports.iter().map(|r| r.class_id).collect();
    assert_eq!(
        classes.iter().filter(|&&c| c == PERSON).count(),
        1,
        "{classes:?}"
    );
    assert_eq!(
        classes.iter().filter(|&&c| c == CAR).count(),
        2,
        "{classes:?}"
    );
}

#[test]
fn a_class_in_no_group_and_the_faces_go_to_the_right_group() {
    let file = tracker_file(1, 150, "");
    let text = "
[[group]]
name = \"faces\"
classes = [\"face\"]
mode = \"cascade\"
tracker = \"faces.yml\"

[[group]]
name = \"default\"
mode = \"cascade\"
tracker = \"default.yml\"
";
    let profile = profile(
        "faces",
        &[
            ("faces.yml", tracker_file(3, 150, "")),
            ("default.yml", file),
        ],
        text,
    );
    let mut trackers = ClassTrackers::new(&profile, &labels(), FACE).unwrap();
    // A car (default group, probation 1) and a face (its own group, probation 3).
    let scene = [det(100.0, 100.0, CAR), det(400.0, 100.0, FACE)];
    let mut first_car = None;
    let mut first_face = None;
    for frame in 1..=6u64 {
        let result = step(&mut trackers, &scene);
        for report in &result.reports {
            let slot = if report.class_id == CAR {
                &mut first_car
            } else {
                &mut first_face
            };
            slot.get_or_insert(frame);
        }
    }
    assert_eq!((first_car, first_face), (Some(2), Some(4)));
}

#[test]
fn a_detection_of_a_class_no_one_has_is_refused_before_anything_moves() {
    let file = tracker_file(1, 150, "");
    let mut trackers = three_groups("unknown", &file, &file, &file);
    let scene = [det(100.0, 100.0, PERSON), det(400.0, 100.0, 9)];
    let error = trackers.step_classes(&scene, |_| true).unwrap_err();
    assert!(
        matches!(error, FrameInputError::UnknownClass { class_id: 9, .. }),
        "{error}"
    );
    assert_eq!(trackers.live(), 0);
}

#[test]
fn a_face_class_that_collides_with_a_detector_class_is_refused() {
    let file = tracker_file(1, 150, "");
    let profile = profile(
        "collide",
        &[("default.yml", file)],
        "[[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"default.yml\"\n",
    );
    for face in [1, -1] {
        let error = ClassTrackers::new(&profile, &labels(), face).unwrap_err();
        assert!(matches!(error, ClassesError::FaceClass { .. }), "{error}");
    }
}

#[test]
fn the_expiry_check_names_the_group_whose_shadow_age_it_does_not_exceed() {
    let short = tracker_file(1, 150, "");
    let long = short.replace("maxShadowTrackingAge: 3", "maxShadowTrackingAge: 60");
    let trackers = three_groups("expiry", &short, &long, &short);
    trackers.check_expiry(61).expect("above every shadow age");
    let error = trackers.check_expiry(30).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("`car`"), "{message}");
    assert!(!message.contains("`person`"), "{message}");
}

#[test]
fn a_group_with_appearance_and_one_without_step_together() {
    let with = tracker_file(1, 150, REID_ON);
    let without = tracker_file(1, 150, "");
    let mut trackers = three_groups("together", &with, &without, &without);
    let feature = |x: f32, y: f32| Some(Feature::new(vec![x, y], 2).unwrap());
    let scene = pair();
    let mut last = FrameResult::default();
    for _ in 0..3 {
        // The car's detection has no feature; the person's has one.
        last = trackers
            .step_with(
                &scene,
                vec![feature(1.0, 0.0), None],
                |_| true,
                &mut none_visuals(3),
            )
            .expect("the person's group takes its feature");
    }
    assert_eq!(last.reports.len(), 2);
    // A feature for the car, whose group has no appearance, is refused and nothing moves.
    let live = trackers.live();
    let error = trackers
        .step_with(
            &scene,
            vec![feature(1.0, 0.0), feature(0.0, 1.0)],
            |_| true,
            &mut none_visuals(3),
        )
        .unwrap_err();
    assert!(
        matches!(&error, ClassStepError::Input(FrameInputError::Group { group, .. }) if group == "car"),
        "{error:?}"
    );
    assert_eq!(trackers.live(), live);
}

fn none_visuals(groups: usize) -> Vec<Option<Scripted>> {
    (0..groups).map(|_| None).collect()
}

/// A visual tracker that answers every target with the same shift, and counts what it was shown.
#[derive(Default)]
struct Scripted {
    localized: usize,
    learned: usize,
    forgotten: usize,
}

impl Visual for Scripted {
    type Error = Infallible;

    fn localize(
        &mut self,
        targets: &[(u64, BBox)],
    ) -> Result<Vec<Option<Localization>>, Infallible> {
        self.localized += targets.len();
        Ok(vec![None; targets.len()])
    }

    fn learn(&mut self, targets: &[(u64, BBox)]) -> Result<(), Infallible> {
        self.learned += targets.len();
        Ok(())
    }

    fn forget(&mut self, ids: &[u64]) {
        self.forgotten += ids.len();
    }
}

#[test]
fn each_group_has_its_own_visual_tracker_and_one_without_is_allowed() {
    let file = tracker_file(1, 150, "");
    let mut trackers = three_groups("visual", &file, &file, &file);
    let mut visuals = vec![Some(Scripted::default()), None, Some(Scripted::default())];
    let scene = pair();
    for _ in 0..3 {
        trackers
            .step_with(&scene, vec![None, None], |_| true, &mut visuals)
            .unwrap();
    }
    let [person, car, default] = &visuals[..] else {
        panic!("three groups")
    };
    assert!(car.is_none());
    // The person group's filter saw only the person; the default group saw nothing.
    assert!(person.as_ref().unwrap().learned >= 3);
    assert_eq!(default.as_ref().unwrap().localized, 0);
    assert_eq!(default.as_ref().unwrap().learned, 0);

    let wrong = trackers
        .step_with(&scene, vec![None, None], |_| true, &mut visuals[..2])
        .unwrap_err();
    assert!(matches!(
        wrong,
        ClassStepError::Input(FrameInputError::VisualCount { .. })
    ));
}

#[test]
fn frames_the_detector_skipped_move_every_group() {
    let file = tracker_file(1, 150, "");
    let mut trackers = three_groups("skipped", &file, &file, &file);
    let scene = pair();
    for _ in 0..3 {
        step(&mut trackers, &scene);
    }
    let result = trackers.step_predict_only();
    assert_eq!(result.reports.len(), 2);
    assert!(result.reports.iter().all(|r| r.detection.is_none()));
}

#[test]
fn trackers_that_share_an_id_source_never_repeat_an_id() {
    let config = TrackerConfig::parse(&tracker_file(1, 150, "")).unwrap();
    let source = Arc::new(IdSource::new());
    let mut a = SortTracker::with_ids(config.clone(), Arc::clone(&source));
    let mut b = SortTracker::with_ids(config, Arc::clone(&source));
    let scene = [det(100.0, 100.0, PERSON)];
    let mut got = Vec::new();
    for _ in 0..3 {
        got.extend(ids(&a.step(&scene)));
        got.extend(ids(&b.step(&scene)));
    }
    got.sort_unstable();
    got.dedup();
    // Each tracker made one target; they have the ids 1 and 2.
    assert_eq!(got, vec![1, 2]);
}

/// A tracker file the modes can run (the aspect-ratio filter, the cascade, no visual tracker).
fn mode_file(reid_type: u32, extra: &str) -> String {
    format!(
        "%YAML:1.0
BaseConfig:
  minDetectorConfidence: 0.05
  checkClassMatch: 1
TargetManagement:
  maxTargetsPerStream: 150
  minIouDiff4NewTarget: 0.7
  probationAge: 1
  maxShadowTrackingAge: 20
  earlyTerminationAge: 1
DataAssociator:
  associationMatcherType: 1
  minMatchingScore4Overall: 0.3
  minMatchingScore4SizeSimilarity: 0.3
  minMatchingScore4Iou: 0.2
  matchingScoreWeight4SizeSimilarity: 0.2
  matchingScoreWeight4Iou: 0.4
{reid_scoring}{extra}  tentativeDetectorConfidence: 0.3
  minMatchingScore4TentativeIou: 0.5
StateEstimator:
  stateEstimatorType: 2
  useAspectRatio: 1
  noiseWeightVar4Loc: 0.05
  noiseWeightVar4Vel: 0.00625
ReID:
  reidType: {reid_type}
  reidFeatureSize: 3
  reidHistorySize: 5
",
        reid_scoring = if reid_type == 0 {
            ""
        } else {
            "  matchingScoreWeight4ReidSimilarity: 0.4\n  minMatchingScore4ReidSimilarity: 0.5\n"
        }
    )
}

/// A person group in `mode` (with its tracker file) beside a cascade default group.
fn mode_trackers(test: &str, mode: &str, lines: &str, file: String) -> ClassTrackers {
    let text = format!(
        "
[[group]]
name = \"person\"
classes = [\"person\"]
mode = \"{mode}\"
tracker = \"person.yml\"
{lines}

[[group]]
name = \"default\"
mode = \"cascade\"
tracker = \"default.yml\"
"
    );
    let files = [
        ("person.yml", file),
        ("default.yml", tracker_file(1, 150, "")),
    ];
    let profile = profile(test, &files, &text);
    ClassTrackers::new(&profile, &labels(), FACE).expect("the groups resolve")
}

fn feature(cosine_to_x: f32) -> Feature {
    let rest = (1.0 - cosine_to_x * cosine_to_x).sqrt();
    Feature::new(vec![cosine_to_x, rest, 0.0], 3).expect("a valid feature")
}

fn weak(left: f32, class_id: i32, confidence: f32) -> Detection {
    Detection {
        confidence,
        ..det(left, 100.0, class_id)
    }
}

#[test]
fn a_bytetrack_group_keeps_a_track_through_weak_detections_beside_a_cascade_group() {
    let mut trackers = mode_trackers("bytetrack", "bytetrack", "", mode_file(0, ""));
    let car = det(400.0, 100.0, CAR);
    let mut person_id = None;
    for _ in 0..4 {
        let result = step(&mut trackers, &[weak(100.0, PERSON, 0.9), car]);
        person_id = result
            .reports
            .iter()
            .find(|r| r.class_id == PERSON)
            .map(|r| r.id)
            .or(person_id);
    }
    let person_id = person_id.expect("the person is confirmed");
    // Its score drops under the confident threshold: the second pass keeps the track.
    for _ in 0..3 {
        let result = step(&mut trackers, &[weak(100.0, PERSON, 0.3), car]);
        let ids: Vec<u64> = result
            .reports
            .iter()
            .filter(|r| r.class_id == PERSON)
            .map(|r| r.id)
            .collect();
        assert_eq!(ids, [person_id]);
    }
    assert!(trackers.live() >= 2);
}

#[test]
fn a_deepsort_group_is_gated_by_the_files_mahalanobis_threshold() {
    let run = |test: &str, extra: &str| {
        let mut trackers =
            mode_trackers(test, "deepsort", "reid = \"encoder\"", mode_file(1, extra));
        let mut last = FrameResult::default();
        for _ in 0..6 {
            last = step_features(&mut trackers, &[det(100.0, 100.0, PERSON)]);
        }
        assert_eq!(ids(&last).len(), 1);
        // 30 px aside: overlap passes every floor, the distance is several noise widths.
        step_features(&mut trackers, &[det(130.0, 100.0, PERSON)])
    };
    assert!(
        run("deep_gated", "  thresholdMahalanobis: 9.4877\n")
            .reports
            .is_empty()
    );
    assert_eq!(run("deep_open", "").reports.len(), 1);
}

fn step_features(trackers: &mut ClassTrackers, detections: &[Detection]) -> FrameResult {
    let features = detections.iter().map(|_| Some(feature(1.0))).collect();
    let mut visuals: Vec<Option<NoVisual>> = vec![None, None];
    trackers
        .step_with(detections, features, |_| true, &mut visuals)
        .expect("the frame steps")
}
