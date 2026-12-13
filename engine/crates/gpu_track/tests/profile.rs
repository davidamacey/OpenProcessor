//! The tracker profile file (plan 14 section 4.6): groups by class name, their tracker files, the refusals,
//! and the shipped profiles.

use std::path::{Path, PathBuf};

use gpu_track::config::{TrackerConfig, VisualTrackerType};
use gpu_track::kalman::EstimatorKind;
use gpu_track::profile::{Crop, Mode, ModeSettings, Profile, ProfileError, TrackingRules};

/// The shipped profiles' folder: the tracker files the inline profiles below point at.
fn shipped() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../frame_engine/configs/tracker")
}

fn research() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts/research/video/tracker_profiles")
}

fn parse(text: &str) -> Result<Profile, ProfileError> {
    Profile::parse(text, &shipped())
}

fn refusal(text: &str) -> String {
    parse(text)
        .expect_err("the profile must be refused")
        .to_string()
}

fn labels(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

const PERSON_CAR: &str = r#"
[[group]]
name = "person"
classes = ["person"]
mode = "cascade"
tracker = "default_group.yml"

[[group]]
name = "car"
classes = ["car", "bus"]
mode = "cascade"
tracker = "default_group.yml"

[[group]]
name = "default"
mode = "cascade"
tracker = "default_group.yml"
"#;

/// The same text with one more line in the first group.
fn with_line(line: &str) -> String {
    PERSON_CAR.replacen(
        "mode = \"cascade\"",
        &format!("mode = \"cascade\"\n{line}"),
        1,
    )
}

#[test]
fn a_profile_resolves_a_label_list_to_the_group_of_each_label() {
    let profile = parse(PERSON_CAR).unwrap();
    let names: Vec<_> = profile.groups().iter().map(|g| g.name.as_str()).collect();
    assert_eq!(names, ["person", "car", "default"]);

    let resolution = profile
        .resolve(&labels(&["person", "car", "dog", "bus"]))
        .unwrap();
    // person, car, then dog in no group (the default group), then bus in the car group
    assert_eq!(resolution.label_groups, [0, 1, 2, 1]);
    // no group names the face class, so faces go to the default group
    assert_eq!(resolution.face_group, 2);
    assert_eq!(profile.default_group().name, "default");
}

#[test]
fn a_group_that_names_face_takes_the_faces() {
    let text = format!(
        "{PERSON_CAR}\n[[group]]\nname = \"faces\"\nclasses = [\"face\"]\nmode = \"cascade\"\ntracker = \"default_group.yml\"\n"
    );
    let profile = parse(&text).unwrap();
    let resolution = profile.resolve(&labels(&["person"])).unwrap();
    assert_eq!(resolution.face_group, 3);
}

#[test]
fn a_detector_label_named_face_is_refused() {
    let profile = parse(PERSON_CAR).unwrap();
    let error = profile.resolve(&labels(&["person", "face"])).unwrap_err();
    assert!(error.to_string().contains("face"), "{error}");
}

#[test]
fn a_class_the_labels_lack_is_allowed() {
    let profile = parse(PERSON_CAR).unwrap();
    let resolution = profile.resolve(&labels(&["car"])).unwrap();
    assert_eq!(resolution.label_groups, [1]);
}

#[test]
fn a_class_in_two_groups_is_refused_naming_both() {
    let text = PERSON_CAR.replace(
        "classes = [\"car\", \"bus\"]",
        "classes = [\"car\", \"person\"]",
    );
    let message = refusal(&text);
    assert!(message.contains("person"), "{message}");
    assert!(
        message.contains("`car`") && message.contains("`person`"),
        "{message}"
    );
}

#[test]
fn a_class_twice_in_one_group_is_refused() {
    let text = PERSON_CAR.replace(
        "classes = [\"person\"]",
        "classes = [\"person\", \"person\"]",
    );
    assert!(refusal(&text).contains("`person`"));
}

#[test]
fn a_profile_with_no_default_group_is_refused() {
    let text = PERSON_CAR.replace("name = \"default\"", "name = \"rest\"");
    let message = refusal(&text);
    assert!(message.contains("default"), "{message}");
}

#[test]
fn the_default_group_names_no_classes() {
    let text = PERSON_CAR.replace(
        "name = \"default\"",
        "name = \"default\"\nclasses = [\"dog\"]",
    );
    let message = refusal(&text);
    assert!(
        message.contains("`default`") && message.contains("classes"),
        "{message}"
    );
}

#[test]
fn two_groups_of_one_name_are_refused() {
    let text = PERSON_CAR.replace("name = \"car\"", "name = \"person\"");
    assert!(refusal(&text).contains("`person`"));
}

#[test]
fn an_unknown_mode_is_refused_naming_the_group() {
    let text = PERSON_CAR.replacen("mode = \"cascade\"", "mode = \"strongsort\"", 1);
    let message = refusal(&text);
    assert!(
        message.contains("`person`") && message.contains("strongsort"),
        "{message}"
    );
}

#[test]
fn an_unknown_field_is_refused_naming_the_group() {
    let message = refusal(&with_line("colour = \"red\""));
    assert!(
        message.contains("`person`") && message.contains("colour"),
        "{message}"
    );
}

#[test]
fn a_class_given_by_index_is_refused_naming_the_group() {
    let message = refusal(&with_line("class_ids = [0, 2]"));
    assert!(
        message.contains("`person`") && message.contains("name"),
        "{message}"
    );

    let numeric = PERSON_CAR.replacen("classes = [\"person\"]", "classes = [0]", 1);
    let message = refusal(&numeric);
    assert!(
        message.contains("`person`") && message.contains("name"),
        "{message}"
    );
}

#[test]
fn cascade_takes_no_mode_parameters() {
    let text = PERSON_CAR.replacen(
        "tracker = \"default_group.yml\"",
        "tracker = \"default_group.yml\"\nmode_params = { low = 0.1 }",
        1,
    );
    let message = refusal(&text);
    assert!(
        message.contains("`person`") && message.contains("mode_params"),
        "{message}"
    );
}

#[test]
fn a_crop_needs_an_encoder_and_a_rectangle_needs_a_size() {
    let message = refusal(&with_line("crop = \"squash\""));
    assert!(
        message.contains("`person`") && message.contains("reid"),
        "{message}"
    );

    let zero = with_line("reid = \"enc\"\ncrop = { rect = { height = 0, width = 192 } }");
    let message = refusal(&zero);
    assert!(
        message.contains("`person`") && message.contains("rect"),
        "{message}"
    );
}

/// A profile of one default group over a tracker file of its own, written next to the test's output;
/// `keep_aspect` is the file's `keepAspc`.
fn crop_profile(test: &str, keep_aspect: u8, group_lines: &str) -> Result<Profile, ProfileError> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("profile")
        .join(test);
    std::fs::create_dir_all(&dir).expect("the test folder is writable");
    let text = std::fs::read_to_string(shipped().join("default_group.yml"))
        .expect("the shipped group file is readable");
    let file = format!(
        "{text}\nReID:\n  reidType: 1\n  reidFeatureSize: 128\n  keepAspc: {keep_aspect}\n"
    );
    std::fs::write(dir.join("group.yml"), file).expect("the test file is writable");
    let profile = format!(
        "[[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"group.yml\"\n{group_lines}\n"
    );
    Profile::parse(&profile, &dir)
}

#[test]
fn the_crop_forms_parse() {
    let squash = crop_profile("squash", 0, "reid = \"enc\"\ncrop = \"squash\"").unwrap();
    assert_eq!(squash.groups()[0].crop, Crop::Squash);
    assert_eq!(squash.groups()[0].reid.as_deref(), Some("enc"));

    let rect = crop_profile(
        "rect",
        0,
        "reid = \"enc\"\ncrop = { rect = { height = 256, width = 192 } }",
    )
    .unwrap();
    assert_eq!(
        rect.groups()[0].crop,
        Crop::Rect {
            height: 256,
            width: 192
        }
    );

    let letterbox = crop_profile("letterbox", 1, "reid = \"enc\"\ncrop = \"letterbox\"").unwrap();
    assert_eq!(letterbox.groups()[0].crop, Crop::Letterbox);

    let plain = parse(&with_line("reid = \"enc\"")).unwrap();
    assert_eq!(plain.groups()[0].crop, Crop::BoxRule);
    assert_eq!(parse(PERSON_CAR).unwrap().groups()[0].reid, None);
}

#[test]
fn a_keep_aspect_that_contradicts_the_crop_is_refused_naming_both() {
    for (test, keep, crop) in [
        ("letterbox_squashed", 0, "crop = \"letterbox\""),
        ("squash_kept", 1, "crop = \"squash\""),
        (
            "rect_kept",
            1,
            "crop = { rect = { height = 256, width = 192 } }",
        ),
    ] {
        let error = crop_profile(test, keep, &format!("reid = \"enc\"\n{crop}\n"))
            .expect_err("the crop contradicts keepAspc")
            .to_string();
        assert!(
            error.contains("`default`") && error.contains("keepAspc") && error.contains("crop"),
            "{test}: {error}"
        );
    }
}

#[test]
fn the_librarys_own_crop_rule_takes_either_keep_aspect() {
    for keep in [0, 1] {
        let name = format!("box_rule_{keep}");
        crop_profile(&name, keep, "reid = \"enc\"\n").expect("the box rule has no keepAspc");
    }
}

#[test]
fn a_missing_or_absolute_tracker_file_is_refused_naming_the_group() {
    let missing = PERSON_CAR.replacen("default_group.yml", "nowhere.yml", 1);
    let message = refusal(&missing);
    assert!(
        message.contains("`person`") && message.contains("nowhere.yml"),
        "{message}"
    );

    let absolute = PERSON_CAR.replacen("default_group.yml", "/etc/hostname", 1);
    let message = refusal(&absolute);
    assert!(
        message.contains("`person`") && message.contains("relative"),
        "{message}"
    );
}

#[test]
fn a_tracker_file_that_does_not_parse_is_refused_naming_the_group() {
    // `README`-like text in place of a tracker file: the profile file itself is no tracker file
    let text = PERSON_CAR.replacen("default_group.yml", "default.toml", 1);
    let message = refusal(&text);
    assert!(
        message.contains("`person`") && message.contains("default.toml"),
        "{message}"
    );
}

#[test]
fn the_rules_are_part_of_the_group() {
    let bare = TrackerConfig::from_file(&shipped().join("default_group.yml")).unwrap();

    let adopted = parse(PERSON_CAR).unwrap();
    let t = &adopted.groups()[0].tracker;
    assert_eq!(adopted.groups()[0].rules, TrackingRules::Adopted);
    assert!(t.targets.age_skipped_frames);
    assert!(t.targets.recovery.by_overlap && t.targets.recovery.where_last_seen);

    let previous = parse(&with_line("rules = \"previous\"")).unwrap();
    assert_eq!(previous.groups()[0].rules, TrackingRules::Previous);
    assert_eq!(previous.groups()[0].tracker, bare);

    assert!(parse(&with_line("rules = \"sometimes\"")).is_err());
}

/// What `video/wiring.rs` `tracker_config` makes of the perf sample today.
fn todays_default() -> TrackerConfig {
    let text = include_str!("../../../video_engine/configs/tracker_nvdcf_perf.yml");
    let mut tracker = TrackerConfig::parse(text).expect("the perf sample parses");
    tracker.targets.age_skipped_frames = true;
    tracker.targets.recovery.by_overlap = true;
    tracker.targets.recovery.where_last_seen = true;
    tracker
}

const COCO: &str = "person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, \
fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, \
giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, \
baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, \
spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, \
potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, \
toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush";

#[test]
fn the_shipped_default_is_todays_values_in_one_group() {
    let profile = Profile::from_file(&shipped().join("default.toml")).unwrap();
    assert_eq!(profile.groups().len(), 1);
    let group = &profile.groups()[0];
    assert_eq!(group.name, "default");
    assert_eq!(group.mode, Mode::Cascade);
    assert_eq!(group.reid, None);
    assert_eq!(group.tracker, todays_default());
    assert_eq!(group.tracker.visual.tracker, VisualTrackerType::Dcf);

    let coco = labels(&COCO.split(", ").collect::<Vec<_>>());
    assert_eq!(coco.len(), 80);
    let resolution = profile.resolve(&coco).unwrap();
    assert!(resolution.label_groups.iter().all(|g| *g == 0));
    assert_eq!(resolution.face_group, 0);
}

#[test]
fn the_shipped_group_file_is_the_perf_sample() {
    let copy = TrackerConfig::from_file(&shipped().join("default_group.yml")).unwrap();
    let sample = include_str!("../../../video_engine/configs/tracker_nvdcf_perf.yml");
    assert_eq!(copy, TrackerConfig::parse(sample).unwrap());
}

#[test]
fn the_shipped_sort_profile_is_the_default_without_the_visual_tracker() {
    let profile = Profile::from_file(&shipped().join("sort.toml")).unwrap();
    let mut expected = todays_default();
    expected.visual.tracker = VisualTrackerType::None;
    assert_eq!(profile.groups().len(), 1);
    assert_eq!(profile.groups()[0].tracker, expected);
}

#[test]
fn the_shipped_previous_profile_is_the_file_alone() {
    let profile = Profile::from_file(&shipped().join("previous.toml")).unwrap();
    let sample = include_str!("../../../video_engine/configs/tracker_nvdcf_perf.yml");
    assert_eq!(
        profile.groups()[0].tracker,
        TrackerConfig::parse(sample).unwrap()
    );
    assert_eq!(profile.groups()[0].rules, TrackingRules::Previous);
}

fn research_profile(name: &str) -> Profile {
    Profile::from_file(&research().join(name)).expect("the research profile parses")
}

#[test]
fn arm_a1_is_the_default_values_split_by_group() {
    let profile = research_profile("groups_a0_values.toml");
    let names: Vec<_> = profile.groups().iter().map(|g| g.name.as_str()).collect();
    assert_eq!(
        names,
        ["person", "vehicle", "long_vehicle", "face", "default"]
    );
    for group in profile.groups() {
        assert_eq!(group.tracker, todays_default(), "group {}", group.name);
    }
    let resolution = profile
        .resolve(&labels(&[
            "person",
            "car",
            "bus",
            "motorcycle",
            "truck",
            "dog",
        ]))
        .unwrap();
    assert_eq!(resolution.label_groups, [0, 1, 2, 1, 2, 4]);
    assert_eq!(resolution.face_group, 3);
}

#[test]
fn arm_a2_gives_each_group_its_own_motion_model() {
    let profile = research_profile("groups_tuned.toml");
    let kind = |name: &str| {
        let group = profile.groups().iter().find(|g| g.name == name).unwrap();
        group.tracker.estimator.kind()
    };
    assert_eq!(kind("person"), EstimatorKind::RegularAspect);
    assert_eq!(kind("vehicle"), EstimatorKind::RegularAspect);
    assert_eq!(kind("long_vehicle"), EstimatorKind::Regular);
    assert_eq!(kind("face"), EstimatorKind::Simple);
    assert_eq!(kind("default"), EstimatorKind::Simple);
    let long = profile
        .groups()
        .iter()
        .find(|g| g.name == "long_vehicle")
        .unwrap();
    let person = profile
        .groups()
        .iter()
        .find(|g| g.name == "person")
        .unwrap();
    let (long_noise, person_noise) = (
        long.tracker.estimator.height_noise().unwrap(),
        person.tracker.estimator.height_noise().unwrap(),
    );
    assert!(long_noise.vel > person_noise.vel);
    // everything but the filter is A0's
    let mut as_a0 = person.tracker.clone();
    as_a0.estimator = todays_default().estimator;
    assert_eq!(as_a0, todays_default());
}

#[test]
fn the_reassociation_arms_load_and_switch_on_what_the_plan_says() {
    use gpu_track::config::ReidType;
    // (profile, ReID of the groups that have one, a visual tracker)
    let arms = [
        ("groups_tuned_motion_reassoc.toml", ReidType::Dummy, true),
        ("parity_reassoc_reid.toml", ReidType::Reassociation, true),
        ("parity_reid_in_association.toml", ReidType::Both, true),
        ("no_dcf_motion_only.toml", ReidType::Dummy, false),
        ("no_dcf_reid.toml", ReidType::Reassociation, false),
    ];
    for (file, reid_type, visual) in arms {
        let profile = research_profile(file);
        let names: Vec<_> = profile.groups().iter().map(|g| g.name.as_str()).collect();
        assert_eq!(
            names,
            ["person", "vehicle", "long_vehicle", "face", "default"],
            "{file}"
        );
        for group in profile.groups() {
            let t = &group.tracker;
            // The default group keeps A0's values: no re-association there.
            let tracked = group.name != "default";
            assert_eq!(
                t.trajectory.enable_reassoc, tracked,
                "{file} {}",
                group.name
            );
            let expected = if tracked { reid_type } else { ReidType::Dummy };
            assert_eq!(t.reid.reid_type, expected, "{file} {}", group.name);
            assert_eq!(
                group.reid.is_some(),
                expected.is_on(),
                "{file} {}",
                group.name
            );
            if tracked {
                assert_eq!(
                    t.visual.tracker == VisualTrackerType::None,
                    !visual,
                    "{file} {}",
                    group.name
                );
                // Held tracklets and shadow tracking both end before the video service's safety net.
                t.check_expiry(gpu_track::lifecycle::TRACK_EXPIRY_FRAMES)
                    .expect("the expiry net outlasts the re-association window");
            }
        }
        if reid_type.is_on() {
            let size = |name: &str| {
                profile
                    .groups()
                    .iter()
                    .find(|g| g.name == name)
                    .map(|g| (g.reid.clone().unwrap(), g.tracker.reid.feature_size))
                    .unwrap()
            };
            assert_eq!(
                size("person"),
                ("pe_crop_encoder".to_owned(), 1024),
                "{file}"
            );
            assert_eq!(
                size("face"),
                ("arcface_w600k_r50".to_owned(), 512),
                "{file}"
            );
        }
    }
}

#[test]
fn the_association_arm_adds_the_appearance_term_the_others_leave_out() {
    let weight = |file: &str| {
        research_profile(file)
            .groups()
            .iter()
            .find(|g| g.name == "person")
            .map(|g| g.tracker.association.weight_reid_similarity)
            .unwrap()
    };
    assert!(weight("parity_reid_in_association.toml") > 0.0);
    assert!(weight("parity_reassoc_reid.toml").abs() < f32::EPSILON);
}

/// A one-group profile of `mode` over the shipped tracker file, plus `lines`.
fn single_group(mode: &str, lines: &str) -> String {
    format!(
        "[[group]]\nname = \"default\"\nmode = \"{mode}\"\ntracker = \"mode_test.yml\"\n{lines}\n"
    )
}

/// A tracker file the modes can run: the cascade, the aspect-ratio filter, no visual tracker,
/// `ReID` in the association (`reid_type` 1) or none (0).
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
  maxShadowTrackingAge: 30
  earlyTerminationAge: 1
DataAssociator:
  associationMatcherType: 1
  minMatchingScore4Overall: 0.3
  minMatchingScore4SizeSimilarity: 0.3
  minMatchingScore4Iou: 0.2
  matchingScoreWeight4SizeSimilarity: 0.2
  matchingScoreWeight4Iou: 0.4
{reid_scoring}  tentativeDetectorConfidence: 0.3
  minMatchingScore4TentativeIou: 0.5
{extra}StateEstimator:
  stateEstimatorType: 2
  useAspectRatio: 1
  noiseWeightVar4Loc: 0.05
  noiseWeightVar4Vel: 0.00625
ReID:
  reidType: {reid_type}
  reidFeatureSize: 4
  reidHistorySize: 5
",
        reid_scoring = if reid_type == 0 {
            ""
        } else {
            "  matchingScoreWeight4ReidSimilarity: 0.4\n"
        }
    )
}

fn mode_dir(test: &str, file: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("profile_modes")
        .join(test);
    std::fs::create_dir_all(&dir).expect("the test folder is writable");
    std::fs::write(dir.join("mode_test.yml"), file).expect("the test file is writable");
    dir
}

fn mode_profile(test: &str, file: &str, text: &str) -> Result<Profile, ProfileError> {
    Profile::parse(text, &mode_dir(test, file))
}

#[test]
fn the_three_modes_load_with_their_parameters_and_the_papers_defaults() {
    let bytetrack = mode_profile(
        "bytetrack",
        &mode_file(0, ""),
        &single_group(
            "bytetrack",
            "mode_params = { track_thresh = 0.4, new_track_thresh = 0.5 }",
        ),
    )
    .unwrap();
    let group = &bytetrack.groups()[0];
    assert_eq!(group.mode, Mode::ByteTrack);
    let ModeSettings::ByteTrack(params) = &group.settings else {
        panic!("{:?}", group.settings)
    };
    assert_eq!((params.track_thresh, params.new_track_thresh), (0.4, 0.5));
    assert_eq!(params.match_thresh, 0.8, "an unset key is the paper's");
    assert_eq!(
        params.lifecycle.max_shadow_tracking_age, 30,
        "the file's buffer"
    );

    let botsort = mode_profile(
        "botsort",
        &mode_file(1, ""),
        &single_group(
            "botsort",
            "reid = \"encoder\"\nmode_params = { appearance_thresh = 0.3 }",
        ),
    )
    .unwrap();
    let ModeSettings::BotSort(params) = &botsort.groups()[0].settings else {
        panic!()
    };
    assert_eq!(params.feature_dim, Some(4));
    assert_eq!(params.appearance_thresh, 0.3);
    assert_eq!(params.proximity_thresh, 0.5);

    let deepsort = mode_profile(
        "deepsort",
        &mode_file(1, "  thresholdMahalanobis: 9.4877\n"),
        &single_group("deepsort", "reid = \"encoder\""),
    )
    .unwrap();
    let ModeSettings::DeepSort(params) = &deepsort.groups()[0].settings else {
        panic!()
    };
    assert_eq!(params.mahalanobis, Some(9.4877));
    assert_eq!((params.feature_dim, params.history), (4, 5));
}

#[test]
fn the_reid_tensor_switch_of_the_file_reaches_the_modes_settings() {
    let file = mode_file(1, "").replace(
        "reidHistorySize: 5\n",
        "reidHistorySize: 5\n  outputReidTensor: 1\n",
    );
    let botsort = mode_profile(
        "botsort",
        &file,
        &single_group("botsort", "reid = \"encoder\""),
    )
    .unwrap();
    let ModeSettings::BotSort(params) = &botsort.groups()[0].settings else {
        panic!()
    };
    assert!(params.output_tensor);
    let deepsort = mode_profile(
        "deepsort",
        &file,
        &single_group("deepsort", "reid = \"encoder\""),
    )
    .unwrap();
    let ModeSettings::DeepSort(params) = &deepsort.groups()[0].settings else {
        panic!()
    };
    assert!(params.output_tensor);
}

#[test]
fn a_mode_with_a_setting_it_cannot_use_is_refused_naming_the_group() {
    let refused = |test: &str, file: String, text: String, needle: &str| {
        let message = mode_profile(test, &file, &text)
            .expect_err("the profile must be refused")
            .to_string();
        assert!(
            message.contains("`default`") && message.contains(needle),
            "{test}: {message}"
        );
    };
    refused(
        "byte_reid",
        mode_file(0, ""),
        single_group("bytetrack", "reid = \"encoder\""),
        "ReID",
    );
    refused(
        "byte_dcf",
        include_str!("../../frame_engine/configs/tracker/default_group.yml").to_owned(),
        single_group("bytetrack", ""),
        "visual tracker",
    );
    refused(
        "deep_no_reid",
        mode_file(1, ""),
        single_group("deepsort", ""),
        "ReID",
    );
    refused(
        "deep_dummy_type",
        mode_file(0, ""),
        single_group("deepsort", "reid = \"encoder\""),
        "reidType",
    );
    refused(
        "deep_params",
        mode_file(1, ""),
        single_group("deepsort", "reid = \"encoder\"\nmode_params = { x = 1 }"),
        "mode_params",
    );
    refused(
        "byte_unknown_param",
        mode_file(0, ""),
        single_group("bytetrack", "mode_params = { alpha = 0.9 }"),
        "alpha",
    );
    refused(
        "byte_order",
        mode_file(0, ""),
        single_group("bytetrack", "mode_params = { track_thresh = 0.05 }"),
        "threshold",
    );
    refused(
        "byte_reassoc",
        mode_file(0, "TrajectoryManagement:\n  enableReAssoc: 1\n"),
        single_group("bytetrack", ""),
        "re-association",
    );
}

#[test]
fn the_research_mode_arms_load_in_their_modes_with_the_encoders_the_plan_names() {
    for (file, mode, encoder) in [
        ("deepsort.toml", Mode::DeepSort, true),
        ("bytetrack.toml", Mode::ByteTrack, false),
        ("botsort_no_reid.toml", Mode::BotSort, false),
        ("botsort.toml", Mode::BotSort, true),
    ] {
        let profile = research_profile(file);
        let names: Vec<_> = profile.groups().iter().map(|g| g.name.as_str()).collect();
        assert_eq!(
            names,
            ["person", "vehicle", "long_vehicle", "default"],
            "{file}"
        );
        for group in &profile.groups()[..3] {
            assert_eq!(group.mode, mode, "{file} {}", group.name);
            assert_eq!(group.reid.is_some(), encoder, "{file} {}", group.name);
            assert_eq!(group.tracker.targets.max_shadow_tracking_age, 30);
        }
        assert_eq!(profile.default_group().mode, Mode::Cascade, "{file}");
    }
}

// ---- the crop encoder of the track vectors (plan 14 section 4.8) ---------------------------------------

#[test]
fn a_profile_names_the_crop_encoder_the_track_vectors_are_made_in() {
    let text = format!("crop_encoder = \"pe_crop_encoder\"\n{PERSON_CAR}");
    assert_eq!(
        parse(&text).expect("parses").crop_encoder(),
        Some("pe_crop_encoder")
    );
    assert_eq!(parse(PERSON_CAR).expect("parses").crop_encoder(), None);
}

#[test]
fn a_crop_encoder_that_names_no_model_is_refused() {
    let why = refusal(&format!("crop_encoder = \" \"\n{PERSON_CAR}"));
    assert!(
        why.contains("crop_encoder") && why.contains("names no model"),
        "{why}"
    );
}
