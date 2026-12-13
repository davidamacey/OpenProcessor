use std::path::Path;

use gpu_track::config::TrackerConfig;
use gpu_track::profile::{Crop, Group};

use super::*;
use crate::geometry::letterbox_rect;

/// A tracker file with the appearance feature on: the encoder's output width, input and
/// normalisation as the keys state them.
fn tracker_yaml(
    size: u32,
    dims: &str,
    order: u32,
    color: u32,
    offsets: &str,
    scale: &str,
) -> String {
    format!(
        "%YAML:1.0
ReID:
  reidType: 1
  reidFeatureSize: {size}
  reidHistorySize: 4
  inferDims: {dims}
  inputOrder: {order}
  colorFormat: {color}
  offsets: {offsets}
  netScaleFactor: {scale}
  keepAspc: 0
"
    )
}

fn group(name: &str, classes: &[&str], crop: Crop, yaml: &str, reid: Option<&str>) -> Group {
    let base = crate::video::test_support::profile("")
        .default_group()
        .clone();
    Group {
        name: name.to_owned(),
        classes: classes.iter().map(|c| (*c).to_owned()).collect(),
        tracker: TrackerConfig::parse(yaml).expect("a tracker file"),
        reid: reid.map(str::to_owned),
        crop,
        ..base
    }
}

fn pe_facts(side: u32) -> EncoderFacts {
    EncoderFacts {
        kind: EncoderKind::Pe,
        input: (side, side),
        feature_size: 1024,
        max_batch: 32,
        normalisation: ([127.5; 3], [1.0 / 127.5; 3]),
        buckets: vec![(side, side), (256, 192)],
    }
}

fn pe_yaml() -> String {
    tracker_yaml(
        1024,
        "[3, 224, 224]",
        0,
        0,
        "[127.5, 127.5, 127.5]",
        "0.0078431373",
    )
}

fn vehicle(crop: Crop) -> Group {
    group(
        "vehicle",
        &["car"],
        crop,
        &pe_yaml(),
        Some("pe_crop_encoder"),
    )
}

fn subject(detection: usize, rect: [i64; 4]) -> Subject {
    Subject {
        detection,
        rect,
        landmarks: None,
    }
}

#[test]
fn a_box_rule_crop_is_the_photo_paths_crop_of_the_same_boxes() {
    let encoder = plan_group(&vehicle(Crop::BoxRule), &pe_facts(224)).expect("a plan");
    assert_eq!(encoder.cut, Cut::BoxRule);
    let rects = [[10, 20, 110, 60], [0, 0, 50, 200], [5, 5, 400, 380]];
    let subjects: Vec<Subject> = rects
        .iter()
        .enumerate()
        .map(|(i, r)| subject(i * 2, *r))
        .collect();
    let crops = encoder.crops(&subjects).expect("crops");
    let spec = CropEmbedSpec {
        model: "pe_crop_encoder".into(),
        size: 224,
        batch: 32,
        crop_recipe: "letterbox".into(),
        fill: 128,
    };
    let photo = embed::crop_plan(&spec, &[None], &rects, None, &[]).expect("the photo's plan");
    assert_eq!(crops.rows, [0, 2, 4], "the detections the rows are");
    assert_eq!(crops.calls.len(), photo.chunks.len());
    for (call, chunk) in crops.calls.iter().zip(&photo.chunks) {
        assert_eq!(call.input, chunk.input);
        assert_eq!(call.fill, chunk.fill);
        assert_eq!(call.cut, CallCut::Resamples(chunk.resamples.clone()));
    }
}

#[test]
fn crops_go_to_the_encoder_in_calls_of_its_batch() {
    let mut facts = pe_facts(224);
    facts.max_batch = 2;
    let encoder = plan_group(&vehicle(Crop::BoxRule), &facts).expect("a plan");
    let subjects: Vec<Subject> = (0..5).map(|i| subject(i, [0, 0, 40, 40])).collect();
    let crops = encoder.crops(&subjects).expect("crops");
    let sizes: Vec<i64> = crops.calls.iter().map(|c| c.input.shape[0]).collect();
    assert_eq!(sizes, [2, 2, 1]);
}

fn rect_facts() -> EncoderFacts {
    EncoderFacts {
        input: (256, 192),
        ..pe_facts(224)
    }
}

fn rect_group(crop: Crop) -> Group {
    group(
        "person",
        &["person"],
        crop,
        &tracker_yaml(
            1024,
            "[3, 256, 192]",
            0,
            0,
            "[127.5, 127.5, 127.5]",
            "0.0078431373",
        ),
        Some("pe_b16_crop_encoder"),
    )
}

#[test]
fn a_squash_stretches_the_box_over_the_rectangular_input_and_a_letterbox_keeps_its_aspect() {
    let squash = plan_group(&rect_group(Crop::Squash), &rect_facts()).expect("squash");
    let letterbox = plan_group(&rect_group(Crop::Letterbox), &rect_facts()).expect("letterbox");
    let subjects = [subject(0, [100, 100, 300, 140])];
    let CallCut::Resamples(squashed) = &squash.crops(&subjects).expect("crops").calls[0].cut else {
        panic!("resamples");
    };
    assert_eq!(squashed[0].size, [192, 256]);
    assert_eq!(squashed[0].window, [0, 0, 192, 256]);
    assert_eq!(squashed[0].dst_offset, 0);
    let call = &letterbox.crops(&subjects).expect("crops").calls[0];
    assert_eq!(call.input.shape, [1, 3, 256, 192]);
    let CallCut::Resamples(fitted) = &call.cut else {
        panic!("resamples");
    };
    let g = letterbox_rect(200, 40, 192, 256).expect("a fit");
    assert_eq!(fitted[0].size, [g.new_w, g.new_h]);
    assert!(g.new_h < 256, "the wide box leaves margin above and below");
    assert_eq!(
        fitted[0].dst_offset,
        usize::try_from(g.top * 192 + g.left).expect("offset")
    );
}

#[test]
fn a_rect_crop_needs_the_model_input_and_for_a_pe_tower_its_bucket() {
    let rect = Crop::Rect {
        height: 256,
        width: 192,
    };
    plan_group(&rect_group(rect), &rect_facts()).expect("the model is served at that bucket");
    let wrong_input = plan_group(&rect_group(rect), &pe_facts(224)).expect_err("a 224 square");
    assert!(
        wrong_input.contains("rect 256x192") && wrong_input.contains("224x224"),
        "{wrong_input}"
    );
    let mut no_bucket = rect_facts();
    no_bucket.buckets = vec![(224, 224)];
    let refused = plan_group(&rect_group(rect), &no_bucket).expect_err("no such bucket");
    assert!(
        refused.contains("pe_b16_crop_encoder")
            && refused.contains("256x192")
            && refused.contains("bucket"),
        "{refused}"
    );
}

#[test]
fn box_rule_is_the_photo_crop_for_a_square_library_encoder_only() {
    let err =
        plan_group(&rect_group(Crop::BoxRule), &rect_facts()).expect_err("a non-square input");
    assert!(err.contains("box_rule") && err.contains("256x192"), "{err}");
    let mut reid = rect_facts();
    reid.kind = EncoderKind::Reid;
    let err = plan_group(&rect_group(Crop::BoxRule), &reid).expect_err("a dedicated network");
    assert!(err.contains("dedicated ReID"), "{err}");
}

#[test]
fn a_tracker_file_that_disagrees_with_the_served_model_is_refused_naming_both_values() {
    let facts = pe_facts(224);
    let with = |yaml: String| {
        group(
            "vehicle",
            &["car"],
            Crop::BoxRule,
            &yaml,
            Some("pe_crop_encoder"),
        )
    };
    let ok = pe_yaml();
    assert!(plan_group(&with(ok), &facts).is_ok());
    let cases = [
        (
            tracker_yaml(
                512,
                "[3, 224, 224]",
                0,
                0,
                "[127.5, 127.5, 127.5]",
                "0.0078431373",
            ),
            ["reidFeatureSize", "512", "1024"],
        ),
        (
            tracker_yaml(
                1024,
                "[3, 192, 256]",
                0,
                0,
                "[127.5, 127.5, 127.5]",
                "0.0078431373",
            ),
            ["inferDims", "192", "224"],
        ),
        (
            tracker_yaml(
                1024,
                "[224, 224, 3]",
                0,
                0,
                "[127.5, 127.5, 127.5]",
                "0.0078431373",
            ),
            ["inferDims", "NCHW", "[3, 224, 224]"],
        ),
        (
            tracker_yaml(
                1024,
                "[3, 224, 224]",
                0,
                1,
                "[127.5, 127.5, 127.5]",
                "0.0078431373",
            ),
            ["colorFormat", "BGR", "RGB"],
        ),
        (
            tracker_yaml(1024, "[3, 224, 224]", 0, 0, "[0, 0, 0]", "0.0078431373"),
            ["offsets", "[0.0, 0.0, 0.0]", "127.5"],
        ),
        (
            tracker_yaml(
                1024,
                "[3, 224, 224]",
                0,
                0,
                "[127.5, 127.5, 127.5]",
                "0.00392",
            ),
            ["netScaleFactor", "0.00392", "0.00784"],
        ),
    ];
    for (yaml, words) in cases {
        let err = plan_group(&with(yaml), &facts).expect_err("a disagreement");
        for word in words {
            assert!(err.contains(word), "{word} is not in: {err}");
        }
        assert!(
            err.contains("group `vehicle`") && err.contains("pe_crop_encoder"),
            "{err}"
        );
    }
}

/// A repository holding the dedicated `ReID` network `reid_net` whose manifest has `mean` and `std`.
fn reid_repository(mean: [f32; 3], std: [f32; 3]) -> tempfile::TempDir {
    let manifest = serde_json::json!({
        "architecture": "reid",
        "name": "reid_net",
        "input_shape": [3, 256, 192],
        "mean": mean,
        "std": std,
        "output_dim": 1024,
        "onnx": {"name": "model.onnx", "sha256": "0".repeat(64), "bytes": 10},
        "verification": {"passed": true}
    })
    .to_string();
    let config = config_text("reid_net", "3, 256, 192", 1024, 16)
        .replace("image_embeddings", crate::models::reid::OUTPUT);
    repository("reid_net", &config, &manifest)
}

fn person_group(offsets: &str, scale: &str) -> Group {
    let yaml = tracker_yaml(1024, "[3, 256, 192]", 0, 0, offsets, scale);
    group("person", &["person"], Crop::Squash, &yaml, Some("reid_net"))
}

#[test]
fn a_dedicated_reid_networks_tracker_file_is_compared_with_its_manifests_normalisation() {
    // mean 0.5 and std 0.5 of the 0..1 range: subtract 127.5, scale by 1 / 127.5
    let dir = reid_repository([0.5; 3], [0.5; 3]);
    let facts = read_facts(dir.path(), "reid_net").expect("facts");
    plan_group(
        &person_group("[127.5, 127.5, 127.5]", "0.0078431373"),
        &facts,
    )
    .expect("the file states what the model does");
    let err =
        plan_group(&person_group("[0, 0, 0]", "0.0078431373"), &facts).expect_err("another offset");
    assert!(
        err.contains("group `person`") && err.contains("offsets") && err.contains("127.5"),
        "{err}"
    );
    let err = plan_group(&person_group("[127.5, 127.5, 127.5]", "1.0"), &facts)
        .expect_err("another scale");
    assert!(
        err.contains("group `person`")
            && err.contains("netScaleFactor")
            && err.contains("0.0078431"),
        "{err}"
    );
}

#[test]
fn a_dedicated_reid_network_with_a_scale_per_channel_is_refused_naming_the_group_and_both_values() {
    let dir = reid_repository([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    let facts = read_facts(dir.path(), "reid_net").expect("facts");
    let err = plan_group(&person_group("[123.675, 116.28, 103.53]", "0.017"), &facts)
        .expect_err("one netScaleFactor cannot state three scales");
    assert!(
        err.contains("group `person`")
            && err.contains("netScaleFactor")
            && err.contains("0.017")
            && err.contains("per channel"),
        "{err}"
    );
}

#[test]
fn a_group_names_an_encoder_exactly_when_its_file_turns_the_feature_on() {
    check_reid_switch(&vehicle(Crop::BoxRule)).expect("both");
    let none = group(
        "default",
        &[],
        Crop::BoxRule,
        "%YAML:1.0\nBaseConfig:\n  checkClassMatch: 1\n",
        None,
    );
    check_reid_switch(&none).expect("neither");
    let mut named = none;
    named.reid = Some("pe_crop_encoder".into());
    let err = check_reid_switch(&named).expect_err("a model and reidType 0");
    assert!(
        err.contains("group `default`") && err.contains("pe_crop_encoder"),
        "{err}"
    );
    let mut unnamed = vehicle(Crop::BoxRule);
    unnamed.reid = None;
    let err = check_reid_switch(&unnamed).expect_err("reidType 1 and no model");
    assert!(err.contains("names no encoder"), "{err}");
}

fn face_facts() -> EncoderFacts {
    EncoderFacts {
        kind: EncoderKind::ArcFace,
        input: (112, 112),
        feature_size: 512,
        max_batch: 128,
        normalisation: ([127.5; 3], [1.0 / 127.5; 3]),
        buckets: Vec::new(),
    }
}

fn face_group(crop: Crop, reid: &str) -> Group {
    group(
        "face",
        &["face"],
        crop,
        &tracker_yaml(
            512,
            "[3, 112, 112]",
            0,
            0,
            "[127.5, 127.5, 127.5]",
            "0.0078431373",
        ),
        Some(reid),
    )
}

/// Five landmarks of an upright face, frame pixels.
const FACE: [f32; 10] = [38.3, 51.7, 73.5, 51.5, 56.0, 71.7, 41.5, 92.4, 70.7, 92.2];

#[test]
fn a_face_groups_crops_are_the_warp_of_its_landmarks() {
    let encoder = plan_group(
        &face_group(Crop::BoxRule, "arcface_w600k_r50"),
        &face_facts(),
    )
    .expect("a face plan");
    assert_eq!(encoder.cut, Cut::FaceWarp);
    let mut upright = subject(7, [0, 0, 112, 112]);
    upright.landmarks = Some(FACE);
    let crops = encoder.crops(&[upright]).expect("crops");
    assert_eq!(crops.rows, [7]);
    let CallCut::Warps(warps) = &crops.calls[0].cut else {
        panic!("warps");
    };
    let expected = align::warp_params(&FACE).expect("a warp");
    assert_eq!(warps.inv, [expected.inv]);
    assert_eq!(warps.taps, [expected.taps]);
    assert_eq!(crops.calls[0].input.shape, [1, 3, 112, 112]);
    let mut lost = subject(8, [0, 0, 10, 10]);
    lost.landmarks = Some(FACE);
    lost.landmarks.as_mut().expect("landmarks")[0] = f32::NAN;
    assert!(
        encoder.crops(&[lost]).is_err(),
        "a non-finite landmark is refused"
    );
    assert!(
        encoder.crops(&[subject(9, [0, 0, 10, 10])]).is_err(),
        "a face without landmarks is refused"
    );
}

#[test]
fn a_face_group_takes_the_face_recogniser_and_the_recogniser_only_a_face_group() {
    let err = plan_group(
        &face_group(Crop::BoxRule, "pe_crop_encoder"),
        &pe_facts(224),
    )
    .expect_err("a PE tower for faces");
    assert!(
        err.contains("face group") && err.contains("pe_crop_encoder"),
        "{err}"
    );
    let mut recogniser = pe_facts(224);
    recogniser.kind = EncoderKind::ArcFace;
    let err = plan_group(&vehicle(Crop::BoxRule), &recogniser).expect_err("a vehicle on ArcFace");
    assert!(err.contains("face"), "{err}");
    let err = plan_group(
        &face_group(Crop::Squash, "arcface_w600k_r50"),
        &face_facts(),
    )
    .expect_err("a squash of a face");
    assert!(err.contains("box_rule"), "{err}");
}

/// A repository folder of the encoder `name`: its config and a manifest.
fn repository(name: &str, config: &str, manifest: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a folder");
    let model = dir.path().join(name);
    std::fs::create_dir_all(model.join("1")).expect("a version");
    std::fs::write(model.join("config.pbtxt"), config).expect("a config");
    std::fs::write(model.join("1/model.json"), manifest).expect("a manifest");
    dir
}

fn config_text(name: &str, input: &str, output: u32, max_batch: u32) -> String {
    format!(
        "name: \"{name}\"\nplatform: \"tensorrt_plan\"\nmax_batch_size: {max_batch}\n\
         input [ {{ name: \"images\" data_type: TYPE_UINT8 dims: [ {input} ] }} ]\n\
         output [ {{ name: \"image_embeddings\" data_type: TYPE_FP32 dims: [ {output} ] }} ]\n"
    )
}

fn fixture(relative: &str) -> String {
    let at = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(relative);
    std::fs::read_to_string(&at).unwrap_or_else(|e| panic!("{}: {e}", at.display()))
}

#[test]
fn a_pe_tower_s_facts_are_its_configs_input_and_output_and_its_specs_buckets() {
    let dir = repository(
        "pe_tiny",
        &config_text("pe_tiny", "3, 32, 32", 80, 16),
        &fixture("vit_rs/tests/fixtures/tiny_pe/model.json"),
    );
    let facts = read_facts(dir.path(), "pe_tiny").expect("facts");
    assert_eq!(facts.kind, EncoderKind::Pe);
    assert_eq!(
        (facts.input, facts.feature_size, facts.max_batch),
        ((32, 32), 80, 16)
    );
    assert!(facts.buckets.contains(&(32, 32)));
    assert_eq!(facts.normalisation, ([127.5; 3], [1.0 / 127.5; 3]));
}

#[test]
fn a_recognisers_normalisation_is_the_one_its_manifest_folded() {
    let dir = repository(
        "arcface_tiny",
        &config_text("arcface_tiny", "3, 32, 32", 512, 8).replace("image_embeddings", "output"),
        &fixture("faces_rs/tests/fixtures/tiny_arcface/model.json"),
    );
    let facts = read_facts(dir.path(), "arcface_tiny").expect("facts");
    assert_eq!(facts.kind, EncoderKind::ArcFace);
    assert_eq!(facts.normalisation, ([127.5; 3], [1.0 / 127.5; 3]));
}

#[test]
fn a_served_encoder_the_engine_cannot_call_is_refused_at_load() {
    let pe = fixture("vit_rs/tests/fixtures/tiny_pe/model.json");
    let good = config_text("pe_tiny", "3, 32, 32", 80, 16);
    read_facts(repository("pe_tiny", &good, &pe).path(), "pe_tiny").expect("a callable model");
    for (what, config, needle) in [
        (
            "an input named otherwise",
            good.replace("name: \"images\"", "name: \"pixels\""),
            "images",
        ),
        (
            "an input of another type",
            good.replace("TYPE_UINT8", "TYPE_FP32"),
            "UINT8",
        ),
        (
            "an output named otherwise",
            good.replace("image_embeddings", "embeddings"),
            "image_embeddings",
        ),
        (
            "a model that does not batch",
            good.replace("max_batch_size: 16", "max_batch_size: 0"),
            "max_batch_size",
        ),
    ] {
        let dir = repository("pe_tiny", &config, &pe);
        let err = read_facts(dir.path(), "pe_tiny").expect_err(what);
        assert!(
            err.contains("pe_tiny") && err.contains(needle),
            "{what}: {err}"
        );
    }
}

#[test]
fn a_model_that_is_not_an_appearance_encoder_or_has_no_files_is_refused_by_name() {
    let dir = repository(
        "yolo_x",
        &config_text("yolo_x", "3, 640, 640", 10, 1),
        r#"{"architecture": "yolo11"}"#,
    );
    let err = read_facts(dir.path(), "yolo_x").expect_err("a detector");
    assert!(
        err.contains("yolo_x") && err.contains("not an appearance encoder"),
        "{err}"
    );
    let err = read_facts(dir.path(), "absent").expect_err("no folder");
    assert!(err.contains("absent"), "{err}");
    let flat = repository(
        "pe_flat",
        &config_text("pe_flat", "3, 224", 80, 1),
        &fixture("vit_rs/tests/fixtures/tiny_pe/model.json"),
    );
    let err = read_facts(flat.path(), "pe_flat").expect_err("a two dimensional input");
    assert!(err.contains("[3, height, width]"), "{err}");
}

#[test]
fn a_profile_is_planned_group_by_group_against_the_repositorys_encoders() {
    let dir = repository(
        "pe_tiny",
        &config_text("pe_tiny", "3, 32, 32", 80, 16),
        &fixture("vit_rs/tests/fixtures/tiny_pe/model.json"),
    );
    let profile_with = |size: u32| {
        crate::video::test_support::profile_of(
            "[[group]]\nname = \"vehicle\"\nclasses = [\"car\"]\nmode = \"cascade\"\ntracker = \"v.yml\"\n\
             reid = \"pe_tiny\"\ncrop = \"box_rule\"\n\
             [[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"d.yml\"\n",
            &[
                (
                    "v.yml",
                    &tracker_yaml(
                        size,
                        "[3, 32, 32]",
                        0,
                        0,
                        "[127.5, 127.5, 127.5]",
                        "0.0078431373",
                    ),
                ),
                ("d.yml", "%YAML:1.0\nBaseConfig:\n  checkClassMatch: 1\n"),
            ],
        )
    };
    let planned = plan_profile(&profile_with(80), dir.path()).expect("the widths agree");
    assert_eq!(planned.models(), ["pe_tiny"]);
    assert!(planned.of(0).is_some() && planned.of(1).is_none());
    assert!(planned.any());
    let refused = plan_profile(&profile_with(1024), dir.path()).expect_err("a wider tracker file");
    assert!(
        refused.contains("group `vehicle`")
            && refused.contains("reidFeatureSize")
            && refused.contains("1024")
            && refused.contains("80"),
        "{refused}"
    );
    let missing =
        plan_profile(&profile_with(80), Path::new("/nonexistent-root")).expect_err("no repository");
    assert!(missing.contains("pe_tiny"), "{missing}");
}

// ---- the track vector rule (plan 14 section 4.8) ----------------------------------------------------------

fn encoder_of(model: &str, kind: EncoderKind, cut: Cut, feature_size: usize) -> GroupEncoder {
    GroupEncoder {
        model: model.to_owned(),
        kind,
        cut,
        input: (224, 224),
        feature_size,
        batch: 32,
    }
}

fn with_output(mut group: Group, output: bool) -> Group {
    group.tracker.reid.output_tensor = output;
    group
}

/// Two groups, a vehicle one whose encoder is `vehicle_model`, and the default.
fn encoders_of(vehicle_model: &str, cut: Cut, crop: Option<&str>) -> TrackEncoders {
    TrackEncoders::new(vec![
        Some(encoder_of(vehicle_model, EncoderKind::Pe, cut, 4)),
        None,
    ])
    .with_crop(crop.map(|m| encoder_of(m, EncoderKind::Pe, Cut::BoxRule, 4)))
}

#[test]
fn a_group_whose_encoder_is_the_crop_encoder_by_the_box_rule_has_its_vector_from_the_gallery() {
    let group = with_output(vehicle(Crop::BoxRule), true);
    let rule = encoders_of("pe_crop_encoder", Cut::BoxRule, Some("pe_crop_encoder"))
        .vector_rule(0, &group)
        .expect("a rule");
    assert_eq!(rule.source, VectorSource::Gallery);
    assert_eq!(rule.model, "pe_crop_encoder");
}

#[test]
fn any_other_group_with_an_encoder_has_the_vector_made_by_the_crop_encoder() {
    let group = with_output(vehicle(Crop::BoxRule), true);
    for (model, cut) in [
        ("pe_b16", Cut::BoxRule),
        ("pe_crop_encoder", Cut::Letterbox),
    ] {
        let rule = encoders_of(model, cut, Some("pe_crop_encoder"))
            .vector_rule(0, &group)
            .expect("a rule");
        assert_eq!(rule.source, VectorSource::CropEncoder, "{model} {cut:?}");
        assert_eq!(rule.model, "pe_crop_encoder");
    }
}

#[test]
fn a_group_without_an_encoder_a_feature_output_or_a_crop_encoder_or_a_face_group_has_no_vector() {
    let with = with_output(vehicle(Crop::BoxRule), true);
    let encoders = encoders_of("pe_b16", Cut::BoxRule, Some("pe_crop_encoder"));
    assert_eq!(encoders.vector_rule(1, &with), None, "no encoder");
    let silent = with_output(vehicle(Crop::BoxRule), false);
    assert_eq!(encoders.vector_rule(0, &silent), None, "no feature output");
    let none = encoders_of("pe_b16", Cut::BoxRule, None);
    assert_eq!(none.vector_rule(0, &with), None, "no crop encoder");
    let face = with_output(face_group(Crop::BoxRule, "pe_b16"), true);
    assert_eq!(encoders.vector_rule(0, &face), None, "a face group");
}

#[test]
fn the_plan_of_a_video_names_each_label_by_name_and_never_a_face() {
    let profile = crate::video::test_support::profile_of(
        "[[group]]\nname = \"vehicle\"\nclasses = [\"car\"]\nmode = \"cascade\"\ntracker = \"v.yml\"\n\
         reid = \"pe_b16\"\ncrop = \"box_rule\"\n\
         [[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"d.yml\"\n",
        &[
            ("v.yml", &format!("{}  outputReidTensor: 1\n", pe_yaml())),
            ("d.yml", "%YAML:1.0\nBaseConfig:\n  checkClassMatch: 1\n"),
        ],
    );
    let encoders = TrackEncoders::new(vec![
        Some(encoder_of("pe_b16", EncoderKind::Pe, Cut::BoxRule, 1024)),
        None,
    ])
    .with_crop(Some(encoder_of(
        "pe_crop_encoder",
        EncoderKind::Pe,
        Cut::BoxRule,
        1024,
    )));
    let labels = ["person".to_owned(), "car".to_owned()];
    let plan = encoders
        .track_vectors(&profile, &labels)
        .expect("the labels resolve");
    assert_eq!(plan.of("person"), None);
    assert_eq!(plan.of("face"), None);
    let car = plan.of("car").expect("the vehicle group");
    assert_eq!(car.source, VectorSource::CropEncoder);
    assert_eq!(car.model, "pe_crop_encoder");
}

#[test]
fn a_crop_encoder_is_planned_against_the_repository_and_a_profile_plans_none() {
    let dir = repository(
        "pe_tiny",
        &config_text("pe_tiny", "3, 32, 32", 80, 16),
        &fixture("vit_rs/tests/fixtures/tiny_pe/model.json"),
    );
    let crop = plan_crop_encoder(dir.path(), "pe_tiny").expect("a crop encoder");
    assert_eq!(
        (crop.model.as_str(), crop.cut, crop.feature_size),
        ("pe_tiny", Cut::BoxRule, 80)
    );
    let profile = crate::video::test_support::profile_of(
        "[[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"d.yml\"\n",
        &[("d.yml", "%YAML:1.0\nBaseConfig:\n  checkClassMatch: 1\n")],
    );
    let planned = plan_profile(&profile, dir.path()).expect("a profile");
    assert!(
        planned.crop().is_none(),
        "the crop encoder is the request's"
    );
    let missing = plan_crop_encoder(dir.path(), "absent").expect_err("not in the repository");
    assert!(
        missing.contains("crop_encoder") && missing.contains("absent"),
        "{missing}"
    );
    let wide = repository(
        "pe_wide",
        &config_text("pe_wide", "3, 32, 48", 80, 16),
        &fixture("vit_rs/tests/fixtures/tiny_pe/model.json"),
    );
    let refused = plan_crop_encoder(wide.path(), "pe_wide").expect_err("not square");
    assert!(
        refused.contains("crop_encoder") && refused.contains("square"),
        "{refused}"
    );
}

#[test]
fn the_models_a_profile_needs_loaded_are_its_groups_encoders_not_the_crop_encoder() {
    let encoders = encoders_of("pe_b16", Cut::BoxRule, Some("pe_crop_encoder"));
    assert_eq!(encoders.models(), ["pe_b16"]);
}
