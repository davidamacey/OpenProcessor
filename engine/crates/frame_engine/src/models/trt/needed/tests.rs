//! The request lines against the build's reader, and the engines a repository needs.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::*;
use crate::models::executor::ExecutorChoices;
use crate::models::rows_precision::PerExecutor;

const GOLDEN: &str = include_str!("../../../../tests/golden/engines_needed_cases.json");

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

#[test]
fn the_accepted_golden_lines_are_this_writers_output_byte_for_byte() {
    let doc: Value = serde_json::from_str(GOLDEN).expect("the golden file");
    let mut written = 0;
    for case in doc["cases"].as_array().expect("cases") {
        if case.get("accepted").is_none() {
            continue;
        }
        let line = case["line"].as_str().expect("a line");
        let parsed: Value = serde_json::from_str(line).expect("JSON");
        let pair = |s: &Value| {
            (
                s[0].as_u64().expect("h") as usize,
                s[1].as_u64().expect("w") as usize,
            )
        };
        let profiles = parsed["profiles"]
            .as_array()
            .expect("profiles")
            .iter()
            .map(|p| ShapeRange {
                min: pair(&p["min"]),
                opt: pair(&p["opt"]),
                max: pair(&p["max"]),
            })
            .collect();
        let needed = Needed {
            model: parsed["model"].as_str().expect("model").to_owned(),
            version: parsed["version"].as_u64().expect("version"),
            family: Family::named(parsed["family"].as_str().expect("family")).expect("a family"),
            precision: match parsed["precision"].as_str() {
                Some("fp16") => Precision::Fp16,
                _ => Precision::Fp32,
            },
            profiles,
            max_batch: parsed["max_batch"].as_u64().expect("max") as usize,
            opt_batch: parsed["opt_batch"].as_u64().expect("opt") as usize,
            required: parsed["required"].as_bool().expect("required"),
            dir: PathBuf::new(),
        };
        assert_eq!(needed.line(), line, "{}", case["name"]);
        written += 1;
    }
    assert_eq!(
        written, 10,
        "the two detector lines and a required one, one FP16 line per one-network family and the two OCR range lines"
    );
}

/// A repository with one detector (the tracked config of `yolo26_small_trt`, the manifest of the
/// tiny YOLO26 fixture) and one face recogniser.
fn repository() -> tempfile::TempDir {
    let repo = tempfile::tempdir().expect("a repository");
    for (model, fixture) in [
        (
            "yolo26_small_trt",
            "engine/crates/yolors/tests/fixtures/tiny_detect",
        ),
        (
            "arcface_w600k_r50_uint8",
            "engine/crates/faces_rs/tests/fixtures/tiny_arcface",
        ),
    ] {
        let dir = repo.path().join(model);
        fs::create_dir_all(dir.join("1")).expect("a version");
        fs::copy(
            root().join("models").join(model).join("config.pbtxt"),
            dir.join("config.pbtxt"),
        )
        .expect("the tracked config");
        fs::copy(
            root().join(fixture).join("model.json"),
            dir.join("1/model.json"),
        )
        .expect("the fixture's manifest");
    }
    repo
}

fn settings(executor: ExecutorChoices, yolo: PrecisionChoice) -> NativeSettings {
    NativeSettings {
        executor,
        yolo_precision: yolo,
        ..NativeSettings::default()
    }
}

#[test]
fn a_face_network_needs_the_engines_its_precision_setting_asks_for_at_its_own_shapes() {
    let repo = repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let got = needed_for(repo.path(), "arcface_w600k_r50_uint8", &auto).expect("reads");
    let precisions: Vec<Precision> = got.iter().map(|n| n.precision).collect();
    assert_eq!(precisions, [Precision::Fp16, Precision::Fp32]);
    assert_eq!(got[0].family, Family::Faces);
    assert_eq!(
        got[0].profiles,
        [ShapeRange::fixed((32, 32))],
        "the recogniser serves one shape"
    );
    assert!(got[0].line().contains("\"family\": \"faces\""));
    // the faces precision setting chooses, not the detectors'
    let fixed = NativeSettings {
        faces_precision: PrecisionChoice::Fp32,
        ..auto.clone()
    };
    assert_eq!(
        needed_for(repo.path(), "arcface_w600k_r50_uint8", &fixed)
            .expect("reads")
            .len(),
        1
    );
    // a face family set to `rust` needs none, whatever the detectors do
    let faces_rust = NativeSettings {
        executor: ExecutorChoices {
            default: ExecutorChoice::Auto,
            families: vec![(Family::Faces, ExecutorChoice::Rust)],
        },
        ..auto
    };
    assert!(
        needed_for(repo.path(), "arcface_w600k_r50_uint8", &faces_rust)
            .expect("reads")
            .is_empty()
    );
    assert_eq!(
        needed_for(repo.path(), "yolo26_small_trt", &faces_rust)
            .expect("reads")
            .len(),
        2
    );
}

#[test]
fn a_detector_needs_its_fp16_and_fp32_engines_at_its_shape_set() {
    let repo = repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let got = needed_for(repo.path(), "yolo26_small_trt", &auto).expect("reads");
    let precisions: Vec<Precision> = got.iter().map(|n| n.precision).collect();
    assert_eq!(precisions, [Precision::Fp16, Precision::Fp32]);
    let n = &got[0];
    assert_eq!((n.version, n.family), (1, Family::Yolo));
    assert_eq!(
        n.profiles,
        fixed_profiles(&detector_shapes((64, 64), true)),
        "a fixed family's profiles are equal triples"
    );
    assert!(
        n.line()
            .contains("\"profiles\": [{\"min\": [64, 64], \"opt\": [64, 64], \"max\": [64, 64]}"),
        "{}",
        n.line()
    );
    assert!(n.opt_batch >= 1 && n.opt_batch <= n.max_batch);
    // a fixed FP32 needs one engine; `rust` needs none
    let fp32 = settings(ExecutorChoices::default(), PrecisionChoice::Fp32);
    assert_eq!(
        needed_for(repo.path(), "yolo26_small_trt", &fp32)
            .expect("reads")
            .len(),
        1
    );
    let rust = settings(
        ExecutorChoices {
            default: ExecutorChoice::Rust,
            families: Vec::new(),
        },
        PrecisionChoice::Auto,
    );
    assert!(
        needed_for(repo.path(), "yolo26_small_trt", &rust)
            .expect("reads")
            .is_empty()
    );
    assert_eq!(
        every_model(repo.path()),
        ["arcface_w600k_r50_uint8", "yolo26_small_trt"]
    );
    assert!(needed_for(repo.path(), "absent", &auto).is_err());
    // the start list: a model whose files are missing refuses the list, unless nothing can need one
    let listed = |s: &NativeSettings| NativeSettings {
        preload: vec!["yolo26_small_trt".to_owned(), "absent".to_owned()],
        ..s.clone()
    };
    assert!(needed(repo.path(), &listed(&auto), false).is_err());
    assert!(
        needed(repo.path(), &listed(&rust), false)
            .expect("nothing is read")
            .engines
            .is_empty()
    );
    assert_eq!(
        needed(repo.path(), &auto, true)
            .expect("every model")
            .engines
            .len(),
        4,
        "two engines of the detector, two of the recogniser"
    );
}

#[test]
fn an_engine_that_is_not_there_is_reported_missing_with_the_reason() {
    let repo = repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Fp32);
    let needed = needed_for(repo.path(), "yolo26_small_trt", &auto).expect("reads");
    let host = TrtHost {
        version: "11.5.0.63".to_owned(),
        lib_version: 110_500,
        cuda: "cu13".to_owned(),
        compute_capability: "8.6".to_owned(),
        card_name: "NVIDIA RTX A6000".to_owned(),
    };
    let (line, current) = check_line(&needed[0], Ok(&host));
    assert!(!current);
    let parsed: Value = serde_json::from_str(&line).expect("a JSON line");
    assert_eq!(parsed["status"], "missing");
    assert_eq!(
        parsed["reason"],
        "missing: engine.json: expected a folder, found none"
    );
    let (line, current) = check_line(&needed[0], Err("no libnvinfer.so.11".to_owned()));
    assert!(!current && line.contains("no libnvinfer.so.11"), "{line}");
}

#[test]
fn a_pose_network_needs_the_engines_a_detector_does() {
    // the real manifest of yolo26s-pose.pt beside the tracked config of its model
    let repo = repository();
    let dir = repo.path().join("yolo26_small_pose");
    fs::create_dir_all(dir.join("1")).expect("a version");
    fs::copy(
        root().join("models/yolo26_small_pose/config.pbtxt"),
        dir.join("config.pbtxt"),
    )
    .expect("the tracked config");
    fs::copy(
        root().join("engine/crates/frame_engine/tests/fixtures/yolo26_small_pose/model.json"),
        dir.join("1/model.json"),
    )
    .expect("the pose manifest");
    let asked = |precision| {
        let s = settings(ExecutorChoices::default(), precision);
        needed_for(repo.path(), "yolo26_small_pose", &s).expect("reads")
    };
    for (precision, want) in [
        (
            PrecisionChoice::Auto,
            &[Precision::Fp16, Precision::Fp32][..],
        ),
        (PrecisionChoice::Fp16, &[Precision::Fp16][..]),
        (PrecisionChoice::Fp32, &[Precision::Fp32][..]),
    ] {
        let got: Vec<Precision> = asked(precision).iter().map(|n| n.precision).collect();
        assert_eq!(got, want, "{precision:?}");
    }
    let engine = &asked(PrecisionChoice::Auto)[0];
    assert_eq!(engine.family, Family::Yolo);
    assert_eq!(
        engine.profiles,
        [(640, 640), (384, 640), (640, 384)].map(ShapeRange::fixed),
        "the shapes of photos and video, as a detector"
    );
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let all = needed(repo.path(), &auto, true).expect("every model");
    assert_eq!(
        all.engines.len(),
        6,
        "two each of the detector, the recogniser and the pose model"
    );
    assert!(all.not_installed.is_empty());
}

/// A repository of the tracked configs of the encoder and OCR models, each with a manifest that
/// names only its architecture (all `needed_for` reads of it).
fn encoder_repository() -> tempfile::TempDir {
    let repo = tempfile::tempdir().expect("a repository");
    for (model, architecture) in [
        ("pe_crop_encoder", "pe"),
        ("mobileclip2_s2_image_encoder", "mobileclip"),
        ("mobileclip2_s2_text_encoder", "clip_text"),
        ("plate_reader", "cct"),
        ("paddleocr_det_trt_uint8", "ppocr_det"),
        ("paddleocr_rec_trt_uint8", "ppocr_rec"),
    ] {
        let dir = repo.path().join(model);
        fs::create_dir_all(dir.join("1")).expect("a version");
        fs::copy(
            root().join("models").join(model).join("config.pbtxt"),
            dir.join("config.pbtxt"),
        )
        .expect("the tracked config");
        fs::write(
            dir.join("1/model.json"),
            format!("{{\"architecture\": \"{architecture}\"}}"),
        )
        .expect("a manifest");
    }
    repo
}

/// The engines `model` needs under `s`: the FP16 engine then the FP32 one, or just the FP32 one.
fn engines_of(repo: &Path, model: &str, s: &NativeSettings) -> Vec<Needed> {
    needed_for(repo, model, s).expect(model)
}

#[test]
fn an_encoder_or_ocr_network_needs_an_fp16_and_an_fp32_engine_at_the_input_its_config_names() {
    let repo = encoder_repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    for (model, family, shapes) in [
        ("pe_crop_encoder", Family::Pe, vec![(224, 224)]),
        (
            "mobileclip2_s2_image_encoder",
            Family::Clip,
            vec![(256, 256)],
        ),
        ("plate_reader", Family::Plate, vec![(64, 128)]),
    ] {
        let got = engines_of(repo.path(), model, &auto);
        let precisions: Vec<Precision> = got.iter().map(|n| n.precision).collect();
        assert_eq!(
            precisions,
            [Precision::Fp16, Precision::Fp32],
            "{model}: under auto, the engine of either resolution"
        );
        for n in &got {
            assert_eq!(
                (n.family, &n.profiles),
                (family, &fixed_profiles(&shapes)),
                "{model}"
            );
            // the line is the build's request: a family name the build's SOURCES know
            let line = n.line();
            assert!(
                line.contains(&format!("\"family\": \"{}\"", family.name())),
                "{line}"
            );
            assert!(
                line.contains(&format!(
                    "\"precision\": \"{}\"",
                    precision_name(n.precision)
                )),
                "{line}"
            );
        }
    }
    assert!(
        needed_for(repo.path(), "mobileclip2_s2_text_encoder", &auto)
            .expect("reads")
            .is_empty(),
        "a text tower takes token ids: no engine"
    );
}

#[test]
fn the_encoder_setting_chooses_the_encoders_engines_and_the_ocr_setting_the_ocr_ones() {
    let repo = encoder_repository();
    let encoders = ["pe_crop_encoder", "mobileclip2_s2_image_encoder"];
    let ocr = [
        "paddleocr_det_trt_uint8",
        "paddleocr_rec_trt_uint8",
        "plate_reader",
    ];
    let counts = |s: &NativeSettings| {
        (
            encoders.map(|m| engines_of(repo.path(), m, s).len()),
            ocr.map(|m| engines_of(repo.path(), m, s).len()),
        )
    };
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    // the detector and the recogniser stay FP32 under `auto` (their FP16 forms miss the 0.95 mask IoU and the 99 %
    // same-reading bars, as on the `rust` executor): one engine each
    assert_eq!(counts(&auto), ([2, 2], [1, 1, 2]));
    // fp32 asks for the one FP32 engine, of its families only
    let encoder_fp32 = NativeSettings {
        encoder_precision: PrecisionChoice::Fp32,
        ..auto.clone()
    };
    assert_eq!(counts(&encoder_fp32), ([1, 1], [1, 1, 2]));
    let ocr_fp32 = NativeSettings {
        ocr_precision: PrecisionChoice::Fp32,
        ..auto.clone()
    };
    assert_eq!(counts(&ocr_fp32), ([2, 2], [1, 1, 1]));
    for n in engines_of(repo.path(), "pe_crop_encoder", &encoder_fp32) {
        assert_eq!(n.precision, Precision::Fp32);
    }
    // a named fp16 asks for the one FP16 engine: one precision per loaded model, no FP32 engine
    // kept beside it to rerun on
    let fp16 = NativeSettings {
        encoder_precision: PrecisionChoice::Fp16,
        ocr_precision: PrecisionChoice::Fp16,
        ..auto.clone()
    };
    assert_eq!(counts(&fp16), ([1, 1], [1, 1, 1]));
    // the detectors' and the face networks' settings move none of them
    let others = NativeSettings {
        yolo_precision: PrecisionChoice::Fp32,
        faces_precision: PrecisionChoice::Fp32,
        ..auto
    };
    assert_eq!(counts(&others), ([2, 2], [1, 1, 2]));
}

#[test]
fn the_ocr_networks_need_one_fp32_engine_each_with_one_range_profile() {
    let repo = encoder_repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let det = needed_for(repo.path(), "paddleocr_det_trt_uint8", &auto).expect("reads");
    let rec = needed_for(repo.path(), "paddleocr_rec_trt_uint8", &auto).expect("reads");
    assert_eq!(
        (det.len(), rec.len()),
        (1, 1),
        "the FP32 engine of each OCR network (an FP16 engine only when named)"
    );
    assert!(
        det.iter()
            .chain(&rec)
            .all(|n| n.precision == Precision::Fp32)
    );
    let named = NativeSettings {
        ocr_precision: PrecisionChoice::Fp16,
        ..auto
    };
    let rec16 = needed_for(repo.path(), "paddleocr_rec_trt_uint8", &named).expect("reads");
    assert_eq!(
        rec16.iter().map(|n| n.precision).collect::<Vec<_>>(),
        [Precision::Fp16],
        "a named fp16 builds no FP32 engine to rerun on"
    );
    assert_eq!(det[0].family, Family::Ocr);
    // `rust` for the family asks for nothing
    let rust = settings(
        ExecutorChoices {
            default: ExecutorChoice::Auto,
            families: vec![(Family::Ocr, ExecutorChoice::Rust)],
        },
        PrecisionChoice::Auto,
    );
    assert!(
        needed_for(repo.path(), "paddleocr_det_trt_uint8", &rust)
            .expect("reads")
            .is_empty()
    );
}

#[test]
fn a_text_network_has_an_fp16_engine_only_once_its_tensorrt_value_of_the_auto_table_is_evidence() {
    let repo = encoder_repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let asked = |switches: TextSwitches| {
        ["paddleocr_det_trt_uint8", "paddleocr_rec_trt_uint8"].map(|model| {
            needed_with(repo.path(), model, &auto, switches)
                .expect(model)
                .iter()
                .map(|n| n.precision)
                .collect::<Vec<_>>()
        })
    };
    let fp32 = || vec![Precision::Fp32];
    let both = || vec![Precision::Fp16, Precision::Fp32];
    // the committed table, and the list the build is given: no FP16 engine of either text network
    assert_eq!(asked(AUTO_TABLE), [fp32(), fp32()]);
    let listed = needed(repo.path(), &auto, true)
        .expect("every model")
        .engines;
    let text: Vec<Precision> = listed
        .iter()
        .filter(|n| n.family == Family::Ocr)
        .map(|n| n.precision)
        .collect();
    assert_eq!(text, [Precision::Fp32, Precision::Fp32]);
    // one value flipped asks for that network's FP16 engine and no other
    let on = PerExecutor {
        tensorrt: Switch::Evidence,
        rust: Switch::Fp32,
    };
    let det_on = TextSwitches {
        ocr_det: on,
        ..AUTO_TABLE
    };
    assert_eq!(asked(det_on), [both(), fp32()]);
    let rec_on = TextSwitches {
        ocr_rec: on,
        ..AUTO_TABLE
    };
    assert_eq!(asked(rec_on), [fp32(), both()]);
    // the `rust` executor's value asks for no engine
    let rust_on = PerExecutor {
        tensorrt: Switch::Fp32,
        rust: Switch::Evidence,
    };
    let rust = TextSwitches {
        ocr_det: rust_on,
        ocr_rec: rust_on,
    };
    assert_eq!(asked(rust), [fp32(), fp32()]);
}

#[test]
fn the_ocr_profiles_are_the_ranges_of_plan_29_and_their_lines_the_goldens() {
    let repo = encoder_repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let det = needed_for(repo.path(), "paddleocr_det_trt_uint8", &auto).expect("reads");
    let rec = needed_for(repo.path(), "paddleocr_rec_trt_uint8", &auto).expect("reads");
    // one range each (plan 29 section 3.2): every shape the rust executor accepts, tuned for the
    // plurality shape of the warm photos and the narrowest batch of the text path
    assert_eq!(
        det[0].profiles,
        [ShapeRange {
            min: (32, 32),
            opt: (736, 992),
            max: (1920, 1920),
        }]
    );
    assert_eq!(
        rec[0].profiles,
        [ShapeRange {
            min: (48, 16),
            opt: (48, 320),
            max: (48, 2048),
        }]
    );
    // the lines are the golden's accepted range lines, byte for byte
    let golden: Value = serde_json::from_str(GOLDEN).expect("the golden file");
    let line_of = |name: &str| {
        golden["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|c| c["name"] == name)
            .and_then(|c| c["line"].as_str())
            .unwrap_or_else(|| panic!("no accepted case {name}"))
            .to_owned()
    };
    assert_eq!(det[0].line(), line_of("accepted_ocr_det_fp32_range"));
    assert_eq!(rec[0].line(), line_of("accepted_ocr_rec_fp32_range"));
    // every warm shape lies in the range its network asks for
    for shape in default_ocr_shapes() {
        let (range, hw) = match shape {
            ppocr_rs::buckets::Shape::Det { h, w } => (det[0].profiles[0], (h, w)),
            ppocr_rs::buckets::Shape::Rec { w } => (rec[0].profiles[0], (48, w)),
        };
        assert!(range.contains(hw), "{shape:?} outside {range}");
    }
}

/// The repository with the plate detector (`plate_detector`, the project's own model the
/// user supplies) beside the detector of `repository()`: its config always, its version folder and
/// manifest only with `installed`, its weights file only with `weights`.
fn repository_with_the_plate_detector(installed: bool, weights: bool) -> tempfile::TempDir {
    let repo = repository();
    let dir = repo.path().join("plate_detector");
    fs::create_dir_all(&dir).expect("the model folder");
    fs::copy(
        root().join("models/plate_detector/config.pbtxt"),
        dir.join("config.pbtxt"),
    )
    .expect("the tracked config");
    if installed {
        fs::create_dir_all(dir.join("1")).expect("a version");
        fs::copy(
            root().join("engine/crates/yolors/tests/fixtures/tiny_detect/model.json"),
            dir.join("1/model.json"),
        )
        .expect("the fixture's manifest");
    }
    if weights {
        fs::write(dir.join("1/model.safetensors"), b"weights").expect("weights");
    }
    repo
}

fn listing(names: &[&str]) -> NativeSettings {
    NativeSettings {
        preload: names.iter().map(|n| (*n).to_owned()).collect(),
        ..settings(ExecutorChoices::default(), PrecisionChoice::Auto)
    }
}

#[test]
fn a_supplied_model_with_no_weights_is_never_requested_and_the_reason_is_given() {
    let names = ["yolo26_small_trt", "plate_detector"];
    // no version folder at all (a fresh install), and a folder without the weights file
    for (installed, weights) in [(false, false), (true, false)] {
        let repo = repository_with_the_plate_detector(installed, weights);
        let got = needed(repo.path(), &listing(&names), false)
            .unwrap_or_else(|e| panic!("installed {installed}: {e}"));
        let models: Vec<&str> = got.engines.iter().map(|n| n.model.as_str()).collect();
        assert_eq!(models, ["yolo26_small_trt", "yolo26_small_trt"]);
        assert_eq!(got.unsupplied.len(), 1, "{:?}", got.unsupplied);
        let why = &got.unsupplied[0];
        for part in [
            "plate_detector",
            "not published",
            "pytorch_models/plate_detector/plate_detector.pt",
            "plate finding stays off",
        ] {
            assert!(why.contains(part), "{part}: {why}");
        }
    }
}

#[test]
fn a_supplied_model_with_weights_is_requested_like_any_detector() {
    let repo = repository_with_the_plate_detector(true, true);
    let got = needed(repo.path(), &listing(&["plate_detector"]), false).expect("reads");
    assert!(got.unsupplied.is_empty(), "{:?}", got.unsupplied);
    let precisions: Vec<Precision> = got.engines.iter().map(|n| n.precision).collect();
    assert_eq!(precisions, [Precision::Fp16, Precision::Fp32]);
    assert!(got.engines.iter().all(|n| n.model == "plate_detector"));
}

#[test]
fn a_published_model_with_no_weights_still_stops_the_list() {
    let repo = repository();
    fs::remove_dir_all(repo.path().join("arcface_w600k_r50_uint8/1")).expect("no weights");
    let listed = listing(&["arcface_w600k_r50_uint8"]);
    let why = needed(repo.path(), &listed, false).expect_err("loud");
    assert!(why.contains("no version directory"), "{why}");
}

/// The repository as a real install leaves it: the seed puts the tracked `config.pbtxt` of every model there,
/// and the install adds the version folder of the models whose weights it installed. The detector and the
/// uint8 recogniser are installed; the FP32 recogniser (`arcface_w600k_r50`, which no group installs) has its
/// config alone.
fn seeded_repository() -> tempfile::TempDir {
    let repo = repository();
    let dir = repo.path().join("arcface_w600k_r50");
    fs::create_dir_all(&dir).expect("the model folder");
    fs::copy(
        root().join("models/arcface_w600k_r50/config.pbtxt"),
        dir.join("config.pbtxt"),
    )
    .expect("the tracked config");
    repo
}

#[test]
fn every_model_skips_a_model_with_no_version_folder_and_names_it() {
    let repo = seeded_repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let got = needed(repo.path(), &auto, true).expect("a seeded repository lists");
    let models: Vec<&str> = got.engines.iter().map(|n| n.model.as_str()).collect();
    assert_eq!(
        models,
        [
            "arcface_w600k_r50_uint8",
            "arcface_w600k_r50_uint8",
            "yolo26_small_trt",
            "yolo26_small_trt"
        ],
        "the installed models only"
    );
    assert_eq!(got.not_installed, ["arcface_w600k_r50"]);
}

#[test]
fn a_model_the_start_list_names_still_stops_the_list_when_it_is_not_installed() {
    let repo = seeded_repository();
    let listed = listing(&["yolo26_small_trt", "arcface_w600k_r50"]);
    let why = needed(repo.path(), &listed, false).expect_err("the start list is loud");
    assert!(why.contains("no version directory"), "{why}");
}

/// `repository()` with `name`, a detector made on this install (a promote or an upload): the
/// detector's folder again, its config naming `name`.
fn repository_with_a_users_model(name: &str) -> tempfile::TempDir {
    let repo = repository();
    let from = repo.path().join("yolo26_small_trt");
    let dir = repo.path().join(name);
    fs::create_dir_all(dir.join("1")).expect("a version");
    for file in ["1/model.json", "1/model.safetensors"] {
        if from.join(file).is_file() {
            fs::copy(from.join(file), dir.join(file)).expect("the weights");
        }
    }
    let config = fs::read_to_string(from.join("config.pbtxt")).expect("the config");
    fs::write(
        dir.join("config.pbtxt"),
        config.replace("\"yolo26_small_trt\"", &format!("\"{name}\"")),
    )
    .expect("the users config");
    repo
}

fn tensorrt_for_yolo() -> NativeSettings {
    settings(
        ExecutorChoices {
            default: ExecutorChoice::Auto,
            families: vec![(Family::Yolo, ExecutorChoice::TensorRt)],
        },
        PrecisionChoice::Fp16,
    )
}

#[test]
fn a_model_made_on_this_install_is_listed_like_a_shipped_detector() {
    let repo = repository_with_a_users_model("acc-r3__wheels");
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Fp16);
    let got = needed(repo.path(), &auto, true).expect("every model");
    let users: Vec<&Needed> = got
        .engines
        .iter()
        .filter(|n| n.model == "acc-r3__wheels")
        .collect();
    assert_eq!(users.len(), 1, "{:?}", got.engines);
    assert_eq!(users[0].family, Family::Yolo);
    let shipped = needed_for(repo.path(), "yolo26_small_trt", &auto).expect("reads");
    assert_eq!(
        users[0].profiles, shipped[0].profiles,
        "the same shapes as the detector it copies"
    );
}

#[test]
fn an_oriented_box_network_needs_engines_at_its_one_shape() {
    // no video branch reads an oriented model and the photo plan's `obb` branch letterboxes to its
    // one shape: an engine built for a detector's shape set would hold two profiles nothing runs
    let repo = repository_with_a_users_model("parts_obb");
    fs::copy(
        root().join("engine/crates/yolors/tests/fixtures/tiny_obb26/model.json"),
        repo.path().join("parts_obb/1/model.json"),
    )
    .expect("the oriented manifest");
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let got = needed_for(repo.path(), "parts_obb", &auto).expect("reads");
    assert_eq!(
        got.iter().map(|n| n.precision).collect::<Vec<_>>(),
        [Precision::Fp16, Precision::Fp32]
    );
    for engine in &got {
        assert_eq!(engine.family, Family::Yolo);
        assert_eq!(engine.profiles, [ShapeRange::fixed((64, 64))]);
    }
}

#[test]
fn an_engine_is_required_only_where_the_settings_name_tensorrt() {
    let repo = repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Fp16);
    let got = needed_for(repo.path(), "yolo26_small_trt", &auto).expect("reads");
    assert!(!got[0].required, "auto serves the model on rust without it");
    assert!(
        got[0].line().ends_with(", \"required\": false}"),
        "{}",
        got[0].line()
    );
    let named = needed_for(repo.path(), "yolo26_small_trt", &tensorrt_for_yolo()).expect("reads");
    assert!(named[0].required);
    assert!(
        named[0].line().ends_with(", \"required\": true}"),
        "{}",
        named[0].line()
    );
    // the recogniser's family is still `auto`
    let faces =
        needed_for(repo.path(), "arcface_w600k_r50_uint8", &tensorrt_for_yolo()).expect("reads");
    assert!(faces.iter().all(|n| !n.required));
}

#[test]
fn a_version_with_only_a_0_7_0_engine_is_not_installed_and_does_not_stop_the_list() {
    let repo = repository();
    let dir = repo.path().join("old_upload");
    fs::create_dir_all(dir.join("1")).expect("a version");
    fs::write(dir.join("1/model.plan"), b"engine-0.7.0").expect("the old engine");
    let config =
        fs::read_to_string(repo.path().join("yolo26_small_trt/config.pbtxt")).expect("the config");
    fs::write(
        dir.join("config.pbtxt"),
        config.replace("\"yolo26_small_trt\"", "\"old_upload\""),
    )
    .expect("its config");
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Fp16);
    let got = needed(repo.path(), &auto, true).expect("the list is made");
    assert_eq!(got.not_installed, ["old_upload"]);
    assert!(got.engines.iter().all(|n| n.model != "old_upload"));
}

#[test]
fn the_running_engine_answers_one_models_lines_as_engines_needed_prints_them() {
    let repo = repository_with_a_users_model("wheels");
    let source = NeedsSource {
        root: repo.path().to_owned(),
        settings: settings(ExecutorChoices::default(), PrecisionChoice::Fp16),
    };
    let answer = source.answer(Some("model=wheels"));
    assert_eq!(answer.status, 200, "{}", answer.body);
    let printed: String = needed_for(repo.path(), "wheels", &source.settings)
        .expect("reads")
        .iter()
        .map(|n| n.line() + "\n")
        .collect();
    assert_eq!(answer.body, printed);
    assert_eq!(answer.body.lines().count(), 1);
    // the family on `rust`: nothing to build
    let rust = NeedsSource {
        settings: settings(
            ExecutorChoices {
                default: ExecutorChoice::Rust,
                families: Vec::new(),
            },
            PrecisionChoice::Fp16,
        ),
        ..source.clone()
    };
    assert_eq!(
        rust.answer(Some("model=wheels")),
        Answer {
            status: 200,
            body: String::new()
        }
    );
    assert_eq!(source.answer(Some("model=absent")).status, 404);
    for bad in [
        None,
        Some(""),
        Some("name=wheels"),
        Some("model=../x"),
        Some("model="),
    ] {
        assert_eq!(source.answer(bad).status, 400, "{bad:?}");
    }
}
