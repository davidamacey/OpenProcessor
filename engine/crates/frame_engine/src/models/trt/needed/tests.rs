//! The request lines against the build's reader, and the engines a repository needs.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::*;
use crate::models::executor::ExecutorChoices;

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
        let shapes = parsed["shapes"]
            .as_array()
            .expect("shapes")
            .iter()
            .map(|s| {
                (
                    s[0].as_u64().expect("h") as usize,
                    s[1].as_u64().expect("w") as usize,
                )
            })
            .collect();
        let needed = Needed {
            model: parsed["model"].as_str().expect("model").to_owned(),
            version: parsed["version"].as_u64().expect("version"),
            family: Family::Yolo,
            precision: match parsed["precision"].as_str() {
                Some("fp16") => Precision::Fp16,
                _ => Precision::Fp32,
            },
            shapes,
            max_batch: parsed["max_batch"].as_u64().expect("max") as usize,
            opt_batch: parsed["opt_batch"].as_u64().expect("opt") as usize,
            dir: PathBuf::new(),
        };
        assert_eq!(needed.line(), line, "{}", case["name"]);
        written += 1;
    }
    assert_eq!(written, 2);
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
    assert_eq!(got[0].shapes, [(32, 32)], "the recogniser serves one shape");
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
    assert_eq!(n.shapes, detector_shapes((64, 64), true));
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
            .is_empty()
    );
    assert_eq!(
        needed(repo.path(), &auto, true).expect("every model").len(),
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

/// A repository of the tracked configs of the encoder and OCR models, each with a manifest that
/// names only its architecture (all `needed_for` reads of it).
fn encoder_repository() -> tempfile::TempDir {
    let repo = tempfile::tempdir().expect("a repository");
    for (model, architecture) in [
        ("pe_crop_encoder", "pe"),
        ("mobileclip2_s2_image_encoder", "mobileclip"),
        ("mobileclip2_s2_text_encoder", "clip_text"),
        ("identity_text_reader", "cct"),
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

#[test]
fn an_encoder_needs_one_fp32_engine_at_the_input_its_config_names_and_a_text_tower_none() {
    let repo = encoder_repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let one = |model: &str| {
        let got = needed_for(repo.path(), model, &auto).expect(model);
        assert_eq!(
            got.len(),
            1,
            "{model}: FP32 only, whatever the detectors' setting"
        );
        assert_eq!(got[0].precision, Precision::Fp32, "{model}");
        got[0].clone()
    };
    let pe = one("pe_crop_encoder");
    assert_eq!(
        (pe.family, pe.shapes.as_slice()),
        (Family::Pe, &[(224, 224)][..])
    );
    let clip = one("mobileclip2_s2_image_encoder");
    assert_eq!((clip.family, clip.shapes), (Family::Clip, vec![(256, 256)]));
    let reader = one("identity_text_reader");
    assert_eq!(
        (reader.family, reader.shapes),
        (Family::Plate, vec![(64, 128)])
    );
    // the line is the build's request: a family name the build's SOURCES know
    assert!(pe.line().contains("\"family\": \"pe\""), "{}", pe.line());
    assert!(
        needed_for(repo.path(), "mobileclip2_s2_text_encoder", &auto)
            .expect("reads")
            .is_empty(),
        "a text tower takes token ids: no engine"
    );
}

#[test]
fn the_ocr_networks_need_one_profile_per_bucket_of_the_warm_set() {
    let repo = encoder_repository();
    let auto = settings(ExecutorChoices::default(), PrecisionChoice::Auto);
    let det = needed_for(repo.path(), "paddleocr_det_trt_uint8", &auto).expect("reads");
    let rec = needed_for(repo.path(), "paddleocr_rec_trt_uint8", &auto).expect("reads");
    assert_eq!((det.len(), rec.len()), (1, 1));
    assert_eq!(det[0].family, Family::Ocr);
    assert!(det[0].shapes.contains(&(640, 640)) && det[0].shapes.len() == 9);
    assert!(rec[0].shapes.iter().all(|s| s.0 == 48) && rec[0].shapes.len() == 8);
    // the shapes are distinct: the build refuses a repeated profile
    let mut distinct = det[0].shapes.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), det[0].shapes.len());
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
