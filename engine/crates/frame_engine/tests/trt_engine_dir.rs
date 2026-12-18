//! The engine reader against the Python writer (plan 09 section 4.4): every case of
//! `tests/golden/trt_engine_cases.json` (written by `scripts/codegen/frame_engine_trt_goldens.py`
//! from `export/trt/engine_key.py`) is laid out on disk as the generator laid it out and checked
//! here; the refusal, its status, field and both values, is the golden's word for word.
//!
//! The three checks only the installer makes (`onnx_sha256`, `build.autocast`,
//! `build.calibration_sha256`, section 4.4 step 6) are not the frame engine's: a case that asks for
//! one of them is counted and skipped, and the skip list is pinned so it cannot grow unnoticed.

use std::fs;
use std::path::{Path, PathBuf};

use frame_engine::models::trt::engine_dir::{
    CHECK_ORDER, Expected, RECIPE_VERSION, Refusal, Status, check_engine, covers, verdict,
};
use frame_engine::models::trt::engine_json::{ShapeRange, read_engine_json};
use serde_json::Value;

const GOLDEN: &str = include_str!("golden/trt_engine_cases.json");

/// Fields of a golden request the frame engine never knows.
const INSTALLER_ONLY: [&str; 3] = ["onnx_sha256", "autocast", "calibration_sha256"];

fn golden() -> Value {
    serde_json::from_str(GOLDEN).expect("the committed cases are JSON")
}

fn text(v: &Value, key: &str) -> String {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("{key} is text"))
        .to_owned()
}

fn int(v: &Value, key: &str) -> i64 {
    v[key]
        .as_i64()
        .unwrap_or_else(|| panic!("{key} is a number"))
}

/// The golden request, or `None` when it names a check only the installer makes.
fn expected(v: &Value) -> Option<Expected> {
    if INSTALLER_ONLY.iter().any(|k| v.get(*k).is_some()) {
        return None;
    }
    let pair = |s: &Value| {
        let pair = s.as_array().expect("a pair");
        (
            pair[0].as_u64().expect("h") as usize,
            pair[1].as_u64().expect("w") as usize,
        )
    };
    let profiles = v["profiles"]
        .as_array()
        .expect("profiles")
        .iter()
        .map(|p| ShapeRange {
            min: pair(&p["min"]),
            opt: pair(&p["opt"]),
            max: pair(&p["max"]),
        })
        .collect();
    Some(Expected {
        model: text(v, "model"),
        version: int(v, "version"),
        source_sha256: text(v, "source_sha256"),
        model_json_sha256: text(v, "model_json_sha256"),
        safetensors_sha256: text(v, "safetensors_sha256"),
        trt_version: text(v, "trt_version"),
        trt_lib_version: int(v, "trt_lib_version"),
        trt_cuda: text(v, "trt_cuda"),
        compute_capability: text(v, "compute_capability"),
        card_name: text(v, "card_name"),
        precision: text(v, "precision"),
        profiles,
        max_batch: int(v, "max_batch") as usize,
        tf32: v["tf32"].as_bool().expect("tf32"),
        recipe: int(v, "recipe"),
    })
}

/// Lays out a folder spec under `root` as the generator's `write_folder` does.
fn write_folder(root: &Path, spec: &Value) -> PathBuf {
    let name = text(spec, "folder");
    let linked = spec["folder_is_symlink"].as_bool().unwrap_or(false);
    let real = root.join(if linked {
        format!("{name}.real")
    } else {
        name.clone()
    });
    fs::create_dir_all(&real).expect("a folder");
    for (file, content) in spec["files"].as_object().expect("files") {
        let body = match content {
            Value::String(s) => s.clone(),
            other => serde_json::to_string_pretty(other).expect("a document") + "\n",
        };
        fs::write(real.join(file), body).expect("a file");
    }
    if let Some(links) = spec.get("links").and_then(Value::as_object) {
        for (file, target) in links {
            std::os::unix::fs::symlink(target.as_str().expect("a target"), real.join(file))
                .expect("a link");
        }
    }
    if linked {
        std::os::unix::fs::symlink(format!("{name}.real"), root.join(&name)).expect("a link");
    }
    root.join(name)
}

fn refusal_json(r: &Refusal) -> Value {
    serde_json::json!({
        "status": r.status.name(),
        "field": r.field,
        "expected": r.expected,
        "found": r.found,
    })
}

#[test]
fn the_check_order_and_recipe_are_the_writers() {
    let doc = golden();
    let order: Vec<&str> = doc["check_order"]
        .as_array()
        .expect("order")
        .iter()
        .map(|v| v.as_str().expect("a field"))
        .collect();
    assert_eq!(order, CHECK_ORDER);
    assert_eq!(doc["recipe_version"].as_i64(), Some(RECIPE_VERSION));
}

#[test]
fn every_folder_case_is_answered_as_the_python_reader_answers_it() {
    let doc = golden();
    let mut skipped = Vec::new();
    let mut replayed = 0;
    for case in doc["cases"].as_array().expect("cases") {
        let name = text(case, "name");
        let Some(want) = expected(&case["expected"]) else {
            skipped.push(name);
            continue;
        };
        let scratch = tempfile::tempdir().expect("scratch");
        let folder = write_folder(scratch.path(), case);
        let got = check_engine(&folder, &want);
        match (&got, &case["refusal"]) {
            (Ok(_), Value::Null) => {}
            (Err(r), want) if !want.is_null() => assert_eq!(&refusal_json(r), want, "{name}"),
            (got, want) => panic!("{name}: got {got:?}, the golden says {want}"),
        }
        replayed += 1;
    }
    assert_eq!(
        skipped,
        ["onnx_changed", "autocast_changed", "calibration_changed"]
    );
    assert!(replayed >= 45, "only {replayed} cases replayed");
}

#[test]
fn of_several_folders_the_verdict_is_the_python_readers() {
    let doc = golden();
    let mut skipped = Vec::new();
    for case in doc["verdict_cases"].as_array().expect("verdict cases") {
        let name = text(case, "name");
        let Some(want) = expected(&case["expected"]) else {
            skipped.push(name);
            continue;
        };
        let scratch = tempfile::tempdir().expect("scratch");
        let trt = scratch.path().join("trt");
        fs::create_dir(&trt).expect("trt/");
        for spec in case["folders"].as_array().expect("folders") {
            write_folder(&trt, spec);
        }
        let result = &case["result"];
        match verdict(&trt, &want) {
            Ok(current) => {
                let folder = current.dir.file_name().expect("a name").to_string_lossy();
                assert_eq!(result["current"].as_str(), Some(folder.as_ref()), "{name}");
            }
            Err(r) => {
                assert!(result["current"].is_null(), "{name}: {r}");
                assert_eq!(refusal_json(&r), result["refusal"], "{name}");
            }
        }
    }
    assert_eq!(skipped, ["a_stale_folder_beside_a_current_one"]);
}

#[test]
fn a_profile_built_for_a_larger_batch_is_stale() {
    let doc = golden();
    let case = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| text(c, "name") == "profile_built_for_a_larger_batch")
        .expect("the case");
    let want = expected(&case["expected"]).expect("a frame engine case");
    let scratch = tempfile::tempdir().expect("scratch");
    let folder = write_folder(scratch.path(), case);
    match check_engine(&folder, &want) {
        Err(r) => assert_eq!((r.status, r.field), (Status::Stale, "profiles")),
        Ok(_) => panic!("a batch-64 profile was accepted for a batch-16 config"),
    }
}

/// The `engine.json` text of the golden case `name`.
fn engine_json_of(doc: &Value, name: &str) -> String {
    let case = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| text(c, "name") == name)
        .unwrap_or_else(|| panic!("no case {name}"));
    serde_json::to_string(&case["files"]["engine.json"]).expect("a document")
}

#[test]
fn a_range_record_reads_as_its_three_shapes_and_covers_only_that_range_and_batch() {
    let doc = golden();
    let ocr = ShapeRange {
        min: (32, 32),
        opt: (736, 992),
        max: (1920, 1920),
    };
    let record = read_engine_json(&engine_json_of(&doc, "current_fp32_range")).expect("reads");
    let [profile] = &record.profiles[..] else {
        panic!("one range profile, got {:?}", record.profiles);
    };
    assert_eq!(profile.shapes, ocr);
    assert_eq!(ocr.to_string(), "32x32..1920x1920 (opt 736x992)");
    let max = profile.max as usize;
    assert!(covers(&record, &ocr, max));
    assert!(!covers(&record, &ocr, max + 1), "another largest batch");
    // a shape inside the range is served by it, but is not the profile the engine was built by
    assert!(ocr.contains((736, 992)) && !ocr.contains((1952, 32)) && !ocr.contains((16, 32)));
    assert!(!covers(&record, &ShapeRange::fixed((736, 992)), max));
    let other_opt = ShapeRange {
        opt: (640, 640),
        ..ocr
    };
    assert!(!covers(&record, &other_opt, max));
    // a fixed engine does not cover the OCR range
    let fixed = read_engine_json(&engine_json_of(&doc, "current_fp32")).expect("reads");
    assert!(!covers(&fixed, &ocr, fixed.profiles[0].max as usize));
    let own = fixed.profiles[0].shapes;
    assert_eq!(own.only(), Some(own.min), "a fixed shape is one shape");
    assert!(covers(&fixed, &own, fixed.profiles[0].max as usize));
}
