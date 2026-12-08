//! The engine's suppression of raw detector output against `apply_ensemble_nms`'s own survivors
//! (`tests/golden/raw_suppression_cases.json`, written once from the Python function): the same
//! boxes and scores to 1e-4, the same class ids and the same number of boxes.

use frame_engine::branches::raw_suppress::{
    IOU_THRESHOLD, MAX_CANDIDATES, MAX_DETECTIONS, suppress,
};
use serde_json::Value;

const CASES: &str = include_str!("golden/raw_suppression_cases.json");

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

#[test]
fn the_fixture_was_made_with_the_constants_the_port_has() {
    let doc: Value = serde_json::from_str(CASES).expect("fixture");
    let made = &doc["made_by"];
    assert_eq!(made["function"], "apply_ensemble_nms");
    assert_eq!(made["iou_thres"].as_f64(), Some(IOU_THRESHOLD));
    assert_eq!(made["max_det"].as_u64(), Some(MAX_DETECTIONS as u64));
    assert_eq!(made["max_nms"].as_u64(), Some(MAX_CANDIDATES as u64));
    assert_eq!(made["agnostic"], false);
    assert!(made["classes"].is_null());
    assert!(doc["cases"].as_array().expect("cases").len() >= 100);
}

#[test]
fn every_case_keeps_the_boxes_apply_ensemble_nms_kept() {
    let doc: Value = serde_json::from_str(CASES).expect("fixture");
    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let rows = case["raw"].as_array().expect("raw");
        // an empty image has no row to say how wide it is
        let cols = rows.first().map_or(7, |r| r.as_array().expect("row").len());
        let values: Vec<f32> = rows
            .iter()
            .flat_map(|r| floats(r).into_iter().map(|v| v as f32))
            .collect();
        let got = suppress(&values, cols, case["conf_thres"].as_f64().expect("floor"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = case["kept"].as_array().expect("kept");
        assert_eq!(got.len(), want.len(), "{name}: number of boxes");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let rect = floats(&w["box"]);
            for (a, b) in g.rect.iter().zip(&rect) {
                assert!(
                    (f64::from(*a) - b).abs() < 1e-4,
                    "{name}[{i}]: box {a} vs {b}"
                );
            }
            let score = w["score"].as_f64().expect("score");
            assert!(
                (f64::from(g.score) - score).abs() < 1e-4,
                "{name}[{i}]: score"
            );
            assert_eq!(
                i64::from(g.class),
                w["class_id"].as_i64().expect("class"),
                "{name}[{i}]"
            );
        }
    }
}

#[test]
fn a_badly_shaped_answer_or_floor_is_an_error() {
    assert!(
        suppress(&[0.0; 7], 6, 0.25).is_err(),
        "7 values are not rows of 6"
    );
    assert!(suppress(&[0.0; 5], 5, 0.25).is_err(), "no class column");
    assert!(suppress(&[], 6, 1.5).is_err(), "floor above 1");
    assert_eq!(suppress(&[], 6, 0.25).expect("no rows"), []);
}
