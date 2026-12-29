//! The rules of the plates branch: which boxes are searched, which finds are kept, which are read, and
//! what of a reading is a text (against the product's own answers, `plate_text.json`).

use std::path::Path;

use serde_json::Value;

use super::*;

fn repository() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn json(path: &str) -> Value {
    let text = std::fs::read_to_string(repository().join(path)).expect("a tracked file");
    serde_json::from_str(&text).expect("JSON")
}

/// The product's rules, as the engine carries them.
fn rules() -> PlateRules {
    let spaces = json("contracts/json/vision_spaces.json");
    serde_json::from_value(spaces["defaults"]["plates"].clone()).expect("the plate rules")
}

/// A search of plates by the models `plate_det` and `plate_read`.
pub(crate) fn spec(inside: PlateSearch, if_detected: Option<&[u32]>) -> PlatesSpec {
    let plan = br#"{"version": 1, "branches": ["region", "ocr"],
        "region_detector": {"model": "plate_det", "input_size": 640, "letterbox_fill": 114, "confidence_floor": 0.5},
        "ocr": {"detector": "d", "recogniser": "r", "batch": 1, "max_lines": 1, "det_side": 64,
                "line_reader": {"model": "plate_read", "width": 128, "height": 64, "alphabet": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_", "pad_char": "_"}}}"#;
    let plan = crate::wire::parse_plan(plan, true, false).expect("a plan");
    PlatesSpec {
        detector: plan.region_detector.expect("a detector"),
        reader: plan.ocr.and_then(|o| o.line_reader).expect("a reader"),
        inside,
        if_detected: if_detected.map(|classes| classes.iter().copied().collect()),
        rules: rules(),
    }
}

fn vehicle(at: usize, bbox: [f64; 4]) -> SearchBox {
    SearchBox {
        vehicle: Some(at),
        bbox,
    }
}

fn found(rows: &[([f64; 4], f64)]) -> Found {
    Found {
        boxes: rows.iter().map(|row| row.0).collect(),
        scores: rows.iter().map(|row| row.1).collect(),
        classes: vec![0; rows.len()],
    }
}

const LEFT: [f64; 4] = [0.0, 0.0, 0.5, 1.0];
const RIGHT: [f64; 4] = [0.5, 0.0, 1.0, 1.0];

#[test]
fn the_detected_boxes_of_the_named_classes_are_searched_best_first() {
    let detected = Detected {
        classes: &[2, 0, 7, -1],
        scores: &[0.5, 0.99, 0.8, 0.9],
        boxes: &[LEFT, WHOLE, RIGHT, WHOLE],
    };
    let inside = PlateSearch::Detected(BTreeSet::from([2, 7]));
    let areas = search_boxes(&spec(inside.clone(), None), Some(detected));
    assert_eq!(areas, Ok(vec![vehicle(2, RIGHT), vehicle(0, LEFT)]));
    let failed = Err(BranchState::Error(DEPENDENCY_FAILED));
    assert_eq!(search_boxes(&spec(inside, None), None), failed);
}

#[test]
fn no_more_than_the_best_256_vehicles_are_searched() {
    let classes = [2; 300];
    let scores: Vec<f32> = (0..300).map(|n| n as f32 / 300.0).collect();
    let boxes = [LEFT; 300];
    let detected = Detected {
        classes: &classes,
        scores: &scores,
        boxes: &boxes,
    };
    let inside = PlateSearch::Detected(BTreeSet::from([2]));
    let areas = search_boxes(&spec(inside, None), Some(detected)).expect("boxes");
    assert_eq!(areas.len(), 256);
    assert_eq!(
        (areas[0].vehicle, areas[255].vehicle),
        (Some(299), Some(44))
    );
}

#[test]
fn a_condition_is_about_the_detections_whatever_is_searched() {
    let of = |classes| Detected {
        classes,
        scores: &[0.9],
        boxes: &[LEFT],
    };
    let whole = vec![SearchBox {
        vehicle: None,
        bbox: WHOLE,
    }];
    let asked = spec(PlateSearch::WholeFrame, Some(&[2]));
    assert_eq!(search_boxes(&asked, Some(of(&[2]))), Ok(whole.clone()));
    assert_eq!(
        search_boxes(&asked, Some(of(&[3]))),
        Err(BranchState::NotRun)
    );
    let failed = Err(BranchState::Error(DEPENDENCY_FAILED));
    assert_eq!(search_boxes(&asked, None), failed);
    // without a condition the detections do not matter
    let free = spec(PlateSearch::WholeFrame, None);
    assert_eq!(search_boxes(&free, None), Ok(whole));
    let given = spec(PlateSearch::Boxes(vec![LEFT, RIGHT]), None);
    let boxes = Ok(vec![vehicle(0, LEFT), vehicle(1, RIGHT)]);
    assert_eq!(search_boxes(&given, None), boxes);
}

#[test]
fn a_plate_is_placed_in_the_frame_by_its_vehicle() {
    let area = [0.2, 0.4, 0.6, 0.6];
    let rows = keep(
        &[vehicle(3, area)],
        &[found(&[([0.25, 0.5, 0.75, 1.0], 0.9)])],
        &rules(),
    );
    let [row] = &rows[..] else {
        panic!("one plate: {rows:?}");
    };
    assert_eq!((row.vehicle, row.score), (Some(3), 0.9));
    for (got, wanted) in row.bbox.iter().zip([0.3, 0.5, 0.5, 0.6]) {
        assert!((got - wanted).abs() < 1e-12, "{:?}", row.bbox);
    }
}

#[test]
fn a_vehicle_keeps_its_two_best_plates_and_a_whole_frame_keeps_all() {
    let three = found(&[
        ([0.0, 0.0, 0.1, 0.1], 0.6),
        ([0.3, 0.3, 0.4, 0.4], 0.9),
        ([0.6, 0.6, 0.7, 0.7], 0.8),
    ]);
    let scores = |areas: &[SearchBox]| {
        let found = vec![three.clone(); areas.len()];
        let rows = keep(areas, &found, &rules());
        rows.iter()
            .map(|r| (r.vehicle, r.score))
            .collect::<Vec<_>>()
    };
    let (first, second) = (Some(5), Some(1));
    assert_eq!(
        scores(&[vehicle(5, LEFT), vehicle(1, RIGHT)]),
        [(first, 0.9), (first, 0.8), (second, 0.9), (second, 0.8)]
    );
    let whole = SearchBox {
        vehicle: None,
        bbox: WHOLE,
    };
    assert_eq!(scores(&[whole]), [(None, 0.9), (None, 0.8), (None, 0.6)]);
}

#[test]
fn a_plate_two_vehicles_show_is_answered_once_with_the_better_score() {
    let areas = [vehicle(0, WHOLE), vehicle(1, WHOLE)];
    let plate = [0.4, 0.4, 0.6, 0.5];
    // 0.02 of 0.2 to the right: an overlap of 0.18 / 0.22, over the half
    let near = [0.42, 0.4, 0.62, 0.5];
    let rows = keep(
        &areas,
        &[found(&[(plate, 0.7)]), found(&[(near, 0.8)])],
        &rules(),
    );
    assert_eq!(rows.len(), 1);
    assert_eq!((rows[0].vehicle, rows[0].score), (Some(1), 0.8));
    // two finds of one vehicle are the detector's own business
    let one = keep(
        &areas[..1],
        &[found(&[(plate, 0.7), (near, 0.8)])],
        &rules(),
    );
    assert_eq!(one.len(), 2);
}

#[test]
fn the_best_plates_high_enough_are_read() {
    let row = |score, high: f64| PlateRow {
        vehicle: None,
        bbox: [0.0, 0.0, 0.1, high],
        score,
        text: String::new(),
        text_score: 0.0,
    };
    // 1000 pixels: 32 is read, 31 is not
    let rows = [row(0.9, 0.031), row(0.5, 0.032), row(0.8, 0.5)];
    assert_eq!(to_read(&rows, 1000, &rules()), [1, 2]);
    let few = PlateRules {
        read_per_photo: 1,
        ..rules()
    };
    assert_eq!(to_read(&rows, 1000, &few), [2]);
}

#[test]
fn a_reading_is_the_text_the_product_makes_of_it() {
    let rules = rules().text;
    let golden = json("tests/fixtures/vision/mapping/plate_text.json");
    let cases = golden["cases"].as_array().expect("cases");
    assert!(cases.len() > 40);
    for case in cases {
        let reading = case["reading"].as_str().expect("a reading");
        let mean = case["confidence"].as_f64().expect("a number") as f32;
        let read = LineRead {
            text: reading.to_owned(),
            mean,
            lowest: 0.0,
        };
        let text = case["text"].as_str().expect("a text");
        let wanted = (!text.is_empty()).then(|| (text.to_owned(), mean));
        assert_eq!(text_of(&read, &rules), wanted, "{reading}");
    }
}
