//! Number plates in the photo flow on the host fake: which calls a plan with plates makes and in which
//! order, what it answers, what it reserves; and that a photo of the product, whose plan names no
//! plates, is worked on as before plates existed.

use super::*;
use crate::branches::plates::PlateRow;
use crate::branches::plates::tests::spec as plate_spec;
use crate::wire::branch_status::DEPENDENCY_FAILED;
use crate::wire::plan::PlateSearch;

/// The library's photo: every branch an ingest runs on a frame, with its renditions.
const LIBRARY: &str = r#"{"version": 1, "branches": ["detect", "embed_frame", "embed_crops", "faces", "face_embed", "ocr", "signals"], "crops": "inline",
    "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114},
    "embed": {"model": "pe", "size": 336}, "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32},
    "faces": {"detector": "scrfd", "input_size": 64, "recogniser": "arcface", "batch": 2, "score_min": 0.5, "nms": 0.4, "max_faces": 50},
    "ocr": {"detector": "tdet", "recogniser": "trec", "batch": 2, "max_lines": 10, "det_side": 64, "det_limit": "max"},
    "derivatives": [{"name": "grid", "side": 360, "quality": 80}]}"#;

/// The jobs and calls of a photo in order, without the clock's and the region's own readings.
fn steps(b: &Bed) -> Vec<String> {
    let steps = b.fake.events().into_iter().map(|event| match event {
        Event::Call { model, shape, .. } => format!("call {model} {shape:?}"),
        other => format!("{other:?}"),
    });
    steps.collect()
}

/// Recorded from the engine before it had plates.
const LIBRARY_STEPS: [&str; 18] = [
    "Decode { bytes: [1228800, 338688, 12288, 12288], fills: [Some(114), None, Some(0), None] }",
    "call det [1, 3, 640, 640]",
    "call pe [1, 3, 336, 336]",
    "call scrfd [1, 3, 64, 64]",
    "call tdet [1, 3, 64, 64]",
    "Launch { writes: 0, blur: 0 }",
    "Launch { writes: 1, blur: 4 }",
    "call pe_crop [3, 3, 224, 224]",
    "Crop([158, 84, 470, 502])",
    "Crop([0, 0, 48, 16])",
    "Crop([938, 656, 1000, 750])",
    "Launch { writes: 0, blur: 1 }",
    "Warps([1])",
    "call arcface [1, 3, 112, 112]",
    "Launch { writes: 0, blur: 0 }",
    "Warps([1])",
    "call trec [1, 3, 48, 320]",
    "Renditions([((360, 270), true)])",
];

#[tokio::test]
async fn a_library_photo_runs_the_calls_it_ran_before_plates_and_reserves_the_same() {
    let b = bed();
    let points = [-0.4, -0.3, 0.4, -0.3, 0.0, 0.1, -0.3, 0.5, 0.3, 0.5];
    b.fake.set(|s| {
        s.face_fires = vec![(54, 0.9, [1.0; 4], points)];
        s.text_bars = vec![(4, 50, 10, 18, 0.9)];
    });
    let answer = b.flow.process(photo(LIBRARY)).await.expect("answer");
    assert!(answer.branches.values().all(|s| *s == BranchState::Ok));
    assert_eq!(steps(&b), LIBRARY_STEPS);
    let photo = photo(LIBRARY);
    let runs = Runs::of(&photo.plan, None);
    let widths = [
        runs.widths(&photo.plan, (1000, 750)),
        runs.widths_after_decode(&photo, (1000, 750)),
    ];
    assert_eq!(widths, [vec![640, 336, 224, 64, 64], vec![224, 360]]);
    assert_released(&b).await;
}

/// A detector alone; the plates are put on it.
const DETECT: &str = r#"{"version": 1, "branches": ["detect"],
    "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}}"#;

/// Two cars and a dog in the canvas of the 1000 x 750 photo.
const CARS: [[f32; 6]; 3] = [
    [100.0, 100.0, 300.0, 300.0, 0.9, 2.0],
    [350.0, 200.0, 550.0, 350.0, 0.8, 2.0],
    [10.0, 90.0, 40.0, 130.0, 0.7, 16.0],
];
/// A plate in the plate detector's canvas, and a score at its floor.
const PLATE: [f32; 6] = [200.0, 400.0, 440.0, 500.0, 0.75, 0.0];

/// Cars, a plate on each, and what is read of the first two.
fn bed_of_cars() -> Bed {
    let b = bed();
    b.fake.set(|s| {
        s.detections = CARS.to_vec();
        let mut rows = PLATE.to_vec();
        rows.resize(300 * 6, 0.0);
        s.outputs_by_model
            .insert("plate_det".into(), (vec![1, 300, 6], rows));
        // the reader's alphabet is 0-9A-Z and the pad character, class 36
        s.readings = [vec![10, 7, 36], vec![11, 8, 9]].into();
    });
    b
}

fn with_plates(plan: &str, inside: PlateSearch, if_detected: Option<&[u32]>) -> Photo {
    let mut photo = photo(plan);
    photo.plan.plates = Some(plate_spec(inside, if_detected));
    photo
}

fn plates_alone(inside: PlateSearch) -> Photo {
    let mut photo = with_plates(DETECT, inside, None);
    (photo.plan.branches, photo.plan.detector) = (Vec::new(), None);
    photo
}

fn of_cars() -> PlateSearch {
    PlateSearch::Detected([2].into())
}

fn models(b: &Bed) -> Vec<String> {
    b.fake.calls().into_iter().map(|(model, _)| model).collect()
}

fn fail(b: &Bed, model: &str) {
    let boom = CallError::Model {
        code: "Internal".into(),
        message: "boom".into(),
    };
    b.fake.set(|s| {
        s.fail.insert(model.into(), boom);
    });
}

#[track_caller]
fn near(got: [f64; 4], wanted: [f64; 4]) {
    let same = got.iter().zip(wanted).all(|(g, w)| (g - w).abs() < 1e-9);
    assert!(same, "{got:?} is not {wanted:?}");
}

const MODEL_FAILED: BranchState = BranchState::Error(MODEL_ERROR);

/// The plate of each car as a share of the photo. The first car is 313 pixels square at (0.15625,
/// 0.041667), so its canvas has no bars; the second is 312 x 234 at (0.546875, 0.25), under a bar
/// of 80.
const ON_CARS: [[f64; 4]; 2] = [
    [0.253_906_25, 0.302_083_333_333, 0.371_093_75, 0.367_187_5],
    [0.644_531_25, 0.458_333_333_333, 0.761_718_75, 0.523_437_5],
];

#[tokio::test]
async fn the_plate_of_each_vehicle_is_found_and_read_from_the_photos_own_frame() {
    let b = bed_of_cars();
    let answer = b.flow.process(with_plates(DETECT, of_cars(), None)).await;
    let answer = answer.expect("answer");
    let calls = [
        ("det", [1, 3, 640, 640]),
        ("plate_det", [1, 3, 640, 640]),
        ("plate_det", [1, 3, 640, 640]),
        ("plate_read", [1, 3, 64, 128]),
        ("plate_read", [1, 3, 64, 128]),
    ];
    assert_eq!(
        b.fake.calls(),
        calls.map(|(m, shape)| (m.to_owned(), shape))
    );
    let decodes = |e: &Event| matches!(e, Event::Decode { .. });
    assert_eq!(b.fake.events().iter().filter(|e| decodes(e)).count(), 1);
    let plates = answer.plates.expect("plates");
    assert_eq!(plates.state, BranchState::Ok);
    let [first, second] = &plates.rows[..] else {
        panic!("two plates: {:?}", plates.rows);
    };
    near(first.bbox, ON_CARS[0]);
    near(second.bbox, ON_CARS[1]);
    assert_eq!((first.vehicle, second.vehicle), (Some(0), Some(1)));
    assert_eq!((first.score, second.score), (0.75, 0.75));
    let read = |row: &PlateRow| (row.text.clone(), row.text_score);
    assert_eq!(read(first), ("A7".to_owned(), 0.875));
    assert_eq!(read(second), ("B89".to_owned(), 0.875));
    // the plates are no branch of the protocol and no output of it
    assert_eq!(answer.branches.len(), 1);
    assert!(
        answer
            .outputs
            .iter()
            .all(|(name, _)| !name.contains("plate"))
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_photo_with_no_vehicle_makes_no_plate_call() {
    let b = bed_of_cars();
    let trucks = PlateSearch::Detected([7].into());
    let answer = b.flow.process(with_plates(DETECT, trucks, None)).await;
    let plates = answer.expect("answer").plates;
    assert_eq!(plates, Some(PlatesAnswer::none(BranchState::Ok)));
    assert_eq!(models(&b), ["det"]);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_reader_that_fails_leaves_the_places_of_the_plates() {
    let b = bed_of_cars();
    fail(&b, "plate_read");
    let answer = b.flow.process(with_plates(DETECT, of_cars(), None)).await;
    let answer = answer.expect("the photo goes on");
    assert_eq!(answer.branches["detect"], BranchState::Ok);
    let plates = answer.plates.expect("plates");
    assert_eq!(plates.state, MODEL_FAILED);
    assert_eq!(plates.rows.len(), 2);
    near(plates.rows[1].bbox, ON_CARS[1]);
    assert!(
        plates
            .rows
            .iter()
            .all(|r| r.text.is_empty() && r.text_score == 0.0)
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_failed_detector_ends_the_plates_and_not_the_photo() {
    for (model, state) in [
        ("plate_det", MODEL_FAILED),
        ("det", BranchState::Error(DEPENDENCY_FAILED)),
    ] {
        let b = bed_of_cars();
        fail(&b, model);
        let answer = b.flow.process(with_plates(DETECT, of_cars(), None)).await;
        let answer = answer.expect("the photo goes on");
        assert_eq!(answer.status, "ok");
        assert_eq!(answer.plates, Some(PlatesAnswer::none(state)));
        assert!(!models(&b).contains(&"plate_read".to_owned()));
        assert_released(&b).await;
    }
}

#[tokio::test]
async fn a_condition_that_does_not_hold_runs_no_plate_model() {
    let b = bed_of_cars();
    let whole = || PlateSearch::WholeFrame;
    let unmet = with_plates(DETECT, whole(), Some(&[7]));
    let answer = b.flow.process(unmet).await.expect("answer");
    let not_run = PlatesAnswer::none(BranchState::NotRun);
    assert_eq!(answer.plates, Some(not_run));
    assert_eq!(models(&b), ["det"]);
    let met = with_plates(DETECT, whole(), Some(&[16]));
    let answer = b.flow.process(met).await.expect("answer");
    assert_eq!(answer.plates.expect("plates").rows.len(), 1);
}

#[tokio::test]
async fn plates_alone_are_a_plan_of_no_branch() {
    let b = bed_of_cars();
    let answer = b.flow.process(plates_alone(PlateSearch::WholeFrame)).await;
    let answer = answer.expect("answer");
    assert_eq!(answer.status, "ok");
    assert!(answer.branches.is_empty());
    let plates = answer.plates.expect("plates");
    let [plate] = &plates.rows[..] else {
        panic!("one plate: {:?}", plates.rows);
    };
    // 1000 x 750 on a canvas of 640: a scale of 0.64 under a bar of 80
    near(plate.bbox, [0.3125, 0.666_666_666_667, 0.6875, 0.875]);
    assert_eq!((plate.vehicle, &*plate.text), (None, "A7"));
    assert_eq!(models(&b), ["plate_det", "plate_read"]);
    let text = b.flow.metrics.render();
    for stage in ["region", "ocr_rec"] {
        let series = format!("op_frame_engine_stage_observations_total{{stage=\"{stage}\"}} 1");
        assert!(text.contains(&series), "{text}");
    }
    assert!(text.contains("op_frame_engine_plan_photos_total{plan=\"plates\"} 1"));
    assert_released(&b).await;
}

#[tokio::test]
async fn the_boxes_of_the_call_are_searched_as_they_are_given() {
    let b = bed_of_cars();
    let [first, second] = [
        [0.156_25, 0.041_666_666_667, 0.468_75, 0.458_333_333_333],
        [0.546_875, 0.25, 0.859_375, 0.5625],
    ];
    let photo = plates_alone(PlateSearch::Boxes(vec![second, first]));
    let answer = b.flow.process(photo).await.expect("answer");
    let rows = answer.plates.expect("plates").rows;
    let order: Vec<_> = rows.iter().map(|row| row.vehicle).collect();
    assert_eq!(order, [Some(0), Some(1)]);
    near(rows[0].bbox, ON_CARS[1]);
    near(rows[1].bbox, ON_CARS[0]);
}

/// The scratch of a resample is the widest output's: a photo is held to the reader's width too, and
/// from before the decode to after it.
#[tokio::test]
async fn the_budget_counts_the_plate_detector_and_the_reader() {
    let mut photo = plates_alone(PlateSearch::WholeFrame);
    let spec = photo.plan.plates.as_mut().expect("plates");
    (spec.detector.input_size, spec.reader.width) = (320, 512);
    let runs = Runs::of(&photo.plan, None);
    let size = (1000, 750);
    assert_eq!(runs.widths(&photo.plan, size), [320, 512]);
    assert_eq!(runs.widths_after_decode(&photo, size), [320, 512]);
    // 2,250,000 bytes of frame and 750 x 512 x 12 = 4,608,000 of the reader; 2,880,000 of the detector
    let b = bed_with(64 * MIB, 4 * MIB, 6_000_000, 4);
    let refused = b.flow.process(photo).await.expect_err("over the budget");
    let why = format!("{refused:?}");
    assert!(why.contains("exceed the whole budget"), "{why}");
}
