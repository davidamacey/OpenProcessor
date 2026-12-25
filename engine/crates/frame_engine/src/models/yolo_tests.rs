use crate::models::job::InferJob;
use yolors::arch::Template;
use yolors::{Detection, Detections};

use super::*;
use crate::models::wired::test_support::wiring;

#[path = "yolo/classify_tests.rs"]
mod classify;

/// The tiny detector whose convolutions all have a tensor-core form.
fn fp16_capable() -> (Manifest, Spec) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures/tiny_detect_w8");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("the yolo26 template")
        .with_scale("t", [0.33, 0.25, 256.0]);
    let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
    (manifest, spec)
}

#[test]
fn the_lease_of_a_detector_is_the_largest_plan_of_the_precision_it_serves() {
    let (manifest, spec) = fp16_capable();
    let program = lower(&spec, manifest.input_hw().expect("a size"))
        .expect("lowers")
        .program;
    // the planners' own figures, not the session's shape function
    let largest = |precision| {
        (1..=4)
            .map(|b| {
                yolors::plan::arena(&program, b, precision)
                    .expect("a plan")
                    .total_bytes
            })
            .max()
            .expect("a size")
    };
    let lease = |precision| {
        YoloBuilder::with_spec_at(&manifest, &spec, wiring(4), precision)
            .expect("a detector")
            .session_bytes()
            .expect("a plan")
    };
    assert_eq!(lease(Precision::Fp32), largest(Precision::Fp32));
    assert_eq!(lease(Precision::Fp16), largest(Precision::Fp16));
    assert!(lease(Precision::Fp16) < lease(Precision::Fp32));
}

#[test]
fn the_lease_of_a_shape_set_is_the_largest_plan_over_every_shape_at_the_sessions_precision() {
    let (manifest, spec) = fp16_capable();
    let side = manifest.input_hw().expect("a size").0;
    let shapes = [(side, side), (side, side + 32), (side + 32, side)];
    let programs: Vec<Program> = shapes
        .iter()
        .map(|&hw| lower(&spec, hw).expect("lowers").program)
        .collect();
    for precision in [Precision::Fp32, Precision::Fp16] {
        // the planners' own figures, not the session's shape function
        let largest = programs
            .iter()
            .flat_map(|p| (1..=4).map(move |b| yolors::plan::arena(p, b, precision)))
            .map(|a| a.expect("a plan").total_bytes)
            .max()
            .expect("a size");
        let set = YoloBuilder::with_shapes(&spec, wiring(4), precision, &shapes)
            .expect("a set")
            .session_bytes()
            .expect("a plan");
        assert_eq!(set, largest, "{precision:?}");
        let square = YoloBuilder::with_shapes(&spec, wiring(4), precision, &shapes[..1])
            .expect("one shape")
            .session_bytes()
            .expect("a plan");
        assert!(square < set, "a rectangle needs more than the square here");
    }
    assert_eq!(
        YoloBuilder::with_shapes(&spec, wiring(4), Precision::Fp32, &shapes)
            .expect("a set")
            .plan()
            .shapes(),
        shapes
    );
    assert!(YoloBuilder::with_shapes(&spec, wiring(4), Precision::Fp32, &[]).is_err());
}

/// A session that records the shape each run was asked for.
/// The shape and batch of each run.
type Seen = std::sync::Arc<std::sync::Mutex<Vec<((usize, usize), usize)>>>;

struct Recording(Seen);

impl DetectRun for Recording {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        Ok(None)
    }

    fn detect(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        self.0.lock().expect("lock").push((hw, batch));
        Ok(vec![answer(&[]); batch])
    }
}

fn call(id: u64, shape: &[i64]) -> InferJob {
    crate::models::wired::test_support::job_of(id, shape, 0x1000 * id)
}

#[test]
fn a_call_runs_at_its_own_shape_whatever_other_calls_ran_before_it() {
    let seen = Seen::default();
    let mut forward = YoloForward::new(Recording(std::sync::Arc::clone(&seen)));
    let wide = call(1, &[2, 3, 384, 640]);
    let tall = call(2, &[1, 3, 640, 384]);
    let square = call(3, &[3, 3, 640, 640]);
    let wide_again = call(4, &[1, 3, 384, 640]);
    for job in [&wide, &tall, &square, &wide_again, &tall] {
        forward.forward(&[job]).expect("a call");
    }
    assert_eq!(
        *seen.lock().expect("lock"),
        [
            ((384, 640), 2),
            ((640, 384), 1),
            ((640, 640), 3),
            ((384, 640), 1),
            ((640, 384), 1)
        ]
    );
    // two calls of one shape share a run; two shapes in one batch are refused, not run at one
    seen.lock().expect("lock").clear();
    forward.forward(&[&wide, &wide_again]).expect("one shape");
    assert_eq!(*seen.lock().expect("lock"), [((384, 640), 3)]);
    let refused = forward.forward(&[&wide, &tall]);
    assert!(matches!(refused, Err(Fault::Failed(m)) if m.contains("two input shapes")));
    assert_eq!(seen.lock().expect("lock").len(), 1, "nothing ran");
}

fn answer(rows: &[([f32; 4], f32, u32)]) -> Answer {
    Answer::Detections(Detections {
        rows: rows
            .iter()
            .map(|&(bbox, score, class)| Detection { bbox, score, class })
            .collect(),
    })
}

#[test]
fn detections_are_packed_as_the_servers_padded_rows() {
    let packed = pack(&[
        answer(&[
            ([1.0, 2.0, 3.0, 4.0], 0.9, 7),
            ([5.0, 6.0, 7.0, 8.0], 0.5, 2),
        ]),
        answer(&[]),
    ])
    .expect("packs");
    assert_eq!(packed.len(), 2 * OUTPUT_ROWS * 6);
    assert_eq!(
        &packed[..12],
        &[1.0, 2.0, 3.0, 4.0, 0.9, 7.0, 5.0, 6.0, 7.0, 8.0, 0.5, 2.0]
    );
    assert!(packed[12..].iter().all(|v| *v == 0.0), "zero padding");
    // and the branch's own filter (a row without a score is padding) reads them back
    let first = &packed[..OUTPUT_ROWS * 6];
    let back = yolors::Detections::from_rows(
        &first
            .chunks(6)
            .filter(|r| r[4] > 0.0)
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
    );
    assert_eq!(back.rows.len(), 2);
    assert_eq!(back.rows[1].class, 2);
}

#[test]
fn more_rows_than_the_output_holds_or_another_task_is_refused() {
    let many = answer(&vec![([0.0; 4], 1.0, 0); OUTPUT_ROWS + 1]);
    assert!(pack(&[many]).is_err());
    let other = Answer::Classes(yolors::Classification::from_padded(&[0.5, 0.5], 2));
    assert!(pack(&[other]).is_err());
}

/// What a session with suppression of its own was asked to run with, per run; or the rows an
/// end-to-end head gives (best first) when it has none.
struct Settable {
    own: Option<SuppressParams>,
    seen: std::sync::Arc<std::sync::Mutex<Vec<Option<Vec<SuppressParams>>>>>,
}

impl DetectRun for Settable {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        Ok(self.own)
    }

    fn detect(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        self.seen
            .lock()
            .expect("lock")
            .push(suppression.map(<[SuppressParams]>::to_vec));
        let rows = [([0.0; 4], 0.9, 1), ([1.0; 4], 0.5, 1), ([2.0; 4], 0.2, 1)];
        Ok(vec![answer(&rows); batch])
    }
}

fn own() -> SuppressParams {
    SuppressParams {
        rule: Suppress {
            conf: 0.25,
            iou: 0.7,
            agnostic: false,
        },
        max_det: 300,
    }
}

fn asking(mut job: InferJob, ask: CallSuppression) -> InferJob {
    job.suppression = ask;
    job
}

fn settable(own: Option<SuppressParams>) -> (YoloForward<Settable>, Seen2) {
    let seen = Seen2::default();
    let run = Settable {
        own,
        seen: std::sync::Arc::clone(&seen),
    };
    (YoloForward::new(run), seen)
}

type Seen2 = std::sync::Arc<std::sync::Mutex<Vec<Option<Vec<SuppressParams>>>>>;

#[test]
fn a_call_that_asks_nothing_leaves_the_models_own_settings() {
    let (mut forward, seen) = settable(Some(own()));
    forward.forward(&[&call(1, &[2, 3, 64, 64])]).expect("runs");
    assert_eq!(*seen.lock().expect("lock"), [None]);
}

#[test]
fn each_image_of_a_batch_gets_its_own_calls_values_over_the_models_own() {
    let (mut forward, seen) = settable(Some(own()));
    let strict = asking(
        call(1, &[2, 3, 64, 64]),
        CallSuppression {
            iou: Some(0.3),
            agnostic: Some(true),
            ..CallSuppression::NONE
        },
    );
    let plain = call(2, &[1, 3, 64, 64]);
    let capped = asking(
        call(3, &[1, 3, 64, 64]),
        CallSuppression {
            conf: Some(0.6),
            max_det: Some(5),
            ..CallSuppression::NONE
        },
    );
    forward.forward(&[&strict, &plain, &capped]).expect("runs");
    let rule = |conf, iou, agnostic| Suppress {
        conf,
        iou,
        agnostic,
    };
    let rows = seen.lock().expect("lock")[0].clone().expect("rows given");
    assert_eq!(
        rows,
        [
            SuppressParams {
                rule: rule(0.25, 0.3, true),
                max_det: 300
            },
            SuppressParams {
                rule: rule(0.25, 0.3, true),
                max_det: 300
            },
            own(),
            SuppressParams {
                rule: rule(0.6, 0.7, false),
                max_det: 5
            },
        ]
    );
}

#[test]
fn a_value_out_of_bounds_is_refused_naming_it_and_runs_nothing() {
    let (mut forward, seen) = settable(Some(own()));
    let bad = asking(
        call(1, &[1, 3, 64, 64]),
        CallSuppression {
            iou: Some(1.5),
            ..CallSuppression::NONE
        },
    );
    let refused = forward.forward(&[&bad]);
    assert!(
        matches!(&refused, Err(Fault::Refused { job: 0, message }) if message.contains("iou 1.5")),
        "{refused:?}"
    );
    assert!(seen.lock().expect("lock").is_empty(), "nothing ran");
}

#[test]
fn one_calls_bad_value_names_that_call_and_the_others_run_without_it() {
    let (mut forward, seen) = settable(Some(own()));
    let good = asking(
        call(1, &[1, 3, 64, 64]),
        CallSuppression {
            iou: Some(0.4),
            ..CallSuppression::NONE
        },
    );
    let bad = asking(
        call(2, &[2, 3, 64, 64]),
        CallSuppression {
            conf: Some(1.5),
            ..CallSuppression::NONE
        },
    );
    let plain = call(3, &[1, 3, 64, 64]);
    let refused = forward.forward(&[&good, &bad, &plain]);
    assert!(
        matches!(&refused, Err(Fault::Refused { job: 1, message }) if message.contains("conf 1.5")),
        "the second call is the one named: {refused:?}"
    );
    assert!(
        seen.lock().expect("lock").is_empty(),
        "nothing ran for the refused unit"
    );
    // the runtime runs the unit again without the refused call
    forward.forward(&[&good, &plain]).expect("the others run");
    let rows = seen.lock().expect("lock")[0].clone().expect("rows given");
    assert_eq!(rows.len(), 2, "one row per image of the two calls left");
}

/// One of the committed tiny models of the `yolors` crate: its manifest and architecture, the
/// scale `t` of the fixtures given to the family's template.
fn tiny(name: &str) -> (Manifest, Spec) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures")
        .join(name);
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
    let template = yolors::arch::Template::builtin(&manifest.architecture, task)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
    (manifest, spec)
}

#[test]
fn a_pose_manifest_is_served_with_rows_of_six_values_and_three_per_key_point() {
    let (manifest, spec) = tiny("tiny_pose26");
    let builder = YoloBuilder::with_spec(&manifest, &spec, wiring(4)).expect("a pose model");
    let kind = builder.plan().kind();
    assert_eq!(kind, RowKind::Pose { keypoints: 5 });
    assert_eq!(kind.row_width(), 6 + 3 * 5);
}

#[test]
fn key_points_without_a_visibility_are_refused_naming_their_width() {
    // the YOLO11 fixture's key points are x and y only; the engine answers triples
    let (manifest, spec) = tiny("tiny_pose11");
    let refused = YoloBuilder::with_spec(&manifest, &spec, wiring(4));
    assert!(
        matches!(&refused, Err(YoloError::KeypointValues(2))),
        "{:?}",
        refused.err()
    );
}

#[test]
fn a_detector_stays_a_box_detector_and_tasks_with_no_answer_form_are_refused_naming_the_task() {
    let (manifest, spec) = fp16_capable();
    let builder = YoloBuilder::with_spec(&manifest, &spec, wiring(4)).expect("a detector");
    assert_eq!(builder.plan().kind(), RowKind::Boxes);
    assert_eq!(RowKind::Boxes.row_width(), 6);
    for (name, task) in [
        ("tiny_seg26", Task::Segment),
        ("tiny_seg11", Task::Segment),
        ("tiny_obb26", Task::Obb),
    ] {
        let (manifest, spec) = tiny(name);
        let refused = YoloBuilder::with_spec(&manifest, &spec, wiring(4));
        assert!(
            matches!(&refused, Err(YoloError::Task(t)) if *t == task),
            "{name}: {:?}",
            refused.err()
        );
    }
}

/// A person of a pose answer: box, score, class and key points `(x, y, visibility)`.
type Person<'a> = ([f32; 4], f32, u32, &'a [(f32, f32, Option<f32>)]);

fn posed(rows: &[Person<'_>]) -> Answer {
    Answer::Posed(yolors::Poses {
        rows: rows
            .iter()
            .map(|&(bbox, score, class, points)| yolors::PosedDetection {
                detection: Detection { bbox, score, class },
                keypoints: points
                    .iter()
                    .map(|&(x, y, visible)| yolors::Keypoint { x, y, visible })
                    .collect(),
            })
            .collect(),
    })
}

#[test]
fn a_pose_models_rows_are_packed_with_their_key_points_as_zero_padded_rows() {
    let packed = pack_posed(
        &[
            posed(&[
                (
                    [1.0, 2.0, 3.0, 4.0],
                    0.9,
                    0,
                    &[(10.0, 11.0, Some(0.5)), (12.0, 13.0, Some(1.0))],
                ),
                ([5.0, 6.0, 7.0, 8.0], 0.4, 0, &[(0.0, 0.0, Some(0.0)); 2]),
            ]),
            posed(&[]),
        ],
        2,
    )
    .expect("packs");
    let width = 6 + 3 * 2;
    assert_eq!(packed.len(), 2 * OUTPUT_ROWS * width);
    assert_eq!(
        &packed[..width],
        &[
            1.0, 2.0, 3.0, 4.0, 0.9, 0.0, 10.0, 11.0, 0.5, 12.0, 13.0, 1.0
        ]
    );
    assert_eq!(&packed[width + 4..width + 6], &[0.4, 0.0]);
    assert!(
        packed[2 * width..].iter().all(|v| *v == 0.0),
        "zero padding"
    );
}

#[test]
fn a_pose_pack_refuses_what_is_not_a_pose_answer_or_whose_key_points_do_not_fit() {
    let wrong_count = posed(&[([0.0; 4], 0.9, 0, &[(1.0, 2.0, Some(1.0))])]);
    assert!(
        matches!(pack_posed(&[wrong_count], 2), Err(Fault::Failed(m)) if m.contains("1 key points"))
    );
    let no_visibility = posed(&[([0.0; 4], 0.9, 0, &[(1.0, 2.0, None)])]);
    assert!(
        matches!(pack_posed(&[no_visibility], 1), Err(Fault::Failed(m)) if m.contains("visibility"))
    );
    let boxes = answer(&[([0.0; 4], 0.9, 0)]);
    assert!(matches!(pack_posed(&[boxes], 1), Err(Fault::Failed(m)) if m.contains("another task")));
    let many = posed(&vec![
        ([0.0; 4], 1.0, 0, &[(0.0, 0.0, Some(1.0))][..]);
        OUTPUT_ROWS + 1
    ]);
    assert!(pack_posed(&[many], 1).is_err());
    // and the detector's pack refuses a pose model's answer
    let pose = posed(&[([0.0; 4], 0.9, 0, &[(1.0, 2.0, Some(1.0))])]);
    assert!(matches!(pack(&[pose]), Err(Fault::Failed(m)) if m.contains("another task")));
}

/// A session that answers the same pose rows for every image.
struct Posing;

impl DetectRun for Posing {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        Ok(None)
    }

    fn detect(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        let one = posed(&[([1.0, 2.0, 3.0, 4.0], 0.8, 0, &[(7.0, 8.0, Some(0.25))])]);
        Ok(vec![one; batch])
    }
}

#[test]
fn a_calls_floor_and_row_limit_apply_to_the_rows_of_a_pose_answer() {
    let points: &[(f32, f32, Option<f32>)] = &[(7.0, 8.0, Some(0.25))];
    let people = |scores: &[f32]| {
        let rows: Vec<Person<'_>> = scores.iter().map(|&s| ([0.0; 4], s, 0, points)).collect();
        posed(&rows)
    };
    let scores = |answer: &Answer| match answer {
        Answer::Posed(poses) => poses.rows.iter().map(|r| r.detection.score).collect(),
        _ => Vec::new(),
    };
    let floor = CallSuppression {
        conf: Some(0.25),
        ..CallSuppression::NONE
    };
    let kept: Vec<f32> = scores(&narrowed(people(&[0.8, 0.3, 0.25, 0.001]), &floor));
    assert_eq!(kept, [0.8, 0.3]);
    let limit = CallSuppression {
        max_det: Some(1),
        ..CallSuppression::NONE
    };
    let kept: Vec<f32> = scores(&narrowed(people(&[0.8, 0.3]), &limit));
    assert_eq!(kept, [0.8]);
}

#[test]
fn the_pose_forward_answers_output0_with_the_wide_rows_and_the_box_forward_refuses_them() {
    let call = call(1, &[2, 3, 64, 64]);
    let mut forward = YoloForward::of(Posing, RowKind::Pose { keypoints: 1 });
    let outputs = forward.forward(&[&call]).expect("a pose run");
    let out = &outputs[0][0];
    assert_eq!(out.name, OUTPUT);
    assert_eq!(out.shape, [2, OUTPUT_ROWS as i64, 9]);
    let first: Vec<f32> = out
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .take(9)
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(first, [1.0, 2.0, 3.0, 4.0, 0.8, 0.0, 7.0, 8.0, 0.25]);
    let mut boxes = YoloForward::new(Posing);
    assert!(matches!(boxes.forward(&[&call]), Err(Fault::Failed(m)) if m.contains("another task")));
}

fn scores(outputs: &[Outputs]) -> Vec<f32> {
    let out = &outputs[0][0];
    out.data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .skip(4)
        .step_by(6)
        .take(3)
        .collect()
}

#[test]
fn an_end_to_end_head_takes_a_floor_and_a_row_limit_on_its_rows() {
    let (mut forward, _) = settable(None);
    let floor = asking(
        call(1, &[1, 3, 64, 64]),
        CallSuppression {
            conf: Some(0.2),
            ..CallSuppression::NONE
        },
    );
    // strictly above the floor: 0.2 is out
    assert_eq!(
        scores(&forward.forward(&[&floor]).expect("runs")),
        [0.9, 0.5, 0.0]
    );
    let limit = asking(
        call(2, &[1, 3, 64, 64]),
        CallSuppression {
            max_det: Some(1),
            ..CallSuppression::NONE
        },
    );
    assert_eq!(
        scores(&forward.forward(&[&limit]).expect("runs")),
        [0.9, 0.0, 0.0]
    );
}

/// A session that answers `rows` for every image and has no suppression of its own (or `own`).
struct Fixed {
    rows: Vec<([f32; 4], f32, u32)>,
    own: Option<SuppressParams>,
}

impl DetectRun for Fixed {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        Ok(self.own)
    }

    fn detect(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        Ok(vec![answer(&self.rows); batch])
    }
}

/// The scores of the rows a forward pass over `rows` (best first) answers for a call asking `ask`.
fn served(
    rows: &[([f32; 4], f32, u32)],
    own: Option<SuppressParams>,
    ask: CallSuppression,
) -> Vec<f32> {
    let rows = rows.to_vec();
    let mut forward = YoloForward::new(Fixed { rows, own });
    let outputs = forward
        .forward(&[&asking(call(1, &[1, 3, 64, 64]), ask)])
        .expect("runs");
    let mut found = scores(&outputs);
    found.retain(|&s| s > 0.0);
    found
}

const FLOOR: CallSuppression = CallSuppression {
    conf: Some(0.25),
    ..CallSuppression::NONE
};

#[test]
fn an_end_to_end_head_answers_one_row_per_object() {
    let (car, truck, person) = (2, 7, 0);
    let whole = [0.0, 0.0, 100.0, 100.0];
    for (what, other, class, kept) in [
        ("the same box as another class", whole, truck, false),
        (
            "nearly the same box as another class",
            [0.0, 0.0, 100.0, 96.0],
            truck,
            false,
        ),
        (
            "a person who fills most of the car's box",
            [0.0, 0.0, 100.0, 94.0],
            person,
            true,
        ),
        (
            "the same class at another extent",
            [0.0, 0.0, 100.0, 71.0],
            car,
            false,
        ),
        (
            "a neighbour of the same class",
            [0.0, 0.0, 100.0, 69.0],
            car,
            true,
        ),
    ] {
        let rows = [(whole, 0.6, car), (other, 0.4, class)];
        let expected: &[f32] = if kept { &[0.6, 0.4] } else { &[0.6] };
        for ask in [FLOOR, CallSuppression::NONE] {
            assert_eq!(served(&rows, None, ask), expected, "{what}, asking {ask:?}");
        }
    }
}

#[test]
fn a_repeated_row_takes_no_place_of_the_row_limit_and_hides_no_third_object() {
    let row = |bottom: f32, score: f32| ([0.0, 0.0, 100.0, bottom], score, 2);
    let limit = CallSuppression {
        max_det: Some(2),
        ..FLOOR
    };
    // 75 repeats 100; 55 overlaps the dropped 75 above the limit but not the kept 100
    let rows = [row(100.0, 0.9), row(75.0, 0.8), row(55.0, 0.7)];
    assert_eq!(served(&rows, None, limit), [0.9, 0.7]);
}

#[test]
fn a_head_with_suppression_of_its_own_keeps_what_its_settings_kept() {
    let rows = [
        ([0.0, 0.0, 9.0, 9.0], 0.6, 2),
        ([0.0, 0.0, 9.0, 9.0], 0.4, 7),
    ];
    for ask in [FLOOR, CallSuppression::NONE] {
        assert_eq!(served(&rows, Some(own()), ask), [0.6, 0.4]);
    }
}

#[test]
fn a_person_the_pose_model_finds_twice_is_answered_once_with_the_better_rows_key_points() {
    let (better, worse) = ([(7.0, 8.0, Some(0.9))], [(1.0, 2.0, Some(0.3))]);
    let people = posed(&[
        ([0.0, 0.0, 10.0, 20.0], 0.8, 0, &better),
        ([0.0, 0.0, 10.0, 19.0], 0.3, 0, &worse),
    ]);
    let only = posed(&[([0.0, 0.0, 10.0, 20.0], 0.8, 0, &better)]);
    assert_eq!(narrowed(people, &FLOOR), only);
}

#[test]
fn an_end_to_end_head_refuses_iou_and_agnostic_naming_the_field() {
    let (mut forward, _) = settable(None);
    for (ask, field) in [
        (
            CallSuppression {
                iou: Some(0.5),
                ..CallSuppression::NONE
            },
            "iou",
        ),
        (
            CallSuppression {
                agnostic: Some(true),
                ..CallSuppression::NONE
            },
            "agnostic",
        ),
    ] {
        let refused = forward.forward(&[&asking(call(1, &[1, 3, 64, 64]), ask)]);
        assert!(
            matches!(&refused, Err(Fault::Refused { job: 0, message }) if message.contains(&format!("{field} is refused"))),
            "{field}: {refused:?}"
        );
    }
}

/// A session over a fake stream: a launch queues the batch and its finish answers it with the
/// rows `Settable` gives; `log` says what ran.
struct Queuing(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

const QUEUED_ROWS: [([f32; 4], f32, u32); 3] =
    [([0.0; 4], 0.9, 1), ([1.0; 4], 0.5, 1), ([2.0; 4], 0.2, 1)];

impl DetectRun for Queuing {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        Ok(None)
    }

    fn detect(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        self.0.lock().expect("lock").push(format!("detect {batch}"));
        Ok(vec![answer(&QUEUED_ROWS); batch])
    }

    fn launch(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[SuppressParams]>,
    ) -> Result<Launch<Vec<Answer>>, Fault> {
        self.0.lock().expect("lock").push(format!("launch {batch}"));
        Ok(Launch::Queued(Pending::new(batch)))
    }

    fn finish(&mut self, pending: Pending) -> Result<Vec<Answer>, Fault> {
        let batch: usize = pending.take()?;
        self.0.lock().expect("lock").push(format!("finish {batch}"));
        Ok(vec![answer(&QUEUED_ROWS); batch])
    }
}

#[test]
fn a_launched_batch_is_answered_at_its_finish_as_the_one_step_pass_answers_it() {
    let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut forward = YoloForward::new(Queuing(std::sync::Arc::clone(&log)));
    // the narrowing a session with no suppression of its own leaves to the host survives the split
    let capped = asking(
        call(1, &[2, 3, 64, 64]),
        CallSuppression {
            conf: Some(0.6),
            ..CallSuppression::NONE
        },
    );
    let plain = call(2, &[1, 3, 64, 64]);
    let jobs = [&capped, &plain];
    let Launch::Queued(pending) = forward.launch(&jobs).expect("launched") else {
        panic!("a session that queues is launched, not run to its answers");
    };
    assert_eq!(
        *log.lock().expect("lock"),
        ["launch 3"],
        "nothing waited for"
    );
    let got = forward.finish(&jobs, pending).expect("finished");
    let want = forward.forward(&jobs).expect("one step");
    assert_eq!(
        *log.lock().expect("lock"),
        ["launch 3", "finish 3", "detect 3"]
    );
    let data = |o: &[Outputs]| -> Vec<Vec<u8>> { o.iter().map(|t| t[0].data.to_vec()).collect() };
    assert_eq!(data(&got), data(&want));
    let score = |o: &Outputs, row: usize| {
        let at = (row * 6 + 4) * 4;
        f32::from_le_bytes(o[0].data[at..at + 4].try_into().expect("4 bytes"))
    };
    assert_eq!(
        (score(&got[0], 0), score(&got[0], 1)),
        (0.9, 0.0),
        "call one keeps only its rows above 0.6"
    );
    assert_eq!(score(&got[1], 1), 0.5, "call two keeps every row");
}

#[test]
fn a_finish_handed_a_batch_this_forward_pass_did_not_queue_is_refused() {
    let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut forward = YoloForward::new(Queuing(log));
    let job = call(1, &[1, 3, 64, 64]);
    let refused = forward.finish(&[&job], Pending::new("another session's"));
    assert!(matches!(refused, Err(Fault::Failed(_))), "{refused:?}");
}
