//! The oriented-box models of the YOLO families: their rows of seven values, and what of a call's
//! ask applies to them. The helpers are those of the parent module.

use yolors::{OrientedDetection, OrientedDetections};

use super::*;

/// A box of an oriented answer: `(cx, cy, w, h)`, score, class and angle.
type Turned = ([f32; 4], f32, u32, f32);

fn oriented(rows: &[Turned]) -> Answer {
    Answer::Oriented(OrientedDetections {
        rows: rows
            .iter()
            .map(|&(rbox, score, class, angle)| OrientedDetection {
                rbox,
                angle,
                score,
                class,
            })
            .collect(),
    })
}

/// An oriented session: image `i` of a batch answers two boxes of one class at the same place,
/// centred at `x = i + 1`, scores 0.9 and 0.6.
struct Turning;

impl DetectRun for Turning {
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
        Ok((0..batch)
            .map(|i| {
                let same = [i as f32 + 1.0, 2.0, 20.0, 30.0];
                oriented(&[(same, 0.9, 1, -0.2), (same, 0.6, 1, -0.2)])
            })
            .collect())
    }
}

#[test]
fn an_oriented_box_manifest_is_served_with_rows_of_seven_values_at_its_one_shape() {
    for name in ["tiny_obb26", "tiny_obb11"] {
        let (manifest, spec) = tiny(name);
        let builder =
            YoloBuilder::with_spec(&manifest, &spec, wiring(4)).expect("an oriented model");
        let kind = builder.plan().kind();
        assert_eq!(kind, RowKind::Oriented, "{name}");
        assert_eq!(kind.row_width(), 7);
        // no suppression the session can be given, the rotated one of YOLO11 included: a call's
        // floor and row limit are applied to the answers
        let program = lower(&spec, (64, 64)).expect("lowers").program;
        assert!(program.suppression().is_none(), "{name}");
        assert_eq!(
            planned_shapes(spec.task, (1024, 1024), true),
            [(1024, 1024)],
            "{name}"
        );
    }
}

#[test]
fn an_oriented_models_rows_are_packed_as_the_head_made_them_and_zero_padded() {
    let packed = pack_kind(
        &[
            oriented(&[
                ([10.0, 20.0, 3.0, 9.0], 0.9, 2, -0.6),
                ([30.0, 40.0, 8.0, 4.0], 0.5, 1, 2.9),
            ]),
            oriented(&[]),
            oriented(&[([1.0, 2.0, 3.0, 4.0], 0.25, 0, 0.5)]),
        ],
        RowKind::Oriented,
    )
    .expect("packs");
    let image = OUTPUT_ROWS * 7;
    assert_eq!(packed.len(), 3 * image);
    // a box taller than wide and angles outside the labels' range pass as they came
    assert_eq!(
        &packed[..14],
        &[
            10.0, 20.0, 3.0, 9.0, 0.9, 2.0, -0.6, 30.0, 40.0, 8.0, 4.0, 0.5, 1.0, 2.9
        ]
    );
    assert!(
        packed[14..2 * image].iter().all(|v| *v == 0.0),
        "zero padding"
    );
    assert_eq!(
        &packed[2 * image..2 * image + 7],
        &[1.0, 2.0, 3.0, 4.0, 0.25, 0.0, 0.5]
    );
    assert!(
        packed[2 * image + 7..].iter().all(|v| *v == 0.0),
        "zero padding"
    );
}

#[test]
fn an_oriented_pack_refuses_another_tasks_answer_and_more_rows_than_the_output_holds() {
    let boxes = answer(&[([0.0; 4], 0.9, 0)]);
    let refused = pack_oriented(&[boxes]);
    assert!(matches!(refused, Err(Fault::Failed(m)) if m.contains("another task")));
    let many = oriented(&vec![([0.0; 4], 1.0, 0, 0.0); OUTPUT_ROWS + 1]);
    let refused = pack_oriented(&[many]);
    assert!(matches!(refused, Err(Fault::Failed(m)) if m.contains("301 detections")));
}

#[test]
fn a_calls_floor_and_row_limit_apply_to_oriented_rows_and_nothing_else_does() {
    // one box four times: read as upright corners it is a valid box, so a repeat pass would
    // drop all but the first of a class
    let same = [10.0, 20.0, 30.0, 40.0];
    let rows = [
        (same, 0.8, 1, 0.5),
        (same, 0.6, 1, 0.5),
        (same, 0.25, 2, 0.5),
        (same, 0.1, 1, 0.5),
    ];
    let none = CallSuppression::NONE;
    assert_eq!(narrowed(oriented(&rows), &none), oriented(&rows));
    // strictly above the floor
    assert_eq!(narrowed(oriented(&rows), &FLOOR), oriented(&rows[..2]));
    let limit = CallSuppression {
        max_det: Some(3),
        ..none
    };
    assert_eq!(narrowed(oriented(&rows), &limit), oriented(&rows[..3]));
}

#[test]
fn an_oriented_forward_answers_each_calls_images_as_rows_of_seven_values() {
    let mut forward = YoloForward::of(Turning, RowKind::Oriented);
    let two = call(1, &[2, 3, 64, 64]);
    let limited = asking(
        call(2, &[1, 3, 64, 64]),
        CallSuppression {
            max_det: Some(1),
            ..CallSuppression::NONE
        },
    );
    let outputs = forward.forward(&[&two, &limited]).expect("an oriented run");
    let (first, second) = (&outputs[0][0], &outputs[1][0]);
    assert_eq!(first.name, OUTPUT);
    assert_eq!(first.datatype, "FP32");
    assert_eq!(first.shape, [2, OUTPUT_ROWS as i64, 7]);
    assert_eq!(second.shape, [1, OUTPUT_ROWS as i64, 7]);
    let values = |data: &[u8]| -> Vec<f32> {
        data.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let (first, second) = (values(&first.data), values(&second.data));
    let image = OUTPUT_ROWS * 7;
    assert_eq!(
        &first[..14],
        &[
            1.0, 2.0, 20.0, 30.0, 0.9, 1.0, -0.2, 1.0, 2.0, 20.0, 30.0, 0.6, 1.0, -0.2
        ]
    );
    assert_eq!(
        &first[image..image + 7],
        &[2.0, 2.0, 20.0, 30.0, 0.9, 1.0, -0.2]
    );
    // the third image of the run is the second call's, cut to its one row
    assert_eq!(&second[..7], &[3.0, 2.0, 20.0, 30.0, 0.9, 1.0, -0.2]);
    assert!(second[7..].iter().all(|v| *v == 0.0), "the row limit");
}

#[test]
fn an_oriented_model_refuses_iou_and_agnostic_by_the_calls_place() {
    let none = CallSuppression::NONE;
    for (ask, field) in [
        (
            CallSuppression {
                iou: Some(0.5),
                ..none
            },
            "iou",
        ),
        (
            CallSuppression {
                agnostic: Some(true),
                ..none
            },
            "agnostic",
        ),
    ] {
        let mut forward = YoloForward::of(Turning, RowKind::Oriented);
        let plain = call(1, &[1, 3, 64, 64]);
        let asked = asking(call(2, &[1, 3, 64, 64]), ask);
        let refused = forward.forward(&[&plain, &asked]);
        let named = format!("{field} is refused");
        assert!(
            matches!(&refused, Err(Fault::Refused { job: 1, message }) if message.contains(&named)),
            "{field}: {refused:?}"
        );
    }
}
