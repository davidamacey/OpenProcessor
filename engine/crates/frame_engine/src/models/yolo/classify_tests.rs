//! The classifier of the YOLO families: its answer form, its refusals, the one shape it is planned
//! at and the executor it has. The helpers are those of the parent module.

use super::*;
use crate::models::config::NativeSettings;
use crate::models::executor::{ExecutorChoice, ExecutorChoices};
use crate::models::trt::engine_json::ShapeRange;
use crate::models::trt::needed::needed_for;
use gpu_nn::net::fp16::Precision;

#[test]
fn a_classifier_manifest_is_served_with_one_probability_per_class() {
    let (manifest, spec) = tiny("tiny_cls26");
    let builder = YoloBuilder::with_spec(&manifest, &spec, wiring(4)).expect("a classifier");
    let kind = builder.plan().kind();
    assert_eq!(manifest.class_names.len(), 5, "the fixture");
    assert_eq!(kind, RowKind::Classes { classes: 5 });
    assert_eq!(kind.row_width(), 5);
}

/// A classifier's session: image `i` of a batch answers the probabilities `[i, i + 0.25, i + 0.5]`
/// (marks to follow through the packing, not a softmax). `runs` counts the images of each run.
struct Classifying {
    runs: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
}

impl DetectRun for Classifying {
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
        self.runs.lock().expect("lock").push(batch);
        Ok((0..batch)
            .map(|i| {
                let i = i as f32;
                Answer::Classes(yolors::Classification {
                    probs: vec![i, i + 0.25, i + 0.5],
                })
            })
            .collect())
    }
}

type Runs = std::sync::Arc<std::sync::Mutex<Vec<usize>>>;

fn classifier() -> (YoloForward<Classifying>, Runs) {
    let runs = Runs::default();
    let run = Classifying {
        runs: std::sync::Arc::clone(&runs),
    };
    (YoloForward::of(run, RowKind::Classes { classes: 3 }), runs)
}

fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
fn a_classifier_answers_each_calls_images_as_rows_of_its_classes() {
    let (mut forward, runs) = classifier();
    let (two, one) = (call(1, &[2, 3, 64, 64]), call(2, &[1, 3, 64, 64]));
    let outputs = forward.forward(&[&two, &one]).expect("a classifier run");
    assert_eq!(*runs.lock().expect("lock"), [3], "one run of three images");
    let (first, second) = (&outputs[0][0], &outputs[1][0]);
    assert_eq!(first.name, OUTPUT);
    assert_eq!(first.datatype, "FP32");
    assert_eq!(first.shape, [2, 3]);
    assert_eq!(second.shape, [1, 3]);
    assert_eq!(floats(&first.data), [0.0, 0.25, 0.5, 1.0, 1.25, 1.5]);
    assert_eq!(floats(&second.data), [2.0, 2.25, 2.5]);
}

#[test]
fn a_call_that_asks_a_classifier_for_any_suppression_is_refused_by_its_place_and_runs_nothing() {
    let none = CallSuppression::NONE;
    for ask in [
        CallSuppression {
            conf: Some(0.5),
            ..none
        },
        CallSuppression {
            iou: Some(0.5),
            ..none
        },
        CallSuppression {
            agnostic: Some(true),
            ..none
        },
        CallSuppression {
            max_det: Some(1),
            ..none
        },
    ] {
        let (mut forward, runs) = classifier();
        let plain = call(1, &[1, 3, 64, 64]);
        let asked = asking(call(2, &[1, 3, 64, 64]), ask);
        let refused = forward.forward(&[&plain, &asked]);
        let expected = Fault::Refused {
            job: 1,
            message: "a classifier has no boxes to suppress".to_owned(),
        };
        assert_eq!(refused.map(|_| ()), Err(expected), "{ask:?}");
        assert!(runs.lock().expect("lock").is_empty(), "nothing ran");
    }
}

#[test]
fn a_classifiers_pack_refuses_another_tasks_answer_and_another_class_count() {
    let boxes = answer(&[([0.0; 4], 0.9, 0)]);
    let refused = pack_classes(&[boxes], 3);
    assert!(matches!(refused, Err(Fault::Failed(m)) if m.contains("another task")));
    let two = Answer::Classes(yolors::Classification {
        probs: vec![0.5, 0.5],
    });
    let refused = pack_classes(&[two], 3);
    assert!(matches!(refused, Err(Fault::Failed(m)) if m.contains("2 probabilities")));
}

#[test]
fn every_task_but_segmentation_has_a_tensorrt_form() {
    for task in [Task::Detect, Task::Pose, Task::Obb, Task::Classify] {
        assert!(has_tensorrt_form(task), "{task:?}");
    }
    assert!(!has_tensorrt_form(Task::Segment));
}

#[test]
fn a_classifier_has_one_shape_when_the_video_rectangles_are_asked_for() {
    assert_eq!(
        planned_shapes(Task::Classify, (224, 224), true),
        [(224, 224)]
    );
    for task in [Task::Detect, Task::Pose] {
        assert_eq!(
            planned_shapes(task, (640, 640), true),
            [(640, 640), (384, 640), (640, 384)],
            "{task:?}"
        );
        assert_eq!(planned_shapes(task, (640, 640), false), [(640, 640)]);
    }
}

#[test]
fn a_classifier_needs_engines_at_its_one_shape() {
    let root = tempfile::tempdir().expect("a repository");
    let version = root.path().join("cls").join("1");
    std::fs::create_dir_all(&version).expect("a version");
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures/tiny_cls26/model.json");
    std::fs::copy(fixture, version.join("model.json")).expect("the manifest");
    std::fs::write(
        root.path().join("cls/config.pbtxt"),
        r#"name: "cls"
platform: "op_native"
max_batch_size: 4
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 64, 64 ] } ]
output [ { name: "output0" data_type: TYPE_FP32 dims: [ 5 ] } ]
"#,
    )
    .expect("the config");
    let settings = NativeSettings {
        executor: ExecutorChoices {
            default: ExecutorChoice::TensorRt,
            families: Vec::new(),
        },
        ..NativeSettings::default()
    };
    let wanted = needed_for(root.path(), "cls", &settings).expect("listed");
    assert_eq!(
        wanted.iter().map(|n| n.precision).collect::<Vec<_>>(),
        [Precision::Fp16, Precision::Fp32]
    );
    for engine in &wanted {
        assert_eq!(engine.profiles, [ShapeRange::fixed((64, 64))]);
        assert!(engine.required, "the settings name tensorrt");
    }
}
