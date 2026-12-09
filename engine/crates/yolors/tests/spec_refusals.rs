//! A spec or a manifest the crate does not build is refused with a typed error, never read as
//! something else: an unknown module, family, scale or task, a task with no head yet, a
//! manifest that does not verify, a tensor table that is not the architecture's, and an input
//! size the strides do not divide.

mod common;

use common::{tiny, tiny_dir};
use yolors::SpecError;
use yolors::arch::{Spec, Task, Template, expected_tensors, lower};
use yolors::manifest::Manifest;
use yolors::weights::check_manifest;

fn manifest_text() -> String {
    std::fs::read_to_string(tiny_dir().join("model.json")).expect("model.json")
}

fn with(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "the fixture no longer has {from}");
    text.replacen(from, to, 1)
}

fn template_with_row(row: &str) -> Template {
    let builtin = include_str!("../src/arch/templates/yolo26.json");
    let text = with(
        builtin,
        "[[-1], 1, \"Conv\", [64, 3, 2]],",
        &format!("{row},\n    [[-1], 1, \"Conv\", [64, 3, 2]],"),
    );
    Template::parse(&text).expect("a template")
}

#[test]
fn a_module_the_crate_has_no_block_for_is_refused_by_name() {
    let (manifest, _) = tiny();
    let template = template_with_row("[[-1], 1, \"Focus\", [64, 3, 2]]")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    let error = Spec::from_template(&template, &manifest).expect_err("an unknown module");
    assert_eq!(
        error,
        SpecError::UnknownModule {
            layer: 0,
            module: "Focus".to_owned()
        }
    );
}

#[test]
fn an_unknown_family_scale_or_task_is_refused() {
    let text = manifest_text();
    let unknown_family = Manifest::parse(&with(
        &text,
        "\"architecture\": \"yolo26\"",
        "\"architecture\": \"yolo99\"",
    ))
    .expect("a manifest");
    assert_eq!(
        Spec::from_manifest(&unknown_family),
        Err(SpecError::UnknownArchitecture("yolo99".to_owned()))
    );
    // The built-in template has no scale `t`: only a test's template adds it.
    let (manifest, _) = tiny();
    assert!(matches!(
        Spec::from_manifest(&manifest),
        Err(SpecError::UnknownScale { .. })
    ));
    let odd_task = Manifest::parse(&with(&text, "\"task\": \"detect\"", "\"task\": \"depth\""))
        .expect("a manifest");
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    assert_eq!(
        Spec::from_template(&template, &odd_task),
        Err(SpecError::UnknownTask("depth".to_owned()))
    );
}

#[test]
fn a_manifest_without_a_task_is_not_read_as_a_detector() {
    let text = manifest_text();
    let stripped = with(&text, "  \"task\": \"detect\",\n", "");
    let manifest = Manifest::parse(&stripped).expect("a manifest");
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    assert_eq!(
        Spec::from_template(&template, &manifest),
        Err(SpecError::UnknownTask(String::new()))
    );
}

#[test]
fn segment_and_pose_are_a_typed_refusal_not_a_detector() {
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    for task in [Task::Segment, Task::Pose] {
        let text = with(
            &manifest_text(),
            "\"task\": \"detect\"",
            &format!("\"task\": \"{}\"", task.name()),
        );
        let manifest = Manifest::parse(&text).expect("a manifest");
        let spec = Spec::from_template(&template, &manifest).expect("the task parses");
        assert_eq!(spec.task, task);
        assert_eq!(
            lower(&spec, (64, 64)).expect_err("no head"),
            SpecError::TaskNotBuilt { task }
        );
        assert_eq!(
            expected_tensors(&spec).expect_err("no head"),
            SpecError::TaskNotBuilt { task }
        );
    }
}

#[test]
fn no_family_has_a_template_for_segment_or_pose_and_no_yolo11_detect_is_lowered() {
    for task in [Task::Segment, Task::Pose] {
        assert_eq!(
            Template::builtin("yolo26", task).expect_err("no head row"),
            SpecError::TaskNotBuilt { task }
        );
        assert_eq!(
            Template::builtin("yolo11", task).expect_err("no head row"),
            SpecError::TaskNotBuilt { task }
        );
    }
    assert_eq!(
        Template::builtin("yolo99", Task::Obb).expect_err("no such family"),
        SpecError::UnknownArchitecture("yolo99".to_owned())
    );
    // The one-to-many detect head has its template (the YOLO11 yaml) but no decode and no NMS yet.
    let (manifest, mut spec) = tiny();
    spec.family = "yolo11".to_owned();
    spec.end2end = false;
    spec.reg_max = 16;
    assert!(matches!(
        lower(&spec, (64, 64)).expect_err("not built"),
        SpecError::NotBuilt(m) if m.contains("one-to-one")
    ));
    assert_eq!(manifest.architecture, "yolo26");
}

#[test]
fn a_manifest_that_did_not_verify_is_refused() {
    let text = with(&manifest_text(), "\"passed\": true", "\"passed\": false");
    assert_eq!(Manifest::parse(&text), Err(SpecError::Unverified));
}

#[test]
fn an_input_the_strides_do_not_divide_is_refused() {
    let (_, spec) = tiny();
    assert_eq!(
        lower(&spec, (70, 64)).expect_err("70 is not a multiple of 32"),
        SpecError::InputSize {
            height: 70,
            width: 64,
            multiple: 32
        }
    );
    assert!(lower(&spec, (64, 96)).is_ok());
}

#[test]
fn a_tensor_table_that_is_not_the_architectures_is_refused() {
    let (manifest, spec) = tiny();
    let plan = expected_tensors(&spec).expect("the tensors");
    assert_eq!(check_manifest(&manifest, &plan), Ok(()));
    let mut missing = manifest.clone();
    missing.tensors.remove("model.0.conv.bias");
    assert!(
        matches!(check_manifest(&missing, &plan), Err(SpecError::Tensors(m)) if m.contains("model.0.conv.bias"))
    );
    let mut extra = manifest.clone();
    let any = extra.tensors["model.0.conv.bias"].clone();
    extra.tensors.insert("model.99.conv.bias".to_owned(), any);
    assert!(
        matches!(check_manifest(&extra, &plan), Err(SpecError::Tensors(m)) if m.contains("model.99"))
    );
    let mut wrong = manifest;
    wrong
        .tensors
        .get_mut("model.1.conv.weight")
        .expect("a tensor")
        .shape = vec![8, 8, 5, 5];
    assert!(
        matches!(check_manifest(&wrong, &plan), Err(SpecError::Tensors(m)) if m.contains("model.1.conv.weight"))
    );
}
