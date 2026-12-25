//! The roles of a tail's maps without a card: the refusals of a map no rule names, of a task's
//! missing or extra map and of an engine that lacks a role.

use super::*;

/// A tiny fixture of `yolors` at the task its manifest names.
fn task_model(name: &str) -> Spec {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures")
        .join(name);
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
    let template = Template::builtin(&manifest.architecture, task)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec")
}

/// The tail program of `spec` at `HW`.
fn lowered_tail(spec: &Spec) -> Program {
    let full = lower(spec, HW).expect("lowers").program;
    lower_tail(&full).expect("cuts").program
}

#[test]
fn a_fed_map_no_rule_names_is_refused_and_printed() {
    let mut tail = lowered_tail(&task_model("tiny_pose26"));
    let raw = tail
        .steps
        .iter()
        .find_map(|step| match step {
            Step::Keypoints(k) => Some(k.raw),
            _ => None,
        })
        .expect("a key-point decode");
    // without its decode the key-point map is still fed, and no step says what fills it
    tail.steps
        .retain(|step| !matches!(step, Step::Keypoints(_)));
    let why = roles_of(&tail, Task::Pose).expect_err("an unnamed map");
    assert!(
        why.contains(&format!("{raw:?}")) && why.contains("no rule names"),
        "{why}"
    );
}

#[test]
fn the_maps_of_a_tail_are_exactly_the_roles_of_its_task() {
    let detector = lowered_tail(&model("tiny_detect"));
    let why = roles_of(&detector, Task::Pose).expect_err("no key points");
    assert!(why.contains("\"kpt\""), "{why}");
    let pose = lowered_tail(&task_model("tiny_pose26"));
    let why = roles_of(&pose, Task::Detect).expect_err("a map too many");
    assert!(why.contains("\"kpt\""), "{why}");
}

#[test]
fn an_engine_that_lacks_a_role_is_refused_by_the_roles_name_before_the_layout() {
    let detector = tails_of();
    let record = record_for(&detector, ["box"]);
    let why = detector_lease(&record, &detector, MAX_BATCH, false).expect_err("no class map");
    assert!(why.contains("no output fills role \"cls\""), "{why}");
}
