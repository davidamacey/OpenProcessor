//! The pose tail on the TensorRT side without a card: the three roles found in its steps, and the
//! refusals of a map no rule names, of an engine that lacks a role and of the other tasks.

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
fn a_pose_tail_names_its_three_maps_at_the_widths_of_the_manifest() {
    // from each fixture's model.json: 4 * reg_max box channels, the classes, keypoints times values
    for (name, widths) in [
        ("tiny_pose26", [4_i64, 2, 5 * 3]),
        ("tiny_pose11", [4 * 16, 2, 4 * 2]),
    ] {
        let tails = DetectorTails::of(&task_model(name), &shapes()).expect(name);
        assert_eq!(tails.strides, [8, 16, 32], "{name}");
        for (index, (tail, roles)) in tails.tails.iter().zip(&tails.roles).enumerate() {
            let named: Vec<&str> = roles.iter().map(|(role, _)| *role).collect();
            assert_eq!(named, ["box", "cls", "kpt"], "{name}");
            let ProgramInput::Maps(maps) = tail.input else {
                panic!("{name}: fed maps");
            };
            assert_eq!(maps.ids().len(), 3, "{name}");
            assert!(
                roles
                    .iter()
                    .all(|(_, map)| maps.ids().any(|fed| fed == *map)),
                "{name}"
            );
            let got = ["box", "cls", "kpt"].map(|role| map_size(&tails, index, role).1);
            assert_eq!(got, widths, "{name}");
            // a row is the box, its score and class, then the key points
            let answer = tail.buffers[tail.output.0 as usize];
            assert_eq!(answer.c as i64, 6 + widths[2], "{name}");
        }
    }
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

    let pose = DetectorTails::of(&task_model("tiny_pose26"), &shapes()).expect("tails");
    let record = record_for(&pose, ["box", "cls"]);
    let why = detector_lease(&record, &pose, MAX_BATCH, false).expect_err("no key-point map");
    assert!(why.contains("no output fills role \"kpt\""), "{why}");
    // the three maps, in whatever order the engine lists them, are leased
    let record = record_for(&pose, ["kpt", "cls", "box"]);
    detector_lease(&record, &pose, MAX_BATCH, true).expect("a lease");
}

#[test]
fn a_classifier_an_oriented_box_and_a_segmentation_network_have_no_tails() {
    for name in ["tiny_cls26", "tiny_obb26", "tiny_seg26"] {
        let why = DetectorTails::of(&task_model(name), &[HW]).expect_err(name);
        assert!(why.ends_with("has no TensorRT form"), "{name}: {why}");
    }
}
