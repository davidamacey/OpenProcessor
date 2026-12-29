//! The oriented-box tail on the TensorRT side without a card: the three roles found in its steps,
//! and the refusal of an engine that lacks the angle map.

use super::*;

#[test]
fn an_oriented_tail_names_box_class_and_angle_at_the_widths_of_the_manifest() {
    // from each fixture's model.json: 4 * reg_max box channels, the classes, one angle
    for (name, widths) in [
        ("tiny_obb26", [4_i64, 3, 1]),
        ("tiny_obb11", [4 * 16, 3, 1]),
    ] {
        let tails = DetectorTails::of(&task_model(name), &shapes()).expect(name);
        assert_eq!(tails.strides, [8, 16, 32], "{name}");
        for (index, (tail, roles)) in tails.tails.iter().zip(&tails.roles).enumerate() {
            let named: Vec<&str> = roles.iter().map(|(role, _)| *role).collect();
            assert_eq!(named, ["box", "cls", "angle"], "{name}");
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
            let got = ["box", "cls", "angle"].map(|role| map_size(&tails, index, role).1);
            assert_eq!(got, widths, "{name}");
            // a row is `cx, cy, w, h, score, class, angle`
            assert_eq!(tail.buffers[tail.output.0 as usize].c, 7, "{name}");
        }
    }
}

#[test]
fn an_oriented_engine_that_lacks_the_angle_map_is_refused_by_that_name() {
    for name in ["tiny_obb26", "tiny_obb11"] {
        let tails = DetectorTails::of(&task_model(name), &shapes()).expect(name);
        let record = record_for(&tails, ["box", "cls"]);
        let why = detector_lease(&record, &tails, MAX_BATCH, false).expect_err("no angle map");
        assert!(
            why.contains("no output fills role \"angle\""),
            "{name}: {why}"
        );
        // the three maps, in whatever order the engine lists them, are leased
        let record = record_for(&tails, ["angle", "cls", "box"]);
        detector_lease(&record, &tails, MAX_BATCH, true).expect(name);
    }
}
