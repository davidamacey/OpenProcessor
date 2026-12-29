//! The classifier tail on the TensorRT side without a card: its one role, the one level of its one
//! row, and the refusals of an engine with another map or other levels.

use super::*;

#[test]
fn a_classifier_tail_names_its_logits_at_the_padded_width() {
    // from each fixture's model.json: five classes, so eight channels of logits
    for name in ["tiny_cls26", "tiny_cls11"] {
        let tails = DetectorTails::of(&task_model(name), &[HW]).expect(name);
        assert!(tails.strides.is_empty(), "{name}: no levels");
        let named: Vec<&str> = tails.roles[0].iter().map(|(role, _)| *role).collect();
        assert_eq!(named, ["logits"], "{name}");
        assert_eq!(map_size(&tails, 0, "logits"), (1, 8), "{name}");
        assert!(tails.tails[0].weights.is_empty(), "{name}");
    }
}

#[test]
fn a_classifier_engine_is_its_logits_at_the_one_level_and_nothing_else() {
    let tails = DetectorTails::of(&task_model("tiny_cls26"), &[HW]).expect("tails");
    let record = record_for(&tails, ["logits"]);
    detector_lease(&record, &tails, MAX_BATCH, true).expect("a lease");

    let mut levels = record.clone();
    levels.outputs[0].levels = vec![32];
    let why = detector_lease(&levels, &tails, MAX_BATCH, true).expect_err("levels");
    assert!(
        why.contains("logits_rows") && why.contains("[32]") && why.contains("[1]"),
        "{why}"
    );

    // the same output under another role: the classifier's map is then not filled
    let mut other = record;
    other.outputs[0].role = "cls".to_owned();
    other.outputs[0].levels = Vec::new();
    let why = detector_lease(&other, &tails, MAX_BATCH, true).expect_err("another role");
    assert!(why.contains("fills role \"cls\""), "{why}");
}

#[test]
fn the_one_level_of_logits_is_not_a_detectors_level() {
    let tails = tails_of();
    let mut record = record_for(&tails, ["box", "cls"]);
    record.outputs[0].levels = vec![1];
    let why = detector_lease(&record, &tails, MAX_BATCH, true).expect_err("levels");
    assert!(
        why.contains("box_rows") && why.contains("[8, 16, 32]"),
        "{why}"
    );
}
