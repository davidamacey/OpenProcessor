//! Classes, fairness keys and work units.

use gpu_sched::{Class, FairnessKey, WorkUnits};

#[test]
fn index_matches_all_order_and_priority_order() {
    for (i, c) in Class::ALL.iter().enumerate() {
        assert_eq!(c.index(), i);
    }
    assert!(Class::Live < Class::Interactive);
    assert!(Class::Interactive < Class::Bulk);
    assert!(Class::Bulk < Class::Backfill);
}

#[test]
fn labels_are_the_names_of_the_contract() {
    let labels: Vec<_> = Class::ALL.iter().map(ToString::to_string).collect();
    assert_eq!(labels, ["live", "interactive", "bulk", "backfill"]);
}

#[test]
fn fairness_key_from_wire() {
    assert_eq!(FairnessKey::from_wire(&[]), Some(FairnessKey::default()));
    assert_eq!(FairnessKey::from_wire(&[7; 16]), Some(FairnessKey([7; 16])));
    assert_eq!(FairnessKey::from_wire(&[1; 15]), None);
    assert_eq!(FairnessKey::from_wire(&[1; 17]), None);
}

#[test]
fn work_units_are_sanitized() {
    assert!(WorkUnits(f64::NAN).sanitized().abs() < f64::EPSILON);
    assert!(WorkUnits(f64::INFINITY).sanitized().abs() < f64::EPSILON);
    assert!(WorkUnits(-3.0).sanitized().abs() < f64::EPSILON);
    assert!((WorkUnits(2.5).sanitized() - 2.5).abs() < f64::EPSILON);
}
