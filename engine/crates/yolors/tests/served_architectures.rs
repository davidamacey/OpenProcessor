//! The detector architectures this crate builds are the list the Python side refuses uploads by.
//!
//! `contracts/json/yolo_architectures.json` is rendered from `SERVED_ARCHITECTURES` in
//! `src/domain/model_families.py` (`scripts/codegen/yolo_architectures_contract.py`). The API and the
//! export worker refuse a model whose architecture is not in it (`family_not_served`), so a name here
//! that the engine cannot build, or one the engine builds that the file lacks, is an upload that is
//! accepted and never loads, or a family that could be served and is refused.

use serde_json::Value;
use yolors::arch::spec::ARCHITECTURES;
use yolors::arch::{Task, Template};

const CONTRACT: &str = include_str!("../../../../contracts/json/yolo_architectures.json");

fn listed() -> Vec<String> {
    let document: Value = serde_json::from_str(CONTRACT).expect("the contract is JSON");
    document["architectures"]
        .as_array()
        .expect("an architectures list")
        .iter()
        .map(|name| name.as_str().expect("a name").to_owned())
        .collect()
}

#[test]
fn the_contract_is_the_engines_list_in_order() {
    assert_eq!(listed(), ARCHITECTURES);
}

#[test]
fn every_listed_name_builds_a_detect_template() {
    for name in listed() {
        Template::builtin(&name, Task::Detect)
            .unwrap_or_else(|error| panic!("{name} is listed and does not build: {error}"));
    }
}
