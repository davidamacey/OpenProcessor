//! The camera RAW file types of the front against `contracts/json/raw_formats.json`, which
//! `scripts/codegen/raw_formats_contract.py` renders from the Python list the library lists files by
//! (`src/domain/raw_formats.py`). One list in two languages: a type the library never lists is never
//! read, and a suffix the front does not know is listed and then refused.

use std::path::Path;

use op_media::preview::RAW_FILE_TYPES;
use serde_json::Value;

fn contract() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/json/raw_formats.json");
    let text = std::fs::read_to_string(path).expect("the contract is committed");
    serde_json::from_str(&text).expect("the contract is JSON")
}

fn names(value: &Value) -> Vec<&str> {
    value
        .as_array()
        .expect("a list")
        .iter()
        .map(|v| v.as_str().expect("a name"))
        .collect()
}

#[test]
fn the_front_reads_exactly_the_file_types_the_library_lists() {
    let contract = contract();
    assert_eq!(names(&contract["raw_file_types"]), RAW_FILE_TYPES);
}

#[test]
fn a_file_type_is_its_suffix_in_upper_case() {
    let contract = contract();
    let from_suffixes: Vec<String> = names(&contract["raw_suffixes"])
        .iter()
        .map(|s| s.trim_start_matches('.').to_uppercase())
        .collect();
    assert_eq!(from_suffixes, RAW_FILE_TYPES);
}
