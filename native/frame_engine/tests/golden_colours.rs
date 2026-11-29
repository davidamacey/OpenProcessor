//! The colour counts of the `signals` branch against numpy's (`tests/golden/colours.json`,
//! `scripts/codegen/frame_engine_colour_goldens.py`, from `src/domain/colours.py`): the palette the
//! engine holds is the product's, its table is the same table, and its counts are the same integers.

use std::collections::BTreeSet;

use frame_engine::branches::colour_names::{
    COUNT, NAMES, PROTOTYPES, TABLE_BITS, class_table, host_counts,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

mod pictures;
use pictures::picture;

const COLOURS: &str = include_str!("golden/colours.json");

fn golden() -> Value {
    serde_json::from_str(COLOURS).expect("colour goldens")
}

fn counts(v: &Value) -> Vec<i64> {
    v.as_array()
        .expect("counts")
        .iter()
        .map(|c| c.as_i64().expect("an integer"))
        .collect()
}

#[test]
fn the_engines_palette_is_the_products() {
    let golden = golden();
    assert_eq!(golden["table_bits"], TABLE_BITS);
    let names: Vec<&str> = golden["names"]
        .as_array()
        .expect("names")
        .iter()
        .map(|n| n.as_str().expect("a name"))
        .collect();
    assert_eq!(names, NAMES);
    let prototypes: Vec<Vec<String>> = PROTOTYPES
        .iter()
        .map(|list| list.iter().map(|p| format!("{p:06x}")).collect())
        .collect();
    let want: Vec<Vec<String>> = golden["prototypes"]
        .as_array()
        .expect("prototypes")
        .iter()
        .map(|list| {
            list.as_array()
                .expect("a list")
                .iter()
                .map(|p| p.as_str().expect("a hex colour").to_owned())
                .collect()
        })
        .collect();
    assert_eq!(prototypes, want);
}

#[test]
fn the_table_is_numpys_cell_for_cell() {
    let digest: String = Sha256::digest(class_table())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(golden()["table_sha256"], digest);
}

#[test]
fn host_counts_are_numpys_integer_counts() {
    let golden = golden();
    let cases = golden["pictures"].as_array().expect("pictures");
    assert!(cases.len() >= 20);
    let mut seen = BTreeSet::new();
    for case in cases {
        let (w, h) = (
            case["w"].as_u64().expect("w") as usize,
            case["h"].as_u64().expect("h") as usize,
        );
        let mode = case["mode"].as_str().expect("a mode");
        let got = host_counts(&picture(w, h, mode));
        assert_eq!(got.len(), COUNT);
        assert_eq!(got.to_vec(), counts(&case["counts"]), "{w} x {h} {mode}");
        seen.extend((0..COUNT).filter(|k| got[*k] > 0));
    }
    assert!(
        seen.len() >= 8,
        "the noise pictures reach the palette: {seen:?}"
    );
}

#[test]
fn solid_patches_are_numpys_colour() {
    let golden = golden();
    for case in golden["solids"].as_array().expect("solids") {
        let rgb: Vec<u8> = counts(&case["rgb"]).iter().map(|v| *v as u8).collect();
        let got = host_counts(&rgb.repeat(16));
        assert_eq!(got.to_vec(), counts(&case["counts"]), "{rgb:?}");
    }
}
