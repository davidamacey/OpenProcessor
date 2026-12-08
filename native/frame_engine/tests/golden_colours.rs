//! The colour counts of the `signals` branch against numpy's (`tests/golden/colours.json`,
//! `scripts/codegen/frame_engine_colour_goldens.py`, from `src/domain/colours.py`): the naming
//! model the engine holds is the product's, its table is the same table, its centre box is the same box
//! and its counts are the same integers.

use std::collections::BTreeSet;

use frame_engine::branches::colour_names::{
    CLASSES, NAMES, TABLE_BITS, centre_box, class_table, host_counts, params,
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

fn rows(v: &Value) -> Vec<Vec<i64>> {
    v.as_array().expect("rows").iter().map(counts).collect()
}

#[test]
fn the_engines_model_is_the_products() {
    let golden = golden();
    assert_eq!(golden["table_bits"], TABLE_BITS);
    let names: Vec<&str> = golden["names"]
        .as_array()
        .expect("names")
        .iter()
        .map(|n| n.as_str().expect("a name"))
        .collect();
    assert_eq!(names, NAMES);
    let want = golden["params"].as_object().expect("params");
    let got = params();
    assert_eq!(got.len(), want.len());
    for (name, value) in got {
        assert_eq!(want[name].as_f64(), Some(value), "{name}");
    }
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
fn the_centre_box_is_pythons() {
    let golden = golden();
    let cases = golden["centre_boxes"].as_array().expect("boxes");
    assert!(cases.len() >= 40);
    for case in cases {
        let (w, h) = (
            u32::try_from(case["w"].as_u64().expect("w")).expect("w"),
            u32::try_from(case["h"].as_u64().expect("h")).expect("h"),
        );
        let want: Vec<u32> = counts(&case["box"])
            .iter()
            .map(|v| u32::try_from(*v).expect("a pixel"))
            .collect();
        let (x0, x1, y0, y1) = centre_box(w, h);
        assert_eq!(
            <[u32; 4]>::from((x0, x1, y0, y1)).to_vec(),
            want,
            "{w} x {h}"
        );
    }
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
        let got = host_counts(&picture(w, h, mode), w as u32, h as u32);
        let want = rows(&case["counts"]);
        assert_eq!(want.len(), 2);
        for row in 0..2 {
            assert_eq!(got[row].len(), CLASSES);
            assert_eq!(got[row].to_vec(), want[row], "{w} x {h} {mode} row {row}");
        }
        seen.extend((0..CLASSES).filter(|k| got[0][*k] > 0));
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
        let got = host_counts(&rgb.repeat(16), 4, 4);
        assert_eq!(
            got.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            rows(&case["counts"]),
            "{rgb:?}"
        );
    }
}
