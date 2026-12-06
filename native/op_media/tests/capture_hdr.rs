//! The HDR kind of a photo, from the tags ExifTool printed for public sample files
//! (`tests/fixtures/exiftool/hdr_dumps.json`: tag dumps only, never the images), and the reader's
//! second look at the images embedded in an Apple JPEG. The Python rules in
//! `src/domain/capture_hdr.py` give the same kinds (`tests/library/test_capture_hdr.py`), and
//! `contracts/json/capture_cases.json` holds the two to each other case by case.

mod common;

use std::path::Path;

use common::capture_json;
use op_media::capture::{hdr_kind, parse_capture, unknown_capture};
use serde_json::{Map, Value, json};

fn dumps() -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exiftool/hdr_dumps.json");
    let text = std::fs::read_to_string(path).expect("the dumps are committed");
    let doc: Value = serde_json::from_str(&text).expect("the dumps are JSON");
    doc["cases"].as_array().expect("cases").clone()
}

fn tags(value: Value) -> Map<String, Value> {
    value.as_object().expect("an object").clone()
}

#[test]
fn each_recorded_dump_gives_its_kind() {
    let rows = dumps();
    let mut kinds = std::collections::BTreeSet::new();
    for case in &rows {
        let mut read = tags(case["tags"].clone());
        if let Some(embedded) = case.get("embedded") {
            op_media::capture::merge_second_image(&mut read, &tags(embedded.clone()));
        }
        let want = case["expected"].as_str().unwrap();
        assert_eq!(hdr_kind(&read), Some(want), "{}", case["name"]);
        assert_eq!(
            parse_capture(&read).hdr_kind,
            Some(want),
            "{}",
            case["name"]
        );
        assert_eq!(capture_json(&parse_capture(&read))["hdr_kind"], want);
        kinds.insert(want);
    }
    assert_eq!(kinds.len(), 4, "{kinds:?}");
}

#[test]
fn a_plain_jpeg_is_none_and_a_missing_tag_table_is_null() {
    let plain = tags(json!({"File:MIMEType": "image/jpeg"}));
    assert_eq!(parse_capture(&plain).hdr_kind, Some("none"));
    for table in [
        json!({}),
        json!({"ExifTool:Error": "File format error"}),
        json!({"IFD0:Make": "Acme"}),
    ] {
        let meta = parse_capture(&tags(table));
        assert_eq!(meta.hdr_kind, None);
        assert_eq!(capture_json(&meta)["hdr_kind"], Value::Null);
    }
    assert_eq!(capture_json(&unknown_capture())["hdr_kind"], Value::Null);
}

#[test]
fn a_gain_map_beats_a_pq_transfer_and_the_edit_tags_are_no_signal() {
    let both = tags(json!({
        "File:MIMEType": "image/avif",
        "QuickTime:TransferCharacteristics": 16,
        "XMP-hdrgm:Version": "1.0",
    }));
    assert_eq!(hdr_kind(&both), Some("gain_map"));
    let edits = tags(json!({
        "File:MIMEType": "image/jpeg",
        "XMP-crs:HDREditMode": 1,
        "XMP-GCamera:HDRPMakerNote": "x",
        "Apple:HDRHeadroom": 1.5,
    }));
    assert_eq!(hdr_kind(&edits), Some("none"));
}

#[test]
fn only_a_jpeg_with_several_pictures_and_no_signal_needs_the_second_look() {
    use op_media::capture::needs_second_image;
    let several = tags(json!({"File:MIMEType": "image/jpeg", "MPF0:NumberOfImages": 2}));
    assert!(needs_second_image(&several));
    let one = tags(json!({"File:MIMEType": "image/jpeg", "MPF0:NumberOfImages": 1}));
    assert!(!needs_second_image(&one));
    let adobe = tags(json!({
        "File:MIMEType": "image/jpeg",
        "MPF0:NumberOfImages": 2,
        "XMP-hdrgm:Version": "1.0",
    }));
    assert!(!needs_second_image(&adobe));
    let heic = tags(json!({"File:MIMEType": "image/heic", "MPF0:NumberOfImages": 2}));
    assert!(!needs_second_image(&heic));
    assert!(!needs_second_image(&tags(
        json!({"MPF0:NumberOfImages": 2})
    )));
}

#[test]
fn the_second_look_merges_the_version_of_any_embedded_image_and_nothing_else() {
    use op_media::capture::merge_second_image;
    let mut read = tags(json!({"File:MIMEType": "image/jpeg", "MPF0:NumberOfImages": 2}));
    merge_second_image(&mut read, &tags(json!({"Doc2:AuxiliaryImageType": "x"})));
    assert_eq!(hdr_kind(&read), Some("none"));
    merge_second_image(
        &mut read,
        &tags(json!({"Doc3:Copy1:HDRGainMapVersion": 131_072})),
    );
    assert_eq!(hdr_kind(&read), Some("gain_map"));
    let mut nulls = tags(json!({"File:MIMEType": "image/jpeg"}));
    merge_second_image(&mut nulls, &tags(json!({"Doc2:HDRGainMapVersion": null})));
    assert_eq!(hdr_kind(&nulls), Some("none"));
}
