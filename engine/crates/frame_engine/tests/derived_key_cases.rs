//! The key rule of derived files against `contracts/json/derived_key_cases.json`: every box id,
//! crop variant, file name, thumbnail and whole key the Python rule (`src/domain/derived_keys.py`)
//! was run on, with its answer.

use frame_engine::photo::cut::{plain_boxes, variant_rect};
use frame_engine::photo::derived_files::{
    JpegClass, RENDITIONS, box_id, crop_name, rendition_file_name, variant,
};
use gpu_frame::Chroma;
use op_storage::keys::{ContentHash, DerivedKind, ImageId, ProjectId, StorageKey};
use serde_json::Value;

const CASES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../contracts/json/derived_key_cases.json"
));

fn cases() -> Value {
    serde_json::from_str(CASES).expect("the cases file is JSON")
}

fn list<'a>(all: &'a Value, name: &str) -> &'a Vec<Value> {
    all[name].as_array().expect("a list of cases")
}

fn bbox(case: &Value) -> [f64; 4] {
    let items = case["box"].as_array().expect("a box");
    std::array::from_fn(|i| items[i].as_f64().expect("a number"))
}

fn number(case: &Value, name: &str) -> f64 {
    case[name].as_f64().expect("a number")
}

fn side(case: &Value, name: &str) -> u32 {
    u32::try_from(case[name].as_u64().expect("an integer")).expect("a side")
}

fn text<'a>(case: &'a Value, name: &str) -> &'a str {
    case[name].as_str().expect("a string")
}

#[test]
fn the_cases_are_at_least_two_hundred() {
    let all = cases();
    let total: usize = ["box_ids", "variants", "crop_names", "renditions", "keys"]
        .iter()
        .map(|k| list(&all, k).len())
        .sum();
    assert!(total >= 200, "{total} cases");
}

#[test]
fn every_box_id_is_the_one_python_made() {
    let all = cases();
    for case in list(&all, "box_ids") {
        assert_eq!(box_id(bbox(case)), text(case, "box_id"), "{case}");
    }
}

#[test]
fn every_variant_is_the_one_python_made() {
    let all = cases();
    for case in list(&all, "variants") {
        let got = variant(
            number(case, "pad"),
            side(case, "min_side"),
            side(case, "max_side"),
        );
        assert_eq!(got, text(case, "variant"), "{case}");
    }
}

#[test]
fn every_crop_name_is_the_one_python_made() {
    let all = cases();
    for case in list(&all, "crop_names") {
        let got = crop_name(
            bbox(case),
            number(case, "pad"),
            side(case, "min_side"),
            side(case, "max_side"),
        );
        assert_eq!(got, text(case, "name"), "{case}");
    }
}

#[test]
fn a_detected_crop_is_named_from_the_float_frame_box_not_the_cut_rectangle() {
    let all = cases();
    let detected = list(&all, "detected_crops");
    assert!(detected.len() >= 40, "{} cases", detected.len());
    for case in detected {
        let size = case["size"].as_array().expect("a size");
        let size = std::array::from_fn::<u32, 2, _>(|i| {
            u32::try_from(size[i].as_u64().expect("an integer")).expect("a side")
        });
        let frame_box = std::array::from_fn(|i| case["frame_box"][i].as_f64().expect("a number"));
        let [norm] = plain_boxes(None, &[frame_box], size.into())[..] else {
            panic!("one box in, one box out");
        };
        assert_eq!(crop_name(norm, 0.0, 0, 0), text(case, "name"), "{case}");
    }
}

#[test]
fn every_preview_rectangle_is_the_one_python_cut_geometry_made() {
    let all = cases();
    let previews = list(&all, "previews");
    assert!(previews.len() >= 80, "{} cases", previews.len());
    for case in previews {
        let size = case["size"].as_array().expect("a size");
        let size = std::array::from_fn::<u32, 2, _>(|i| {
            u32::try_from(size[i].as_u64().expect("an integer")).expect("a side")
        });
        let want: [i64; 4] =
            std::array::from_fn(|i| case["context"][i].as_i64().expect("an integer"));
        let got = variant_rect(bbox(case), number(case, "pad"), size.into());
        assert_eq!(got, want, "{case}");
    }
}

#[test]
fn the_rendition_table_is_the_pinned_one() {
    let all = cases();
    let pinned = list(&all, "renditions");
    assert_eq!(pinned.len(), RENDITIONS.len());
    for (case, rendition) in pinned.iter().zip(RENDITIONS) {
        assert_eq!(text(case, "name"), rendition.name);
        assert_eq!(side(case, "long_side"), rendition.long_side);
        assert_eq!(
            u64::from(rendition.quality),
            case["quality"].as_u64().unwrap()
        );
        assert_eq!(text(case, "file_name"), rendition_file_name(&rendition));
    }
}

#[test]
fn the_jpeg_classes_are_the_pinned_ones() {
    let all = cases();
    let pinned = list(&all, "jpeg_classes");
    assert_eq!(pinned.len(), 2, "photo and poster");
    for case in pinned {
        let class = JpegClass::parse(text(case, "name")).expect("a class the engine knows");
        let want_chroma = match text(case, "chroma") {
            "420" => Chroma::Yuv420,
            "444" => Chroma::Yuv444,
            other => panic!("chroma {other}"),
        };
        assert_eq!(class.chroma(), want_chroma, "{case}");
        for rendition in &RENDITIONS {
            let want = case["quality"]
                .as_u64()
                .map_or(rendition.quality, |q| u8::try_from(q).expect("a quality"));
            assert_eq!(class.quality(rendition), want, "{case} {}", rendition.name);
        }
    }
}

#[test]
fn every_raw_preview_key_is_the_one_python_names_without_its_root() {
    let all = cases();
    let previews = list(&all, "raw_previews");
    assert!(previews.len() >= 6, "{} cases", previews.len());
    for case in previews {
        let hex = text(case, "sha256");
        let digest: [u8; 32] = std::array::from_fn(|i| {
            u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("a hex byte")
        });
        let project = ProjectId(case["project_key"].as_i64().expect("a key"));
        let key = StorageKey::raw_preview(project, &ContentHash(digest));
        assert_eq!(key.as_str(), text(case, "rust_key"), "{case}");
        assert_eq!(
            key.as_str(),
            format!("projects/{project}/derived/{}", text(case, "path")),
            "{case}"
        );
        assert_eq!(
            format!("store/{}", key.as_str()),
            text(case, "python_key"),
            "{case}"
        );
    }
}

#[test]
fn every_store_key_is_the_one_python_names_without_its_root() {
    let all = cases();
    for case in list(&all, "keys") {
        let kind = match text(case, "kind") {
            "crops" => DerivedKind::Crops,
            "thumbs" => DerivedKind::Thumbs,
            other => panic!("unknown kind {other}"),
        };
        let project = ProjectId(case["project_key"].as_i64().expect("a key"));
        let image = ImageId::parse(text(case, "image_id")).expect("a wire id");
        let key = StorageKey::derived(project, kind, &image, text(case, "name")).expect("a key");
        assert_eq!(key.as_str(), text(case, "rust_key"), "{case}");
        assert_eq!(
            format!("store/{}", key.as_str()),
            text(case, "python_key"),
            "{case}"
        );
    }
}
