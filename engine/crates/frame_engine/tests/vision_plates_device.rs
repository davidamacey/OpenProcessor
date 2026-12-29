//! `Plates` of `op.vision.v1beta1` on a card against layer 1 (plan 38, section E3): the plates found in
//! the boxes a call names are those the branch `region` finds with the product's detector in the same
//! boxes, less a plate two boxes share and those over a vehicle's limit. A text is one the product
//! would keep; that it is the text the product's own line reader gives is held by
//! `tests/live/test_vision_route_parity.py`, which needs the running product.
//!
//! Inputs: `OP_TRT_TEST_MODELS` (the model repository with built engines, `plate_detector` and
//! `plate_reader` among them: their weights are not published), `OP_PLATE_TEST_PHOTOS` (public `.jpg`
//! photos that show number plates), `OP_TRT_LIB_DIR` optional. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test vision_plates_device`.

#![cfg(feature = "gpu-tests")]

#[path = "door_host/mod.rs"]
#[expect(
    dead_code,
    reason = "the host is shared with the tests of the door, which use the rest"
)]
mod door_host;
#[expect(
    dead_code,
    reason = "the card is shared with the goldens of the other methods, which use the rest"
)]
mod vision_goldens;

use std::path::{Path, PathBuf};

use bytes::Bytes;
use op_vision_proto::v1beta1 as pb;
use serde_json::{Value, json};

use self::vision_goldens::{Card, call, content, default_of};

/// The bar of plan 38, section E3, for the boxes and scores of one network over the same pixels.
const WITHIN: f64 = 1e-4;
/// The photos read of `OP_PLATE_TEST_PHOTOS`.
const PHOTOS: usize = 32;

fn name_of(spec: &Value) -> String {
    spec["model"].as_str().expect("a model name").to_owned()
}

/// The model repository, its two plate models present.
fn models(names: &[String]) -> PathBuf {
    let root = gpu_parity::inputs::required_path(
        "OP_TRT_TEST_MODELS",
        "the model repository with built engines",
    );
    for name in names {
        let config = root.join(name).join("config.pbtxt");
        assert!(
            config.is_file(),
            "missing input OP_TRT_TEST_MODELS: it holds no {name}"
        );
    }
    root
}

fn photos(dir: &Path) -> Vec<(String, Bytes)> {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut files: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    files.retain(|path| {
        path.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("jpg"))
    });
    files.sort();
    files.truncate(PHOTOS);
    assert!(!files.is_empty(), "{}: no .jpg photos", dir.display());
    let read = |path: PathBuf| {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        (path.display().to_string(), Bytes::from(bytes))
    };
    files.into_iter().map(read).collect()
}

/// A plate as layer 1 finds it: which box, its place in the photo, its score.
type Find = (usize, [f64; 4], f64);

/// What the branch `region` finds in `boxes`, in the order of the answer: box after box, the best first.
async fn finds(card: &Card, image: &Bytes, boxes: &[[f64; 4]], detector: &Value) -> Vec<Find> {
    let plan = json!({"version": 1, "branches": ["region"], "region_detector": detector});
    let outputs = card.photo(image, &plan, Some(boxes)).await;
    let (found, scores) = (outputs.f64s("region_boxes"), outputs.f64s("region_scores"));
    let counts = outputs.i32s("region_counts");
    let owners = counts.iter().enumerate();
    let owners = owners.flat_map(|(at, &n)| (0..n).map(move |_| at));
    let mut all: Vec<Find> = owners
        .zip(found.as_chunks::<4>().0)
        .zip(scores)
        .map(|((at, &[x1, y1, x2, y2]), score)| {
            let [left, top, right, bottom] = boxes[at];
            let (w, h) = (right - left, bottom - top);
            let area = [left + x1 * w, top + y1 * h, left + x2 * w, top + y2 * h];
            (at, area, score)
        })
        .collect();
    all.sort_by(|a, b| a.0.cmp(&b.0).then(b.2.total_cmp(&a.2)));
    all
}

async fn plates(card: &Card, name: &str, image: &Bytes, boxes: &[[f64; 4]]) -> Vec<pb::Plate> {
    let a_box = |b: &[f64; 4]| {
        let [x1, y1, x2, y2] = b.map(|v| v as f32);
        pb::Box { x1, y1, x2, y2 }
    };
    let request = pb::PlatesRequest {
        image: Some(content(image)),
        spec: Some(pb::PlatesSpec {
            vehicle_boxes: boxes.iter().map(a_box).collect(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let answer = card.vision().plates(call(request)).await;
    let answer = answer.unwrap_or_else(|status| panic!("{name}: Plates: {status}"));
    answer.into_inner().result.expect("a result").plates
}

#[track_caller]
fn same(what: &str, plate: &pb::Plate, (_, area, score): &Find) {
    let b = plate.r#box.expect("a box");
    let got = [b.x1, b.y1, b.x2, b.y2, plate.detector_score].map(f64::from);
    let wanted = [area[0], area[1], area[2], area[3], *score];
    for (g, w) in got.iter().zip(wanted) {
        assert!(
            (g - w).abs() <= WITHIN,
            "{what}: {got:?} against {wanted:?}"
        );
    }
}

/// A text the product's rules let through, or none.
#[track_caller]
fn held_to_the_rules(what: &str, plate: &pb::Plate, rules: &Value) {
    if plate.text.is_empty() {
        assert!(plate.score == 0.0, "{what}: a score of no text");
        return;
    }
    let number = |name: &str| rules[name].as_f64().expect("a number");
    let allowed = rules["allowed"].as_str().expect("the characters");
    let length = plate.text.len() as f64;
    assert!(
        (number("len_min")..=number("len_max")).contains(&length)
            && plate.text.chars().all(|c| allowed.contains(c))
            && f64::from(plate.score) >= number("min_confidence") - WITHIN,
        "{what}: the product keeps no such text"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn plates_answers_what_the_products_detector_finds_in_the_same_boxes() {
    gpu_parity::inputs::require_gpu_switch();
    let defaults = default_of("plates");
    let detector = &defaults["detector"];
    let names = [name_of(detector), name_of(&defaults["line_reader"])];
    let root = models(&names);
    let dir = gpu_parity::inputs::required_path(
        "OP_PLATE_TEST_PHOTOS",
        "public .jpg photos that show number plates",
    );
    let card = Card::start(&root, &names).await;
    let most = defaults["per_vehicle"].as_u64().expect("a limit");
    let most = usize::try_from(most).expect("small");
    let (mut found, mut read) = (0, 0);
    for (name, image) in photos(&dir) {
        // the whole picture as a box: a caller's box is a vehicle and has a vehicle's limit
        let whole = [[0.0, 0.0, 1.0, 1.0]];
        let wanted = finds(&card, &image, &whole, detector).await;
        let before = card.photos_answered();
        let got = plates(&card, &name, &image, &whole).await;
        assert_eq!(card.photos_answered() - before, 1, "{name}: one decode");
        assert_eq!(got.len(), wanted.len().min(most), "{name}: plates");
        for (plate, find) in got.iter().zip(&wanted) {
            same(&name, plate, find);
            held_to_the_rules(&name, plate, &defaults["text"]);
        }
        // the two halves share no plate, so each half's are its own
        let halves = [[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]];
        let wanted = finds(&card, &image, &halves, detector).await;
        let got = plates(&card, &name, &image, &halves).await;
        for half in 0..halves.len() {
            let wanted: Vec<_> = wanted.iter().filter(|find| find.0 == half).collect();
            let index = i32::try_from(half).expect("small");
            let of_half = |plate: &&pb::Plate| plate.vehicle.is_some_and(|v| v.index == index);
            let got: Vec<_> = got.iter().filter(of_half).collect();
            assert_eq!(got.len(), wanted.len().min(most), "{name}: half {half}");
            for (plate, find) in got.iter().zip(wanted) {
                same(&format!("{name}: half {half}"), plate, find);
            }
        }
        found += got.len();
        read += got.iter().filter(|plate| !plate.text.is_empty()).count();
    }
    card.close().await;
    assert!(
        found > 0 && read > 0,
        "the photos must show plates that can be read: {found} found, {read} read"
    );
}
