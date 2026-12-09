//! The polygon and rectangularity of masks against what the Python service computed
//! (`contracts/json/segmenter_wire_cases.json`, written once from the v0.7.0 Python service, which
//! is deleted: the file is frozen and this test is its guard).

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use op_segment::{MAX_POINTS, bbox_norm, mask_polygon, rectangularity};
use serde::Deserialize;

const CASES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../contracts/json/segmenter_wire_cases.json"
));

#[derive(Deserialize)]
struct Document {
    bbox_cases: Vec<BboxCase>,
    mask_goldens: Vec<Golden>,
}

#[derive(Deserialize)]
struct BboxCase {
    name: String,
    width: usize,
    height: usize,
    bbox_px: [f32; 4],
    bbox_norm: Option<[f64; 4]>,
}

#[derive(Deserialize)]
struct Golden {
    name: String,
    width: usize,
    height: usize,
    rle: Vec<usize>,
    mask_iou: f64,
    polygon: Option<Vec<[f64; 2]>>,
}

fn document() -> Document {
    serde_json::from_str(CASES).unwrap()
}

fn mask_of(golden: &Golden) -> Vec<u8> {
    let mut mask = Vec::with_capacity(golden.width * golden.height);
    for (i, run) in golden.rle.iter().enumerate() {
        mask.resize(mask.len() + run, u8::from(i % 2 == 1));
    }
    assert_eq!(mask.len(), golden.width * golden.height, "{}", golden.name);
    mask
}

/// Even-odd point in polygon, the polygon in the mask's pixel units.
fn inside(polygon: &[[f64; 2]], x: f64, y: f64) -> bool {
    let mut crossings = false;
    let mut previous = polygon[polygon.len() - 1];
    for &point in polygon {
        if (point[1] > y) != (previous[1] > y)
            && x < (previous[0] - point[0]) * (y - point[1]) / (previous[1] - point[1]) + point[0]
        {
            crossings = !crossings;
        }
        previous = point;
    }
    crossings
}

/// The area of two normalized polygons as sets of 4 samples per pixel; the answer is area of the
/// intersection over area of the union.
fn area_iou(a: &[[f64; 2]], b: &[[f64; 2]], width: usize, height: usize) -> f64 {
    let scale = |polygon: &[[f64; 2]]| -> Vec<[f64; 2]> {
        polygon
            .iter()
            .map(|p| [p[0] * width as f64, p[1] * height as f64])
            .collect()
    };
    let (a, b) = (scale(a), scale(b));
    let (mut both, mut either) = (0_u32, 0_u32);
    for y in 0..height {
        for x in 0..width {
            for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let (px, py) = (x as f64 + dx, y as f64 + dy);
                let (in_a, in_b) = (inside(&a, px, py), inside(&b, px, py));
                both += u32::from(in_a && in_b);
                either += u32::from(in_a || in_b);
            }
        }
    }
    if either == 0 {
        return 1.0;
    }
    f64::from(both) / f64::from(either)
}

#[test]
fn rectangularity_equals_the_python_value() {
    for golden in document().mask_goldens {
        let got = rectangularity(&mask_of(&golden), golden.width, golden.height);
        assert!(
            (got - golden.mask_iou).abs() < 1e-9,
            "{}: {got} against {}",
            golden.name,
            golden.mask_iou
        );
    }
}

#[test]
fn polygons_cover_the_area_of_the_python_polygons() {
    for golden in document().mask_goldens {
        let got = mask_polygon(&mask_of(&golden), golden.width, golden.height);
        match (&golden.polygon, got) {
            (None, None) => {}
            (Some(expected), Some(polygon)) => {
                assert!(
                    (3..=MAX_POINTS).contains(&polygon.len()),
                    "{}: {} points",
                    golden.name,
                    polygon.len()
                );
                assert!(
                    polygon.iter().flatten().all(|v| (0.0..=1.0).contains(v)),
                    "{}: a point outside the frame",
                    golden.name
                );
                let iou = area_iou(expected, &polygon, golden.width, golden.height);
                assert!(iou >= 0.99, "{}: area IoU {iou}", golden.name);
            }
            (expected, got) => panic!(
                "{}: python {} a polygon, rust {}",
                golden.name,
                if expected.is_some() { "has" } else { "has no" },
                if got.is_some() { "has one" } else { "has none" }
            ),
        }
    }
}

#[test]
fn boxes_are_clamped_ordered_and_degenerate_ones_dropped() {
    let cases = document().bbox_cases;
    assert!(cases.iter().any(|c| c.bbox_norm.is_none()));
    for case in cases {
        let got = bbox_norm(case.bbox_px, case.width, case.height);
        match (case.bbox_norm, got) {
            (None, None) => {}
            (Some(expected), Some(got)) => {
                for (e, g) in expected.iter().zip(got) {
                    assert!((e - g).abs() < 1e-9, "{}: {got:?}", case.name);
                }
            }
            (expected, got) => panic!("{}: {expected:?} against {got:?}", case.name),
        }
    }
}
