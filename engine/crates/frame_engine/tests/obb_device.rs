//! `obb` on a card: a converted oriented-box model over one photo, through the photo flow. The photo
//! is a PNG of the side the model is served at, so the letterbox is the identity and the model sees
//! the picture's own bytes (the host route decodes a PNG exactly): the answer's corners are compared
//! with the boxes the reference implementation gives those bytes. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test obb_device`.
#![cfg(feature = "gpu-tests")]

mod oriented_rig;
mod photo_rig;
mod yolo_card;

use std::f32::consts::FRAC_PI_4;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use frame_engine::admission::RequestClock;
use frame_engine::pipeline::{ImageInput, Photo, PhotoAnswer, RequestState, Tensor};
use frame_engine::repository::ModelRepository;
use frame_engine::wire::branch_status::BranchState;
use frame_engine::wire::parse_plan;
use gpu_nn::net::fp16::Precision;
use yolors::arch::{Spec, Task};
use yolors::manifest::Manifest;
use yolors::reference::{Tensor as Reference, Weights, forward};

use self::oriented_rig::oriented_repository;
use self::photo_rig::photo_flow;
use self::yolo_card::Card;

const NAME: &str = "oriented_under_test";
/// The side of the photo and of the model's input: the host reference at the 1024 the model is
/// converted at would take far longer.
const SIDE: usize = 320;
/// The best boxes of the reference that are looked for in the answer.
const COMPARED: usize = 20;

/// A row of the reference: `cx, cy, w, h, score, class, angle`.
type Row = [f32; 7];
/// Four corners `x, y`.
type Corners = [[f32; 2]; 4];
/// A row of the answer: corners in pixels, upright bounds normalised, score, class.
type Answered = (Corners, [f32; 4], f32, i32);

/// The grey picture of bright blocks on a dark ground, interleaved RGB.
fn picture() -> Vec<u8> {
    (0..SIDE * SIDE)
        .flat_map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            let grey = if (x / 64 + y / 24).is_multiple_of(2) {
                220
            } else {
                40
            };
            [grey; 3]
        })
        .collect()
}

fn photo(rgb: &[u8]) -> Photo {
    let mut png = Vec::new();
    image::RgbImage::from_raw(SIDE as u32, SIDE as u32, rgb.to_vec())
        .expect("a picture")
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("a PNG");
    let plan = format!(
        r#"{{"version": 1, "branches": ["obb"], "obb": {{"model": "{NAME}", "input_size": {SIDE}, "letterbox_fill": 114}}}}"#
    );
    Photo {
        image: ImageInput::Bytes(Bytes::from(png)),
        plan: parse_plan(plan.as_bytes(), false, false).expect("plan"),
        boxes: None,
        derived: None,
        request: Arc::new(RequestState::new(RequestClock::start(Instant::now(), 60.0))),
    }
}

/// The reference implementation's rows with a score, FP32, best first.
fn reference(spec: &Spec, weights: &Path, rgb: &[u8]) -> Vec<Row> {
    let weights = Weights::read(weights).expect("the weights");
    let planes = (0..3)
        .flat_map(|c| rgb.iter().skip(c).step_by(3).map(|&v| f32::from(v)))
        .collect();
    let input = Reference::new(vec![1, 3, SIDE, SIDE], planes);
    let values = forward(spec, &weights, &input).rows.data;
    let rows = values.as_chunks::<7>().0;
    rows.iter().copied().filter(|r| r[4] > 0.0).collect()
}

/// The bar `yolors` holds a value of a row to against a reference summed in `f64`.
fn within(value: f32) -> f32 {
    2e-3 + 2e-4 * value.abs()
}

/// The four corners of a reference row, as a set of points.
fn points(row: &Row) -> Corners {
    let [cx, cy, w, h, _, _, angle] = *row;
    let (sin, cos) = angle.sin_cos();
    [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)].map(|(u, v)| {
        let (along, across) = (u * w / 2.0, v * h / 2.0);
        [
            cx + along * cos - across * sin,
            cy + along * sin + across * cos,
        ]
    })
}

/// How far a corner may lie from the reference's when each value of the row is inside its bar.
fn corner_bar(row: &Row) -> f32 {
    let [cx, cy, w, h, _, _, angle] = *row;
    within(cx) + within(cy) + within(w) + within(h) + (w + h) / 2.0 * within(angle)
}

/// Whether a row's box has an area inside the photo.
fn inside(row: &Row) -> bool {
    let corners = points(row);
    let clamped = |axis: usize| {
        let along = corners.map(|p| p[axis].clamp(0.0, SIDE as f32));
        let low = along.iter().copied().fold(f32::INFINITY, f32::min);
        let high = along.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        high - low
    };
    row[2] > 0.0 && row[3] > 0.0 && clamped(0) > 0.01 && clamped(1) > 0.01
}

fn answered(answer: &PhotoAnswer) -> Vec<Answered> {
    let get = |name: &str| {
        answer
            .outputs
            .iter()
            .find(|(n, _)| n == name)
            .map_or_else(|| panic!("no output {name}"), |(_, t)| t)
    };
    let floats = |name: &str| match get(name) {
        Tensor::Fp32 { data, .. } => data.clone(),
        other => panic!("{name} is FP32: {other:?}"),
    };
    let Tensor::Int32 { data: classes, .. } = get("obb_classes") else {
        panic!("obb_classes is INT32")
    };
    let (corners, boxes, scores) = (
        floats("obb_corners"),
        floats("obb_boxes"),
        floats("obb_scores"),
    );
    let rows = scores.len();
    assert_eq!(
        (corners.len(), boxes.len(), classes.len()),
        (rows * 8, rows * 4, rows)
    );
    let side = SIDE as f32;
    corners
        .as_chunks::<8>()
        .0
        .iter()
        .zip(boxes.as_chunks::<4>().0)
        .zip(scores.iter().zip(classes))
        .map(|((c, b), (score, class))| {
            let c = std::array::from_fn(|i| [c[2 * i] * side, c[2 * i + 1] * side]);
            (c, *b, *score, *class)
        })
        .collect()
}

/// The first corner and the order are the canonical form's, and the upright bounds are the
/// corners', clamped.
fn assert_canonical((c, bounds, _, _): &Answered) {
    let length = |a: usize, b: usize| (c[a][0] - c[b][0]).hypot(c[a][1] - c[b][1]);
    assert!(length(0, 3) >= length(0, 1) - 0.01, "the long side: {c:?}");
    let angle = (c[0][1] - c[3][1]).atan2(c[0][0] - c[3][0]);
    assert!(
        (-FRAC_PI_4 - 0.01..3.0 * FRAC_PI_4 + 0.01).contains(&angle),
        "angle {angle} of {c:?}"
    );
    let side = SIDE as f32;
    for (axis, low, high) in [(0, bounds[0], bounds[2]), (1, bounds[1], bounds[3])] {
        let along = c.map(|p| (p[axis] / side).clamp(0.0, 1.0));
        let want_low = along.iter().copied().fold(f32::INFINITY, f32::min);
        let want_high = along.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (low - want_low).abs() <= 1e-5 && (high - want_high).abs() <= 1e-5,
            "bounds {bounds:?} of {c:?}"
        );
    }
}

/// Each of the best reference boxes that lies in the photo is a row of the answer of its own: the
/// class, the score and the four points within their bars. Rows are matched, not compared by
/// place, and corners as a set: two scores a rounding apart may swap, and a near square may swap
/// its sides.
fn assert_served(got: &[Answered], want: &[Row]) {
    let wanted: Vec<&Row> = want.iter().take(COMPARED).filter(|r| inside(r)).collect();
    assert!(!wanted.is_empty(), "the host found no box to compare");
    let mut free = vec![true; got.len()];
    for row in wanted {
        let bar = corner_bar(row);
        let at = got
            .iter()
            .zip(&free)
            .position(|((corners, _, score, class), &unused)| {
                unused
                    && *class == row[5] as i32
                    && (score - row[4]).abs() <= within(row[4])
                    && points(row).iter().all(|p| {
                        corners
                            .iter()
                            .any(|q| (p[0] - q[0]).hypot(p[1] - q[1]) <= bar)
                    })
            });
        let at = at.unwrap_or_else(|| panic!("no row of the answer matches {row:?}"));
        free[at] = false;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn a_photo_gets_the_rotated_boxes_the_reference_gives_its_pixels() {
    gpu_parity::inputs::require_gpu_switch();
    let source = gpu_parity::inputs::required_path(
        "OP_OBB_TEST_MODEL_DIR",
        "the folder of one converted YOLO26 oriented-box model (model.json and its weights)",
    );
    let root = oriented_repository(NAME, SIDE, &source);
    let version = root.path().join(NAME).join("1");
    let manifest = Manifest::read(&version).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("a built-in template");
    assert_eq!(spec.task, Task::Obb, "{}", manifest.name);
    let rgb = picture();

    let Card {
        gpu,
        repository,
        metrics,
    } = yolo_card::card(root.path(), Precision::Fp32);
    repository.load(NAME).await.expect("the model loads");
    let flow = photo_flow(gpu, metrics);

    let answer = flow.process(photo(&rgb)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["obb"], BranchState::Ok);
    let got = answered(&answer);
    assert!(
        got.windows(2).all(|w| w[0].2 >= w[1].2 - 1e-6),
        "not best first"
    );
    got.iter().for_each(assert_canonical);
    assert_served(
        &got,
        &reference(&spec, &version.join(&manifest.file.name), &rgb),
    );

    // every model thread ends before the card side is dropped, as at the engine's close
    let unload = tokio::task::spawn_blocking(move || repository.unload_all());
    let failed = unload.await.expect("the unload ran");
    assert!(failed.is_empty(), "{failed:?}");
    drop(flow);
}
