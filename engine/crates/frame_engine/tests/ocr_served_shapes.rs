//! The input shapes the OCR preprocess asks for are shapes the loaded networks serve.
//!
//! `det_canvas` sizes the detector input as PaddleOCR's `DetResizeForTest` does (any multiple of
//! 32 up to the plan's `det_max_side`) and the recogniser's batch width is `48 * widest ratio`;
//! the shape the session is asked for must not depend on a table of sizes picked beforehand.

use frame_engine::branches::ocr::det_canvas;
use frame_engine::branches::ocr::lines::{plan_batches, rec_ratio};
use frame_engine::engine::native::default_ocr_shapes;
use frame_engine::wire::plan::OcrSpec;
use ppocr_rs::buckets::{Shape, ShapeSlots};
use ppocr_rs::graph::{lower_det, lower_rec};
use ppocr_rs::manifest::Manifest;
use ppocr_rs::weights::WeightPlan;
use ppocr_rs::{DetSpec, RecSpec};
use std::path::Path;

fn fixture(name: &str) -> Manifest {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../ppocr_rs/tests/fixtures")
        .join(name);
    Manifest::read(&dir).expect("the fixture's model.json")
}

/// The session's own rule for a shape asked after load: the network lowers it with the weights
/// it already holds (`DeviceSession` lowers it on its first call and refuses anything else).
fn served_by(shapes: &mut ShapeSlots<()>, held: &[WeightPlan], shape: Shape, spec: &Spec) -> bool {
    let lowered = match (spec, shape) {
        (Spec::Det(s), Shape::Det { h, w }) => lower_det(s, (h, w)),
        (Spec::Rec(s), Shape::Rec { w }) => lower_rec(s, w),
        _ => return false,
    };
    lowered.is_ok_and(|l| l.weights == held)
        && shapes.get_or_make(shape, || Ok::<_, ()>(())).is_ok()
}

enum Spec {
    Det(DetSpec),
    Rec(RecSpec),
}

/// The plan `engine_inference.py` sends: a 736 minimum side, capped at the profile's 1920.
fn live_plan() -> OcrSpec {
    OcrSpec {
        detector: "paddleocr_det_trt_uint8".into(),
        recogniser: "paddleocr_rec_trt_uint8".into(),
        batch: 16,
        max_lines: 128,
        det_side: 736,
        det_limit: "min".into(),
        det_max_side: 1920,
        det_antialias: false,
        thresh: 0.2,
        box_thresh: 0.45,
        unclip_ratio: 1.4,
        taps: 1,
        line_reader: None,
    }
}

fn det_shape(w: u32, h: u32) -> Shape {
    let (input, _) = det_canvas(&live_plan(), w, h).expect("a canvas");
    let [_, 3, rh, rw] = input.shape else {
        panic!("a planar input");
    };
    Shape::det(rh as usize, rw as usize).expect("a detector shape")
}

#[test]
fn the_detector_shape_of_a_photo_is_served() {
    let spec = DetSpec::from_manifest(&fixture("tiny_det")).expect("a detector");
    let held = lower_det(&spec, (64, 96)).expect("lowers").weights;
    let spec = Spec::Det(spec);
    let mut slots = ShapeSlots::new(default_ocr_shapes().into_iter().map(|s| (s, ())));
    // landscape 640 x 480, portrait 480 x 640, a phone photo, a panorama and very large ones
    for (w, h) in [
        (640, 480),
        (480, 640),
        (4032, 3024),
        (3024, 4032),
        (8000, 1200),
        (12000, 9000),
        (20000, 20000),
    ] {
        let shape = det_shape(w, h);
        assert!(
            served_by(&mut slots, &held, shape, &spec),
            "a {w}x{h} photo asks the detector for {shape:?}"
        );
    }
}

#[test]
fn the_recogniser_width_of_a_batch_is_served() {
    let spec = RecSpec::from_manifest(&fixture("tiny_rec")).expect("a recogniser");
    let held = lower_rec(&spec, 72).expect("lowers").weights;
    let spec = Spec::Rec(spec);
    let mut slots = ShapeSlots::new(default_ocr_shapes().into_iter().map(|s| (s, ())));
    // lines 7.4 and 31 times wider than tall: batches 356 and 1488 wide, widths no table lists
    for width in [356, 1488, 2048] {
        let quad = [[0, 0], [width, 0], [width, 48], [0, 48]];
        let ratio = rec_ratio(&quad).expect("a ratio");
        let batch = plan_batches(&[ratio], 16, 2048)[0].width;
        let shape = Shape::rec(batch as usize).expect("a recogniser shape");
        assert!(served_by(&mut slots, &held, shape, &spec), "{shape:?}");
    }
}
