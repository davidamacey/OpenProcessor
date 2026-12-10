//! Rung 2 of the parity ladder on the host for the anchor decode of the original `YOLOv5` head (`anchor_decode_f32`):
//! the kernel's arithmetic as written (the host reference with `f32`) against its f64 oracle (the same body with
//! `f64`), judged by the kernel's row of `engine/kernels/tolerances.toml`, a hand-computed anchor of yolov5 v7.0
//! `Detect.forward`, and defects the kernel could plausibly carry, which must miss their limit by at least
//! [`gpu_parity::PLANTED_MARGIN`]. `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing.

#[expect(
    dead_code,
    reason = "the FP16 helpers of the shared module serve the other numerics tests"
)]
mod common;

mod anchor_case;

use anchor_case::{ANCHORS, BATCH, LEVELS, NA, NC, PIXELS};
use common::{cmp32, measuring, passes, tolerance, values, wide32};
use gpu_nn::reference::anchor::decode;
use gpu_nn::shape::AnchorLevels;
use gpu_parity::PLANTED_MARGIN;

fn raw(seed: u32) -> Vec<f32> {
    values(BATCH * PIXELS * NA * (NC + 5), seed, 0.0, 1.0)
}

fn run32(raw: &[f32]) -> (Vec<f32>, Vec<f32>) {
    decode(raw, &ANCHORS, (BATCH, PIXELS, NA, NC), &LEVELS)
}

fn caught(defect: &str, got: &[f32], want: &[f32]) {
    let agreement = cmp32(got, want);
    if measuring() {
        eprintln!("anchor_decode_f32, planted {defect}: {agreement:?}");
        return;
    }
    let ratio = tolerance("anchor_decode_f32")
        .check_planted(&agreement, defect, PLANTED_MARGIN)
        .unwrap_or_else(|error| panic!("anchor_decode_f32: {error}; {agreement:?}"));
    eprintln!("anchor_decode_f32, planted {defect}: {ratio:.1} times the limit");
}

#[test]
fn the_emulation_equals_the_f64_oracle() {
    for seed in [3, 17, 91] {
        let raw = raw(seed);
        let (boxes, scores) = run32(&raw);
        let (wide_boxes, wide_scores) = decode(
            &wide32(&raw),
            &wide32(&ANCHORS),
            (BATCH, PIXELS, NA, NC),
            &LEVELS,
        );
        let narrow = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
        let case = format!("seed {seed}");
        passes(
            "anchor_decode_f32",
            &format!("{case} boxes"),
            &cmp32(&boxes, &narrow(&wide_boxes)),
        );
        passes(
            "anchor_decode_f32",
            &format!("{case} scores"),
            &cmp32(&scores, &narrow(&wide_scores)),
        );
    }
}

#[test]
fn one_anchor_is_what_yolov5_computes() {
    // Level 0, pixel (x 1, y 2), anchor 0 (10 x 13 pixels), every sigmoid output 0.5 but objectness 0.8 and the
    // first class 0.25: xy = (2 * 0.5 + (cell - 0.5)) * 8 = (12, 20); wh = (2 * 0.5)^2 * anchor = (10, 13).
    let mut raw = vec![0.5f32; BATCH * PIXELS * NA * (NC + 5)];
    let at = ((PIXELS + 2 * 8 + 1) * NA) * (NC + 5); // the second image's pixel (1, 2) of level 0, anchor 0
    raw[at + 4] = 0.8;
    raw[at + 5] = 0.25;
    let (boxes, scores) = run32(&raw);
    let t = (PIXELS + 2 * 8 + 1) * NA;
    assert_eq!(&boxes[t * 4..t * 4 + 4], &[7.0, 13.5, 17.0, 26.5]);
    assert!((scores[t * NC] - 0.2).abs() < 1e-7 && (scores[t * NC + 1] - 0.4).abs() < 1e-7);
    // The third anchor of the last pixel of level 2 (stride 32, anchor 373 x 326): centre (2 * 0.5 + 0.5) * 32.
    let t = (PIXELS - 1) * NA + 2;
    let (cx, cy) = (1.5f32 * 32.0, 1.5f32 * 32.0);
    assert_eq!(
        &boxes[(PIXELS * NA + t) * 4..(PIXELS * NA + t) * 4 + 4],
        &[cx - 186.5, cy - 163.0, cx + 186.5, cy + 163.0]
    );
}

#[test]
fn planted_defects_are_caught() {
    let raw = raw(5);
    let (boxes, scores) = run32(&raw);
    let (b, s) = (BATCH * PIXELS * NA, NC);
    assert_eq!((boxes.len(), scores.len()), (b * 4, b * s));
    let wide = |anchors: &[f32], levels: &AnchorLevels| {
        decode(&raw, anchors, (BATCH, PIXELS, NA, NC), levels)
    };
    // the anchors in stride units instead of pixels
    let small: Vec<f32> = ANCHORS.iter().map(|v| v / 8.0).collect();
    caught(
        "anchors not scaled by the stride",
        &wide(&small, &LEVELS).0,
        &boxes,
    );
    // a cell offset of +0.5 instead of -0.5 (the anchor-free head's convention)
    let mut shifted = raw.clone();
    for row in shifted.chunks_mut(NC + 5) {
        row[0] += 0.5 / 8.0;
    }
    caught(
        "a cell offset of +0.5",
        &decode(&shifted, &ANCHORS, (BATCH, PIXELS, NA, NC), &LEVELS).0,
        &boxes,
    );
    // the level's stride of the neighbour
    let mut wrong = LEVELS;
    wrong.strides = [16.0, 16.0, 32.0, 0.0];
    caught(
        "the wrong stride on level 0",
        &wide(&ANCHORS, &wrong).0,
        &boxes,
    );
    // objectness not multiplied into the class scores
    let plain: Vec<f32> = raw.chunks(NC + 5).flat_map(|r| r[5..].to_vec()).collect();
    caught("the class probability alone", &plain, &scores);
    // width and height exchanged
    let mut swapped = ANCHORS;
    for pair in swapped.chunks_mut(2) {
        pair.swap(0, 1);
    }
    caught(
        "anchor width and height exchanged",
        &wide(&swapped, &LEVELS).0,
        &boxes,
    );
}
