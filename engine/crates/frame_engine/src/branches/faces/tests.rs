use bytes::Bytes;
use gpu_frame::{KernelArg, OutputTensor};

use super::embed::{self, normalise};
use super::scrfd::{Dets, Faces, OUTPUT_NAMES};
use super::warp::{self, FaceWarps};
use super::*;

fn spec(coarse: u32, tile_side: u32, overlap: u32) -> FaceSpec {
    FaceSpec {
        detector: "scrfd".into(),
        input_size: 64,
        recogniser: "arcface".into(),
        batch: 2,
        score_min: 0.5,
        nms: 0.4,
        max_faces: 3,
        coarse,
        tile_side,
        overlap,
        regions: Vec::new(),
    }
}

fn fp32(name: &str, shape: Vec<i64>, values: &[f32]) -> OutputTensor {
    OutputTensor {
        name: name.into(),
        datatype: "FP32".into(),
        shape,
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }
}

/// A detector answer for `batch` inputs of 64: nothing scores, except one anchor of stride 8 of
/// input `fire` (`(input, anchor, score, ltrb)`).
fn answer(batch: usize, fire: Option<(usize, usize, f32, [f32; 4])>) -> Vec<OutputTensor> {
    OUTPUT_NAMES
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let stride = scrfd::FPN_STRIDES[k % 3];
            let anchors = (64 / stride) * (64 / stride) * 2;
            let d = [1, 4, 10][k / 3];
            let mut v = vec![0f32; batch * anchors * d];
            if let (Some((input, anchor, score, ltrb)), 8) = (fire, stride) {
                let at = (input * anchors + anchor) * d;
                match k / 3 {
                    0 => v[at] = score,
                    1 => v[at..at + 4].copy_from_slice(&ltrb),
                    _ => {}
                }
            }
            fp32(name, vec![batch as i64, anchors as i64, d as i64], &v)
        })
        .collect()
}

#[test]
fn the_passes_go_in_calls_of_eight_each_at_the_top_left_of_its_own_zero_filled_input() {
    // 1000 x 600 at a tile side of 192 in a 64 input: whole, coarse and 4 x 2 tiles (10 passes)
    let calls = detector_calls(&spec(32, 192, 8), 1000, 600).expect("calls");
    assert_eq!(
        calls.iter().map(|c| c.passes.len()).collect::<Vec<_>>(),
        [8, 2]
    );
    assert_eq!(calls[1].input.shape, [2, 3, 64, 64]);
    let square = 3 * 64 * 64;
    for call in &calls {
        for (i, (r, p)) in call.resamples.iter().zip(&call.passes).enumerate() {
            assert_eq!(r.dst_offset, i * square, "pass {i} starts its own input");
            assert_eq!(
                (r.roi, r.size, r.window),
                ([0, 0, 1000, 600], p.scaled, p.window)
            );
            assert_eq!(
                (r.plane, r.row_stride, r.filter),
                (64 * 64, 64, Filter::Bilinear)
            );
        }
    }
    assert_eq!(calls[0].passes[0].scaled, [64, 38], "the whole frame first");
    assert_eq!(
        calls[0].passes[1].scaled,
        [32, 19],
        "then the coarse square"
    );
    assert_eq!(
        calls[0].passes[2].scaled,
        [192, 115],
        "then tiles of the frame at 192"
    );
    let small = detector_calls(&spec(0, 192, 8), 150, 100).expect("calls");
    assert_eq!(small.len(), 1);
    assert_eq!(
        small[0].passes.len(),
        1,
        "a photo within the tile side is one pass"
    );
}

/// The reference's `fit` as it was written for a square input, the oracle of the rect form.
fn square_fit(w: i64, h: i64, side: i64) -> [i64; 2] {
    let ratio = h as f64 / w as f64;
    let side_f = side as f64;
    if ratio > 1.0 {
        [((side_f / ratio) as i64).max(1), side]
    } else {
        [side, ((side_f * ratio) as i64).max(1)]
    }
}

#[test]
fn a_square_input_through_the_rect_fit_is_the_square_fit_on_every_size() {
    for side in [32, 64, 640] {
        for w in (1..=97).chain([1000, 1920, 4032]) {
            for h in (1..=97).chain([563, 1080, 3024]) {
                assert_eq!(
                    passes::fit_rect(w, h, side, side),
                    Some(square_fit(w, h, side)),
                    "{w}x{h} in {side}"
                );
            }
        }
    }
    assert_eq!(passes::fit_rect(0, 5, 640, 384), None);
    assert_eq!(passes::fit_rect(5, 5, 640, 0), None);
}

#[test]
fn the_whole_pass_in_a_rect_input_sits_at_the_top_left_and_keeps_the_aspect() {
    let landscape = passes::whole_pass_rect(1920, 1080, 640, 384).expect("pass");
    assert_eq!(landscape.scaled, [640, 360]);
    assert_eq!(landscape.window, [0, 0, 640, 360]);
    assert_eq!(landscape.inner, [false; 4]);
    let portrait = passes::whole_pass_rect(1080, 1920, 384, 640).expect("pass");
    assert_eq!(portrait.scaled, [360, 640]);
    assert_eq!(portrait.window, [0, 0, 360, 640]);
    // an odd crop: 1001 x 563 in 640 x 384 is 640 wide and 563 * 640 / 1001 = 359.96 truncated
    let odd = passes::whole_pass_rect(1001, 563, 640, 384).expect("pass");
    assert_eq!(odd.scaled, [640, 359]);
    // the frame whose aspect is the input's fills it
    assert_eq!(
        passes::whole_pass_rect(1280, 768, 640, 384)
            .expect("pass")
            .scaled,
        [640, 384]
    );
}

/// A detector answer for one input of `net_w` x `net_h`: nothing scores, except the stride 8
/// anchor `anchor` with `score` and distances `ltrb` (in strides).
fn answer_rect(net_w: usize, net_h: usize, anchor: usize, ltrb: [f32; 4]) -> Vec<OutputTensor> {
    OUTPUT_NAMES
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let stride = scrfd::FPN_STRIDES[k % 3];
            let anchors = (net_h / stride) * (net_w / stride) * 2;
            let d = [1, 4, 10][k / 3];
            let mut v = vec![0f32; anchors * d];
            if stride == 8 {
                match k / 3 {
                    0 => v[anchor] = 0.9,
                    1 => v[anchor * 4..anchor * 4 + 4].copy_from_slice(&ltrb),
                    _ => {}
                }
            }
            fp32(name, vec![1, anchors as i64, d as i64], &v)
        })
        .collect()
}

#[test]
fn a_rect_call_is_one_top_left_pass_and_its_faces_map_back_by_the_scale_of_each_axis() {
    let spec = spec(0, 0, 0);
    // 1920 x 1080 in 640 x 384: scaled 640 x 360, one scale of 1/3 on both axes. The anchor of
    // the cell at column 10, row 5 of the stride 8 grid (80 columns) is 2 * (5 * 80 + 10).
    let call = rect_call(1920, 1080, 640, 384).expect("call");
    assert_eq!(call.input.shape, [1, 3, 384, 640]);
    assert_eq!((call.net_w, call.net_h), (640, 384));
    let r = &call.resamples[0];
    assert_eq!(
        (r.size, r.window, r.dst_offset),
        ([640, 360], [0, 0, 640, 360], 0)
    );
    assert_eq!((r.plane, r.row_stride), (640 * 384, 640));
    let out = answer_rect(640, 384, 2 * (5 * 80 + 10), [1.0, 1.0, 1.0, 1.0]);
    let faces = settle(&spec, 1920, 1080, &[call], &[out]).expect("settle");
    assert_eq!(faces.dets.boxes, [[216.0, 96.0, 264.0, 144.0]]);
    // 1080 x 1920 in 384 x 640 (48 columns): scaled 360 x 640, the same scale
    let call = rect_call(1080, 1920, 384, 640).expect("call");
    assert_eq!(call.input.shape, [1, 3, 640, 384]);
    assert_eq!(call.resamples[0].size, [360, 640]);
    let out = answer_rect(384, 640, 2 * (5 * 48 + 10), [1.0, 1.0, 1.0, 1.0]);
    let faces = settle(&spec, 1080, 1920, &[call], &[out]).expect("settle");
    assert_eq!(faces.dets.boxes, [[216.0, 96.0, 264.0, 144.0]]);
    // a grid of another size is refused (the two orientations have as many anchors, so the
    // call, which knows its input, is what tells them apart)
    let wrong = rect_call(1920, 1080, 640, 384).expect("call");
    assert!(
        settle(
            &spec,
            1920,
            1080,
            &[wrong],
            &[answer_rect(640, 640, 0, [1.0; 4])]
        )
        .is_err()
    );
    assert!(rect_call(0, 5, 640, 384).is_err());
}

#[test]
fn the_settle_reads_each_pass_from_its_batch_element_and_maps_it_to_source_pixels() {
    let spec = spec(32, 0, 0);
    let calls = detector_calls(&spec, 128, 64).expect("calls");
    assert_eq!(calls[0].passes.len(), 2);
    // input 1 is the coarse pass (the frame at 32 x 16, scale 0.25): anchor 2 sits at (8, 0)
    let fire = Some((1, 2, 0.9, [1.0, 0.0, 1.0, 1.0]));
    let faces = settle(&spec, 128, 64, &calls, &[answer(2, fire)]).expect("settle");
    assert_eq!(faces.dets.scores, [0.9]);
    assert_eq!(faces.dets.boxes, [[0.0, 0.0, 64.0, 32.0]]);
    assert_eq!(
        faces.dets.landmarks,
        [[32.0, 0.0, 32.0, 0.0, 32.0, 0.0, 32.0, 0.0, 32.0, 0.0]]
    );
    let none = settle(&spec, 128, 64, &calls, &[answer(2, None)]).expect("settle");
    assert!(none.dets.is_empty());
    assert_eq!(none.overflow, 0);
}

/// The compact answer for `batch` inputs of 64 with the same `fire` as [`answer`], the cells
/// with an anchor at or above `floor` of every image.
fn cells_answer(
    batch: usize,
    fire: Option<(usize, usize, f32, [f32; 4])>,
    floor: f32,
) -> Vec<OutputTensor> {
    let cell_count = 8 * 8 + 4 * 4 + 2 * 2;
    let images: Vec<cells::CellImage> = (0..batch)
        .map(|image| {
            let mut rows = vec![0f32; cell_count * scrfd::CELL_FLOATS];
            if let Some((input, anchor, score, ltrb)) = fire.filter(|f| f.0 == image) {
                let _ = input;
                let (at, j) = ((anchor / 2) * scrfd::CELL_FLOATS, anchor % 2);
                rows[at + j] = score;
                rows[at + 2 + 4 * j..at + 6 + 4 * j].copy_from_slice(&ltrb);
            }
            let (mut ids, mut values) = (Vec::new(), Vec::new());
            for (id, cell) in rows.chunks(scrfd::CELL_FLOATS).enumerate() {
                if cell[..2].iter().any(|s| *s >= floor) {
                    ids.push(id as u32);
                    values.extend_from_slice(cell);
                }
            }
            cells::CellImage { floor, ids, values }
        })
        .collect();
    cells::tensors(&images)
}

#[test]
fn a_compact_answer_settles_to_the_faces_of_the_grid_answer() {
    let spec = spec(32, 0, 0);
    let calls = detector_calls(&spec, 128, 64).expect("calls");
    for fire in [
        Some((1, 2, 0.9, [1.0, 0.0, 1.0, 1.0])),
        // the second anchor of its cell
        Some((1, 3, 0.7, [0.5, 0.25, 1.5, 1.0])),
        None,
    ] {
        let grid = settle(&spec, 128, 64, &calls, &[answer(2, fire)]).expect("settle");
        let compact =
            settle(&spec, 128, 64, &calls, &[cells_answer(2, fire, 0.3)]).expect("settle");
        assert_eq!(compact, grid, "{fire:?}");
        assert_eq!(compact.dets.len(), usize::from(fire.is_some()));
    }
}

#[test]
fn a_compact_answer_gathered_above_the_threshold_is_refused_not_decoded() {
    let spec = spec(0, 0, 0); // threshold 0.5
    let calls = detector_calls(&spec, 64, 64).expect("calls");
    let fire = Some((0, 2, 0.9, [1.0; 4]));
    assert!(settle(&spec, 64, 64, &calls, &[cells_answer(1, fire, 0.5)]).is_ok());
    assert!(
        settle(&spec, 64, 64, &calls, &[cells_answer(1, fire, 0.6)]).is_err(),
        "cells at the floor 0.6 may lack an anchor at 0.55"
    );
    // an image that holds every cell serves any threshold
    let mut whole = cells_answer(1, fire, 0.0);
    whole[1] =
        cells::tensors(&[cells::CellImage::whole(vec![0.0; 84 * scrfd::CELL_FLOATS])]).remove(1);
    assert!(settle(&spec, 64, 64, &calls, &[whole]).is_ok());
    // images and passes must agree
    assert!(settle(&spec, 64, 64, &calls, &[cells_answer(2, fire, 0.3)]).is_err());
}

#[test]
fn a_detector_answer_that_does_not_fit_its_calls_is_an_error_not_a_guess() {
    let spec = spec(0, 0, 0);
    let calls = detector_calls(&spec, 64, 64).expect("calls");
    assert!(
        settle(&spec, 64, 64, &calls, &[]).is_err(),
        "an answer missing"
    );
    let mut short = answer(1, None);
    short.pop();
    assert!(
        settle(&spec, 64, 64, &calls, &[short]).is_err(),
        "an output missing"
    );
    let mut bad = answer(1, None);
    bad[0] = fp32("score_8", vec![1, 3, 1], &[0.0; 3]);
    assert!(
        settle(&spec, 64, 64, &calls, &[bad]).is_err(),
        "an anchor grid of another size"
    );
}

fn faces(n: usize, overflow: usize) -> Faces {
    let mut dets = Dets::default();
    for k in 0..n {
        let x = 10.0 * k as f32;
        dets.scores.push(0.9 - 0.1 * k as f32);
        dets.boxes.push([x, 5.0, x + 8.0, 13.0]);
        let mut lmk = [0f32; 10];
        let points = [(3.0, 3.0), (6.0, 3.0), (4.5, 5.0), (3.5, 7.0), (5.5, 7.0)];
        for (j, (dx, dy)) in points.iter().enumerate() {
            lmk[2 * j] = x + dx;
            lmk[2 * j + 1] = 5.0 + dy;
        }
        dets.landmarks.push(lmk);
    }
    Faces { dets, overflow }
}

#[test]
fn the_face_tensors_have_the_wire_layout_with_the_overflow_counted() {
    let out = outputs(&faces(2, 7));
    let names: Vec<&str> = out.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        [
            "face_boxes",
            "face_scores",
            "face_landmarks",
            "face_overflow"
        ]
    );
    assert!(
        matches!(&out[0].1, Tensor::Fp32 { shape, data } if shape == &[2, 4] && data.len() == 8)
    );
    assert!(matches!(&out[2].1, Tensor::Fp32 { shape, .. } if shape == &[2, 10]));
    assert_eq!(
        out[3].1,
        Tensor::Int32 {
            shape: vec![1],
            data: vec![7]
        }
    );
    let none = outputs(&Faces::default());
    assert!(matches!(&none[0].1, Tensor::Fp32 { shape, .. } if shape == &[0, 4]));
    assert_eq!(
        none[3].1,
        Tensor::Int32 {
            shape: vec![1],
            data: vec![0]
        }
    );
}

#[test]
fn face_blur_sums_cover_each_clamped_box_and_zero_an_empty_one() {
    let mut f = faces(2, 0);
    f.dets.boxes[1] = [200.0, 5.0, 210.0, 9.0];
    let clamped = blur_rects(&f, 100, 50);
    assert_eq!(clamped, [Some([0, 5, 8, 13]), None]);
    let sums = blur_sums(&clamped, &[[11, 22]]).expect("sums");
    assert_eq!(
        sums,
        Tensor::Int64 {
            shape: vec![2, 3],
            data: vec![64, 11, 22, 0, 0, 0]
        }
    );
    assert!(blur_sums(&clamped, &[]).is_err());
    assert!(blur_sums(&clamped, &[[1, 1], [2, 2]]).is_err());
    let none = blur_sums(&[], &[]).expect("none");
    assert_eq!(
        none,
        Tensor::Int64 {
            shape: vec![0, 3],
            data: vec![]
        }
    );
}

#[test]
fn the_recogniser_calls_take_the_usable_faces_in_chunks_of_the_batch() {
    let mut f = faces(5, 0);
    f.dets.landmarks[1] = [4.0; 10];
    let plan = embed::plan(&f, 2).expect("plan");
    assert_eq!(plan.embedded, [true, false, true, true, true]);
    let shapes: Vec<[i64; 4]> = plan.chunks.iter().map(|c| c.input.shape).collect();
    assert_eq!(shapes, [[2, 3, 112, 112], [2, 3, 112, 112]]);
    assert_eq!(plan.chunks[0].warps.bytes(), 2 * 3 * 112 * 112);
    assert!(
        plan.chunks
            .iter()
            .all(|c| c.warps.taps.iter().all(|t| *t == 1)),
        "small faces"
    );
    assert!(
        embed::plan(&Faces::default(), 2)
            .expect("plan")
            .chunks
            .is_empty()
    );
    let mut bad = faces(1, 0);
    bad.dets.landmarks[0][3] = f32::NAN;
    assert!(
        embed::plan(&bad, 2).is_err(),
        "the reference's SVD refuses a NaN landmark"
    );
}

#[test]
fn a_crowd_photo_goes_to_the_recogniser_in_calls_no_larger_than_the_batch_and_loses_no_face() {
    let plan = embed::plan(&faces(40, 0), 16).expect("plan");
    let calls: Vec<i64> = plan.chunks.iter().map(|c| c.input.shape[0]).collect();
    assert_eq!(calls, [16, 16, 8]);
    assert_eq!(plan.embedded, vec![true; 40]);
    let sent: usize = plan.chunks.iter().map(|c| c.warps.taps.len()).sum();
    assert_eq!(sent, 40, "every face is in a call");
}

#[test]
fn the_vectors_are_stacked_in_call_order_and_each_row_unit_length() {
    let a = fp32("output", vec![2, 2], &[3.0, 4.0, 0.0, 0.0]);
    let b = fp32("output", vec![1, 2], &[0.0, -2.0]);
    let [vectors, flags] =
        embed::outputs(&[true, true, false, true], &[vec![a], vec![b]]).expect("outputs");
    let unit = vec![0.6, 0.8, 0.0, 0.0, 0.0, -1.0];
    assert_eq!(
        vectors.1,
        Tensor::Fp32 {
            shape: vec![3, 2],
            data: unit
        }
    );
    assert_eq!(flags.0, "face_embedded");
    let [none, _] = embed::outputs(&[], &[]).expect("outputs");
    assert_eq!(
        none.1,
        Tensor::Fp32 {
            shape: vec![0, 0],
            data: vec![]
        }
    );
    let wide = fp32("output", vec![1, 3], &[1.0, 0.0, 0.0]);
    let b = fp32("output", vec![1, 2], &[0.0, -2.0]);
    assert!(embed::outputs(&[true, true], &[vec![wide], vec![b]]).is_err());
    let mut tiny = [1e-12f32, 0.0];
    normalise(&mut tiny);
    assert_eq!(tiny, [1e-12 / 1e-10, 0.0], "the norm is floored at 1e-10");
}

#[test]
fn the_warp_launch_is_warp_intos_grid_and_argument_order() {
    let cfg = warp::launch(3, 112).expect("launch");
    assert_eq!((cfg.grid, cfg.block), ((98, 3, 1), (128, 1, 1)));
    assert!(warp::launch(0, 112).is_err());
    let w = FaceWarps {
        inv: vec![[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
        taps: vec![3],
        size: 112,
    };
    let (inv, taps) = warp::blobs(&w);
    assert_eq!(inv.len(), 24);
    assert_eq!(f32::from_le_bytes(inv[20..24].try_into().expect("4")), 6.0);
    assert_eq!(taps, 3i32.to_le_bytes());
    let args = warp::args((0x1000, 640, 480), 0x2000, 0x3000, 1, 112, 0x4000).expect("args");
    assert_eq!(
        args,
        [
            KernelArg::U64(0x1000),
            KernelArg::I32(480),
            KernelArg::I32(640),
            KernelArg::U64(0x2000),
            KernelArg::U64(0x3000),
            KernelArg::I32(1),
            KernelArg::I32(112),
            KernelArg::U64(0x4000),
            KernelArg::I64(3 * 112 * 112),
        ]
    );
}

#[test]
fn a_region_pass_fits_the_region_with_its_margin_into_the_detector_input() {
    // 32 x 24 pixels at (320, 240) of 640 x 480, grown by 0.4 a side: 57.6 x 43.2 into 64
    let p = region::region_pass(640, 480, 64, &[0.5, 0.5, 0.55, 0.55]).expect("a pass");
    assert_eq!(p.scaled, [711, 533]);
    assert_eq!(
        p.window,
        [341, 255, 64, 64],
        "230.4 x 64 / 57.6 floors below 256 in f64"
    );
    assert_eq!(p.inner, [true; 4]);
    let edge = region::region_pass(640, 480, 64, &[0.0, 0.0, 0.05, 0.05]).expect("a pass");
    assert_eq!(edge.window[..2], [0, 0], "the margin stops at the frame");
    assert_eq!(edge.inner[..2], [false, false]);
}

#[test]
fn each_region_adds_its_pass_after_the_whole_frame() {
    let mut with = spec(0, 0, 0);
    with.regions = vec![[0.5, 0.5, 0.55, 0.55], [0.1, 0.1, 0.2, 0.3]];
    let calls = detector_calls(&with, 640, 480).expect("calls");
    let passes: Vec<DetPass> = calls.iter().flat_map(|c| c.passes.clone()).collect();
    assert_eq!(passes.len(), 3);
    assert_eq!(passes[0].scaled, [64, 48], "the whole frame first");
    assert_eq!(
        passes[1],
        region::region_pass(640, 480, 64, &with.regions[0]).expect("a pass")
    );
}

#[test]
fn every_region_ends_the_faces_with_its_template_face_at_score_zero() {
    let mut with = spec(0, 0, 0);
    with.regions = vec![[0.5, 0.25, 0.75, 0.75]];
    let calls = detector_calls(&with, 128, 64).expect("calls");
    let fire = Some((0, 2, 0.9, [1.0, 0.0, 1.0, 1.0]));
    let faces = settle(&with, 128, 64, &calls, &[answer(2, fire)]).expect("settle");
    assert_eq!(
        faces.dets.scores,
        [0.9, 0.0],
        "the detection, then the region's face"
    );
    assert_eq!(faces.dets.boxes[1], [64.0, 16.0, 96.0, 48.0]);
    let points = faces.dets.landmarks[1];
    let [tx, ty] = region::TEMPLATE[2];
    assert_eq!((points[4], points[5]), (64.0 + tx * 32.0, 16.0 + ty * 32.0));
    let none = settle(&with, 128, 64, &calls, &[answer(2, None)]).expect("settle");
    assert_eq!(
        none.dets.len(),
        1,
        "a region the detector finds nothing in keeps its face"
    );
    assert_eq!(none.overflow, 0);
}
