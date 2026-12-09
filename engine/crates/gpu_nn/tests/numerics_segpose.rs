//! Rung 2 of the parity ladder on the host for the segmentation and pose kernels of the `yolo` area (card
//! P4.1, K11; plan section 7): each kernel's arithmetic as written (the host references instantiated with
//! `f32`) against its f64 oracle (the same bodies with `f64`), judged by the kernel's row of
//! `engine/kernels/tolerances.toml`, and then with a defect the kernel could plausibly carry, which must miss
//! its limit by at least [`gpu_parity::PLANTED_MARGIN`]. `OP_NUMERICS_MEASURE=1` prints every figure and
//! judges nothing.

#[expect(
    dead_code,
    reason = "the FP16 helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{cmp32, measuring, passes, round32, tolerance, values, wide32};
use gpu_nn::reference::segpose::{convt2, keypoints, mask_logits, masks, rows_extra, unpack};
use gpu_nn::reference::yolo::Ranked;
use gpu_nn::shape::{KeypointForm, Layout, Levels, MapShape};
use gpu_parity::{Agreement, PLANTED_MARGIN};

fn caught(kernel: &str, defect: &str, agreement: &Agreement) {
    if measuring() {
        eprintln!("{kernel}, planted {defect}: {agreement:?}");
        return;
    }
    let ratio = tolerance(kernel)
        .check_planted(agreement, defect, PLANTED_MARGIN)
        .unwrap_or_else(|error| panic!("{kernel}: {error}; {agreement:?}"));
    eprintln!("{kernel}, planted {defect}: {ratio:.1} times the limit");
}

#[test]
fn a_transposed_convolution_writes_each_taps_matrix_into_its_own_output_pixel() {
    // One input pixel of two channels: output pixel (a, b) is bias + weight[tap][o] . x.
    let shape = MapShape {
        batch: 1,
        h: 1,
        w: 1,
        c: 2,
    };
    let weight: Vec<f32> = (0..4 * 3 * 2).map(|v| v as f32).collect(); // [tap][o = 3][wc = 2]
    let out = convt2(
        &shape,
        &[10.0f32, 1.0],
        Layout::dense(1, 1, 2),
        (&weight, &[0.5, 0.25, 0.125]),
        (3, 2),
    );
    let at = |tap: usize, o: usize| {
        10.0 * weight[(tap * 3 + o) * 2] + weight[(tap * 3 + o) * 2 + 1] + [0.5, 0.25, 0.125][o]
    };
    let want: Vec<f32> = (0..4)
        .flat_map(|tap| (0..3).map(move |o| (tap, o)))
        .map(|(tap, o)| at(tap, o))
        .collect();
    assert_eq!(out, want);
}

#[test]
fn the_transposed_convolution_as_written_passes_and_planted_defects_are_caught() {
    let (batch, h, w, c) = (2, 5, 6, 24);
    let shape = MapShape { batch, h, w, c };
    let src = values(batch * h * w * c, 601, -2.0, 2.0);
    let weight = values(4 * c * c, 602, -0.4, 0.4);
    let bias = values(c, 603, -0.5, 0.5);
    let layout = Layout::dense(h, w, c);
    let want = round32(
        convt2(
            &shape,
            &wide32(&src),
            layout,
            (&wide32(&weight), &wide32(&bias)),
            (c, c),
        )
        .into_iter(),
    );
    let got = convt2(&shape, &src, layout, (&weight, &bias), (c, c));
    passes("yolo_convt2_f32", "2 x 5 x 6 x 24", &cmp32(&got, &want));
    let mut swapped = weight.clone();
    for o in 0..c {
        for ch in 0..c {
            swapped.swap((c + o) * c + ch, (2 * c + o) * c + ch);
        }
    }
    caught(
        "yolo_convt2_f32",
        "taps (0, 1) and (1, 0) exchanged",
        &cmp32(
            &convt2(&shape, &src, layout, (&swapped, &bias), (c, c)),
            &want,
        ),
    );
    let no_bias = vec![0.0f32; c];
    caught(
        "yolo_convt2_f32",
        "the bias left out",
        &cmp32(
            &convt2(&shape, &src, layout, (&weight, &no_bias), (c, c)),
            &want,
        ),
    );
}

fn levels() -> Levels {
    // 8 x 8, 4 x 4 and 2 x 2 maps at strides 8, 16 and 32.
    Levels {
        widths: [8, 4, 2],
        offsets: [0, 64, 80],
        strides: [8.0, 16.0, 32.0],
    }
}

const ANCHORS: usize = 84;

#[test]
fn the_keypoint_decode_as_written_passes_in_both_forms_and_planted_defects_are_caught() {
    for (dims, nk) in [(3, 15), (2, 8)] {
        let raw = values(2 * ANCHORS * nk, 611, -3.0, 3.0);
        for (form, case) in [
            (KeypointForm::Scaled, "scaled (YOLO11)"),
            (KeypointForm::Plain, "plain (YOLO26)"),
        ] {
            let want = round32(
                keypoints(&wide32(&raw), (2, ANCHORS, nk), (dims, form), &levels()).into_iter(),
            );
            let got = keypoints(&raw, (2, ANCHORS, nk), (dims, form), &levels());
            passes(
                "yolo_kpts_f32",
                &format!("{case}, {dims} values"),
                &cmp32(&got, &want),
            );
            let other = match form {
                KeypointForm::Scaled => KeypointForm::Plain,
                KeypointForm::Plain => KeypointForm::Scaled,
            };
            caught(
                "yolo_kpts_f32",
                "the other family's decode",
                &cmp32(
                    &keypoints(&raw, (2, ANCHORS, nk), (dims, other), &levels()),
                    &want,
                ),
            );
            let flat = Levels {
                strides: [8.0, 8.0, 8.0],
                ..levels()
            };
            caught(
                "yolo_kpts_f32",
                "one stride for every level",
                &cmp32(
                    &keypoints(&raw, (2, ANCHORS, nk), (dims, form), &flat),
                    &want,
                ),
            );
        }
    }
    // Visibility is a probability, not a pixel.
    let raw = values(ANCHORS * 6, 612, -4.0, 4.0);
    let out = keypoints(&raw, (1, ANCHORS, 6), (3, KeypointForm::Plain), &levels());
    assert!(out.chunks(3).all(|k| (0.0..=1.0).contains(&k[2])));
}

/// The two selections of a one-to-one head over `k` ranks: anchor `perm[r]` first, then candidate
/// `r * nc + r % nc` of them.
fn selections(batch: usize, nc: usize, k: usize) -> (Vec<Ranked>, Vec<Ranked>) {
    let first = (0..batch)
        .map(|n| {
            (0..k)
                .map(|r| (((r * 7 + n * 3) % ANCHORS) as u32, 0.5))
                .collect()
        })
        .collect();
    let second = (0..batch)
        .map(|_| {
            (0..k)
                .map(|r| ((r * nc + r % nc) as u32, 0.5 - r as f32 / 100.0))
                .collect()
        })
        .collect();
    (first, second)
}

#[test]
fn the_rows_carry_the_extras_of_their_own_anchor_exactly() {
    let (batch, nc, k, e) = (2, 3, 12, 5);
    let rows6 = values(batch * k * 6, 621, 0.0, 9.0);
    let extra = values(batch * ANCHORS * e, 622, -3.0, 3.0);
    let (first, second) = selections(batch, nc, k);
    let got = rows_extra((&rows6, &extra), (ANCHORS, nc, k, e), (&first, &second));
    let mut want = Vec::new();
    for n in 0..batch {
        for r in 0..k {
            want.extend_from_slice(&rows6[(n * k + r) * 6..(n * k + r) * 6 + 6]);
            let anchor = first[n][r].0 as usize; // candidate r * nc + r % nc is rank r's
            want.extend_from_slice(&extra[(n * ANCHORS + anchor) * e..][..e]);
        }
    }
    passes("yolo_rows_extra_f32", "2 x 12 rows", &cmp32(&got, &want));
    // An anchor taken from the candidate index instead of its rank's anchor is a different row.
    let (_, wrong_second) = selections(batch, nc, k);
    let swapped: Vec<Ranked> = wrong_second
        .iter()
        .map(|s| s.iter().map(|(c, v)| (*c / 2, *v)).collect())
        .collect();
    let wrong = rows_extra((&rows6, &extra), (ANCHORS, nc, k, e), (&first, &swapped));
    caught(
        "yolo_rows_extra_f32",
        "the rank's anchor taken from the wrong candidate",
        &cmp32(&wrong, &want),
    );
}

const NM: usize = 6;
const K: usize = 3;
const PROTO: (usize, usize) = (8, 8);
const OUT: (usize, usize) = (32, 32);
const STRIDE: usize = 6 + NM;

/// Protos `[2][64][NM]` and rows `[2][K][STRIDE]` (box, score, class, coefficients); one row of the second
/// image has a score of zero, the padding of a fixed-size output.
fn mask_inputs(seed: u32) -> (Vec<f32>, Vec<f32>) {
    let protos = values(2 * PROTO.0 * PROTO.1 * NM, seed, -1.5, 1.5);
    let mut rows = Vec::new();
    for i in 0..2 * K {
        let xy = values(2, seed + 10 + i as u32, 0.0, 12.0);
        let wh = values(2, seed + 40 + i as u32, 18.0, 30.0);
        rows.extend([xy[0], xy[1], xy[0] + wh[0], xy[1] + wh[1], 0.9, 0.0]);
        rows.extend(values(NM, seed + 70 + i as u32, -1.0, 1.0));
    }
    rows[(2 * K - 1) * STRIDE + 4] = 0.0;
    (protos, rows)
}

fn mask_bytes(words: &[u32]) -> Vec<f32> {
    words
        .chunks(OUT.0 * OUT.1 / 4)
        .flat_map(|mask| unpack(mask, OUT.0 * OUT.1))
        .map(f32::from)
        .collect()
}

#[test]
fn the_mask_logits_as_written_pass_and_a_dropped_prototype_is_caught() {
    let (protos, rows) = mask_inputs(631);
    let layout = Layout::dense(PROTO.0, PROTO.1, NM);
    let dims = (2, K, PROTO.0 * PROTO.1, NM);
    let want = round32(
        mask_logits((&wide32(&protos), layout), (&wide32(&rows), STRIDE), dims).into_iter(),
    );
    let got = mask_logits((&protos, layout), (&rows, STRIDE), dims);
    passes(
        "yolo_mask_logits_f32",
        "2 x 3 masks of 64 texels",
        &cmp32(&got, &want),
    );
    let short = mask_logits((&protos, layout), (&rows, STRIDE), (2, K, 64, NM - 1));
    caught(
        "yolo_mask_logits_f32",
        "the last prototype left out",
        &cmp32(&short, &want),
    );
}

#[test]
fn the_masks_as_written_agree_with_the_oracle_and_planted_defects_are_caught() {
    let (protos, rows) = mask_inputs(641);
    let layout = Layout::dense(PROTO.0, PROTO.1, NM);
    let dims = (2, K, PROTO.0 * PROTO.1, NM);
    let logits = mask_logits((&protos, layout), (&rows, STRIDE), dims);
    let assemble = |logits: &[f32], rows: &[f32], proto_hw| {
        mask_bytes(&masks(logits, (rows, STRIDE), (2, K), (proto_hw, OUT)))
    };
    let want_words = masks(
        &wide32(&logits),
        (&wide32(&rows), STRIDE),
        (2, K),
        (PROTO, OUT),
    );
    let want = mask_bytes(&want_words);
    let got = assemble(&logits, &rows, PROTO);
    let set = got.iter().filter(|v| **v > 0.0).count();
    assert!(
        set > 400 && set < got.len() / 2,
        "{set} of {} pixels set: masks with something to crop",
        got.len()
    );
    passes(
        "yolo_masks_f32",
        "2 x 3 masks of 32 x 32 from 8 x 8",
        &cmp32(&got, &want),
    );
    // The padded row has no mask at all.
    let padded = &got[(2 * K - 1) * OUT.0 * OUT.1..];
    assert!(padded.iter().all(|v| *v == 0.0));

    let everywhere: Vec<f32> = rows
        .chunks(STRIDE)
        .flat_map(|r| {
            [0.0, 0.0, 100.0, 100.0]
                .into_iter()
                .chain(r[4..].iter().copied())
        })
        .collect();
    caught(
        "yolo_masks_f32",
        "no crop to the box",
        &cmp32(&assemble(&logits, &everywhere, PROTO), &want),
    );
    let shifted: Vec<f32> = logits.iter().map(|v| v - 0.4).collect();
    caught(
        "yolo_masks_f32",
        "a threshold of 0.4 instead of 0",
        &cmp32(&assemble(&shifted, &rows, PROTO), &want),
    );
    // Nearest-neighbour resize: repeat every logit 4 x 4, then no resize at all.
    let nearest: Vec<f32> = logits
        .chunks(PROTO.0 * PROTO.1)
        .flat_map(|map| {
            (0..OUT.0).flat_map(move |y| (0..OUT.1).map(move |x| map[(y / 4) * PROTO.1 + x / 4]))
        })
        .collect();
    caught(
        "yolo_masks_f32",
        "nearest instead of bilinear resize",
        &cmp32(&assemble(&nearest, &rows, OUT), &want),
    );
    let inclusive: Vec<f32> = rows
        .chunks(STRIDE)
        .flat_map(|r| {
            [r[0] - 1.0, r[1] - 1.0, r[2] + 1.0, r[3] + 1.0]
                .into_iter()
                .chain(r[4..].iter().copied())
        })
        .collect();
    caught(
        "yolo_masks_f32",
        "a box one pixel too wide on every side",
        &cmp32(&assemble(&logits, &inclusive, PROTO), &want),
    );
}

#[test]
fn a_constant_positive_map_is_the_box_and_the_crop_edges_are_half_open() {
    let rows = [16.0f32, 8.0, 40.0, 24.0, 0.9, 0.0];
    let logits = vec![1.0f32; 64];
    let words = masks(&logits, (&rows, 6), (1, 1), ((8, 8), (32, 64)));
    let bytes = unpack(&words, 32 * 64);
    for y in 0..32 {
        for x in 0..64 {
            let inside = (16..40).contains(&x) && (8..24).contains(&y);
            assert_eq!(bytes[y * 64 + x], u8::from(inside), "pixel ({x}, {y})");
        }
    }
}
