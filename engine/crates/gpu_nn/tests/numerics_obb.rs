//! Rung 2 of the parity ladder on the host for the oriented-box head and the global average pool
//! (plan section 7): each kernel's arithmetic as written (the host references instantiated with `f32`)
//! against its f64 oracle (the same bodies with `f64`), judged by the kernel's row of
//! `engine/kernels/tolerances.toml`, and then with a defect the kernel could plausibly carry, which
//! must miss its limit by at least [`gpu_parity::PLANTED_MARGIN`]. `OP_NUMERICS_MEASURE=1` prints
//! every figure and judges nothing.

#[expect(
    dead_code,
    reason = "the FP16 helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{cmp32, measuring, passes, round32, tolerance, values, wide32};
use gpu_nn::reference::obb::{decode, rows_nms, rows_topk, suppress};
use gpu_nn::reference::select::topk;
use gpu_nn::reference::yolo::avgpool;
use gpu_nn::shape::{AngleForm, Layout, Levels, MapShape, Suppress};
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
fn the_global_average_pool_as_written_passes_and_a_wrong_divisor_is_caught() {
    let shape = MapShape {
        batch: 2,
        h: 20,
        w: 20,
        c: 40,
    };
    let src = values(2 * 400 * 40, 501, -3.0, 3.0);
    let layout = Layout::dense(20, 20, 40);
    let want = round32(avgpool(&shape, &wide32(&src), layout).into_iter());
    let got = avgpool(&shape, &src, layout);
    passes("yolo_avgpool_f32", "2 x 20 x 20 x 40", &cmp32(&got, &want));
    let off_by_one: Vec<f32> = got.iter().map(|v| v * 400.0 / 399.0).collect();
    caught(
        "yolo_avgpool_f32",
        "divided by pixels - 1",
        &cmp32(&off_by_one, &want),
    );
    let missing_pixel: Vec<f32> = {
        let shorter = MapShape { h: 19, ..shape };
        avgpool(&shorter, &src, layout)
    };
    caught(
        "yolo_avgpool_f32",
        "the last row of pixels left out",
        &cmp32(&missing_pixel, &want),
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

fn decode_inputs(seed: u32) -> (Vec<f32>, Vec<f32>) {
    (
        values(2 * ANCHORS * 4, seed, 0.2, 6.0),
        values(2 * ANCHORS, seed + 1, -3.0, 3.0),
    )
}

#[test]
fn the_decode_as_written_passes_in_both_angle_forms_and_planted_defects_are_caught() {
    let (dist, angle) = decode_inputs(511);
    for (form, case) in [
        (AngleForm::SigmoidShifted, "sigmoid shifted (YOLO11)"),
        (AngleForm::Raw, "raw (YOLO26)"),
    ] {
        let want = round32(
            decode(
                (&wide32(&dist), &wide32(&angle)),
                (2, ANCHORS),
                &levels(),
                form,
            )
            .into_iter(),
        );
        let got = decode((&dist, &angle), (2, ANCHORS), &levels(), form);
        passes("obb_decode_f32", case, &cmp32(&got, &want));
        let other = match form {
            AngleForm::SigmoidShifted => AngleForm::Raw,
            AngleForm::Raw => AngleForm::SigmoidShifted,
        };
        let wrong = decode((&dist, &angle), (2, ANCHORS), &levels(), other);
        caught(
            "obb_decode_f32",
            "the other family's angle form",
            &cmp32(&wrong, &want),
        );
    }
    let want = round32(
        decode(
            (&wide32(&dist), &wide32(&angle)),
            (2, ANCHORS),
            &levels(),
            AngleForm::Raw,
        )
        .into_iter(),
    );
    let flat = Levels {
        strides: [8.0, 8.0, 8.0],
        ..levels()
    };
    caught(
        "obb_decode_f32",
        "one stride for every level",
        &cmp32(
            &decode((&dist, &angle), (2, ANCHORS), &flat, AngleForm::Raw),
            &want,
        ),
    );
    // The rotation with the angle's sign flipped.
    let flipped: Vec<f32> = angle.iter().map(|a| -a).collect();
    caught(
        "obb_decode_f32",
        "rotation by minus the angle",
        &cmp32(
            &decode((&dist, &flipped), (2, ANCHORS), &levels(), AngleForm::Raw),
            &want,
        ),
    );
}

/// Crowded boxes of three classes so suppression has work to do.
struct Crowd {
    boxes: Vec<f32>,
    best: Vec<f32>,
    class: Vec<u32>,
}

fn crowd(seed: u32) -> Crowd {
    let n = 2 * ANCHORS;
    let xy = values(n * 2, seed, 0.0, 14.0);
    let wh = values(n * 2, seed + 1, 4.0, 20.0);
    let theta = values(n, seed + 2, -0.8, 2.4);
    let mut boxes = Vec::with_capacity(n * 5);
    for i in 0..n {
        boxes.extend([xy[2 * i], xy[2 * i + 1], wh[2 * i], wh[2 * i + 1], theta[i]]);
    }
    let best = values(n, seed + 3, 0.0, 0.9);
    let class = values(n, seed + 4, 0.0, 2.999)
        .iter()
        .map(|v| *v as u32)
        .collect();
    Crowd { boxes, best, class }
}

const RULE: Suppress = Suppress {
    conf: 0.25,
    iou: 0.7,
    agnostic: false,
};

#[test]
fn the_suppression_as_written_keeps_what_the_oracle_keeps_and_planted_defects_are_caught() {
    let c = crowd(521);
    for (rule, case) in [
        (RULE, "class-aware"),
        (
            Suppress {
                agnostic: true,
                ..RULE
            },
            "agnostic",
        ),
    ] {
        let want = round32(
            suppress(
                (&wide32(&c.boxes), &wide32(&c.best), &c.class),
                (2, ANCHORS),
                &rule,
            )
            .into_iter(),
        );
        let got = suppress((&c.boxes, &c.best, &c.class), (2, ANCHORS), &rule);
        let kept = got.iter().filter(|v| **v > 0.0).count();
        let candidates = c.best.iter().filter(|v| **v > 0.25).count();
        assert!(
            kept > 5 && kept < candidates,
            "{case}: {kept} of {candidates} kept: the case must suppress something and keep something"
        );
        passes("obb_suppress_f32", case, &cmp32(&got, &want));
    }
    let want = round32(
        suppress(
            (&wide32(&c.boxes), &wide32(&c.best), &c.class),
            (2, ANCHORS),
            &RULE,
        )
        .into_iter(),
    );
    let agnostic = suppress(
        (&c.boxes, &c.best, &c.class),
        (2, ANCHORS),
        &Suppress {
            agnostic: true,
            ..RULE
        },
    );
    caught(
        "obb_suppress_f32",
        "class offset omitted",
        &cmp32(&agnostic, &want),
    );
    let loose = suppress(
        (&c.boxes, &c.best, &c.class),
        (2, ANCHORS),
        &Suppress { iou: 0.95, ..RULE },
    );
    caught(
        "obb_suppress_f32",
        "IoU threshold 0.95",
        &cmp32(&loose, &want),
    );
    let low = suppress(
        (&c.boxes, &c.best, &c.class),
        (2, ANCHORS),
        &Suppress { conf: 0.1, ..RULE },
    );
    caught("obb_suppress_f32", "score floor 0.1", &cmp32(&low, &want));
}

#[test]
fn the_row_writers_copy_the_selected_boxes_exactly() {
    let c = crowd(531);
    let masked = suppress((&c.boxes, &c.best, &c.class), (2, ANCHORS), &RULE);
    let k = ANCHORS;
    let sel: Vec<Vec<(u32, f32)>> = masked
        .chunks(ANCHORS)
        .map(|image| topk(image, ANCHORS, k))
        .collect();
    let rows = rows_nms((&c.boxes, &c.class), ANCHORS, &sel);
    assert_eq!(rows.len(), 2 * k * 7);
    for (n, ranks) in sel.iter().enumerate() {
        for (r, (anchor, score)) in ranks.iter().enumerate() {
            let row = &rows[(n * k + r) * 7..(n * k + r + 1) * 7];
            if *score > 0.0 {
                let at = n * ANCHORS + *anchor as usize;
                assert_eq!(row[..4], c.boxes[at * 5..at * 5 + 4]);
                assert_eq!(row[4..], [*score, c.class[at] as f32, c.boxes[at * 5 + 4]]);
            } else {
                assert_eq!(row, [0.0; 7], "a rank without a survivor is a zero row");
            }
        }
    }
    assert!(
        rows.chunks(7).any(|r| r[4] > 0.0) && rows.chunks(7).any(|r| r[4] == 0.0),
        "the case has survivors and padding"
    );
    // The one-to-one head: the best 4 anchors, then the best 4 of their 3 class scores each.
    let (nc, k2) = (3, 4);
    let scores = values(2 * ANCHORS * nc, 541, 0.0, 1.0);
    let first: Vec<Vec<(u32, f32)>> = scores
        .chunks(ANCHORS * nc)
        .map(|image| {
            let per_anchor: Vec<f32> = topk(image, nc, 1).iter().map(|(_, v)| *v).collect();
            topk(&per_anchor, ANCHORS, k2)
        })
        .collect();
    let second: Vec<Vec<(u32, f32)>> = first
        .iter()
        .enumerate()
        .map(|(n, ranked)| {
            let cand: Vec<f32> = ranked
                .iter()
                .flat_map(|(a, _)| {
                    let base = (n * ANCHORS + *a as usize) * nc;
                    scores[base..base + nc].to_vec()
                })
                .collect();
            topk(&cand, k2 * nc, k2)
        })
        .collect();
    let rows = rows_topk(&c.boxes, (ANCHORS, nc), (&first, &second));
    assert_eq!(rows.len(), 2 * k2 * 7);
    for (n, picks) in second.iter().enumerate() {
        for (r, (candidate, score)) in picks.iter().enumerate() {
            let anchor = first[n][*candidate as usize / nc].0 as usize;
            let at = n * ANCHORS + anchor;
            let row = &rows[(n * k2 + r) * 7..(n * k2 + r + 1) * 7];
            assert_eq!(row[..4], c.boxes[at * 5..at * 5 + 4]);
            assert_eq!(
                row[4..],
                [
                    *score,
                    (*candidate as usize % nc) as f32,
                    c.boxes[at * 5 + 4]
                ]
            );
        }
    }
}

/// Boxes `[x, y, w, h, angle]` of one image as the suppression takes them, scores `best`, class 0.
fn survivors(boxes: &[[f32; 5]], best: &[f32], rule: &Suppress) -> Vec<f32> {
    let flat: Vec<f32> = boxes.iter().flatten().copied().collect();
    suppress((&flat, best, &vec![0; best.len()]), (1, best.len()), rule)
}

#[test]
fn equal_scores_go_to_the_lower_anchor_and_an_earlier_box_drops_a_later_one_even_if_it_was_dropped()
{
    let rule = Suppress {
        agnostic: true,
        ..RULE
    };
    // Two identical boxes with one score: the first survives, the second is its duplicate.
    let twin = [10.0, 10.0, 12.0, 4.0, 0.3];
    let kept = survivors(&[twin, twin], &[0.6, 0.6], &rule);
    assert_eq!(
        kept,
        [0.6, 0.0],
        "ties keep the lower anchor (torch.argsort is unspecified)"
    );
    let kept = survivors(&[twin, twin], &[0.5, 0.6], &rule);
    assert_eq!(
        kept,
        [0.0, 0.6],
        "the higher score ranks first whatever its anchor"
    );
    // Fast-NMS, not greedy NMS: A overlaps B and B overlaps C, A does not overlap C. Greedy NMS
    // keeps C (its only overlapper, B, was dropped); Fast-NMS drops it as well.
    let a = [10.0, 10.0, 10.0, 4.0, 0.0];
    let b = [14.0, 10.0, 10.0, 4.0, 0.0];
    let c = [18.0, 10.0, 10.0, 4.0, 0.0];
    let kept = survivors(&[a, b, c], &[0.9, 0.8, 0.7], &Suppress { iou: 0.4, ..rule });
    assert_eq!(kept, [0.9, 0.0, 0.0]);
    // A box with the class offset is a different box: class-aware keeps the twin of another class.
    let flat: Vec<f32> = [twin, twin].iter().flatten().copied().collect();
    let aware = suppress((&flat, &[0.6, 0.5], &[0, 1]), (1, 2), &RULE);
    assert_eq!(aware, [0.6, 0.5]);
}
