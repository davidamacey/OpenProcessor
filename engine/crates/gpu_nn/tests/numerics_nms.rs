//! Rung 2 of the parity ladder on the host for the axis-aligned NMS of the YOLO11 heads (K10, plan
//! section 7): each kernel's arithmetic as written (the host references instantiated with `f32`) against
//! its f64 oracle (the same bodies with `f64`), judged by the kernel's row of
//! `engine/kernels/tolerances.toml`, then the hand-computed behaviour of Ultralytics' `NMSModel` (score
//! floor, tie order, greedy against Fast-NMS, zero padding) and defects the kernel could plausibly
//! carry, which must miss their limit by at least [`gpu_parity::PLANTED_MARGIN`].
//! `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing.

#[expect(
    dead_code,
    reason = "the FP16 helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{cmp32, measuring, passes, tolerance, values, wide32};
use gpu_nn::reference::nms::{boxes, overlap, rows, select};
use gpu_nn::reference::yolo::Ranked;
use gpu_nn::shape::{AnchorLevels, Scaling, Suppress, SuppressParams};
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

const ANCHORS: usize = 84;
const BATCH: usize = 2;
const NC: usize = 3;
const INPUT: (usize, usize) = (64, 64);

fn levels() -> AnchorLevels {
    AnchorLevels {
        count: 3,
        widths: [8, 4, 2, 0],
        offsets: [0, 64, 80, 0],
        strides: [8.0, 16.0, 32.0, 0.0],
    }
}

/// A 128 x 128 input with a P6 level: maps of 16, 8, 4 and 2 cells a side, 340 anchors.
const P6_ANCHORS: usize = 340;

fn levels_p6() -> AnchorLevels {
    AnchorLevels {
        count: 4,
        widths: [16, 8, 4, 2],
        offsets: [0, 256, 320, 336],
        strides: [8.0, 16.0, 32.0, 64.0],
    }
}

/// Boxes `[x1, y1, x2, y2]` in input pixels grouped in a dozen clusters of near-duplicates (a jitter of a
/// pixel), so the suppression has real work to do, with three classes and scores up to 0.9.
struct Crowd {
    boxes: Vec<f32>,
    best: Vec<f32>,
    class: Vec<u32>,
}

fn crowd(seed: u32) -> Crowd {
    let n = BATCH * ANCHORS;
    let centre = values(24, seed, 8.0, 46.0);
    let side = values(12, seed + 1, 8.0, 20.0);
    let pick = values(n, seed + 2, 0.0, 11.999);
    let jitter = values(n * 4, seed + 3, -1.0, 1.0);
    let mut boxes = Vec::with_capacity(n * 4);
    for i in 0..n {
        let c = pick[i] as usize;
        let (cx, cy, half) = (centre[2 * c], centre[2 * c + 1], side[c] / 2.0);
        boxes.extend([
            cx - half + jitter[4 * i],
            cy - half + jitter[4 * i + 1],
            cx + half + jitter[4 * i + 2],
            cy + half + jitter[4 * i + 3],
        ]);
    }
    let best = values(n, seed + 4, 0.0, 0.9);
    let class = values(n, seed + 5, 0.0, 2.999)
        .iter()
        .map(|v| *v as u32)
        .collect();
    Crowd { boxes, best, class }
}

const RULE: Suppress = Suppress {
    conf: 0.25,
    iou: 0.7,
    agnostic: true,
};

fn scaling() -> Scaling {
    Scaling::of(NC, INPUT)
}

/// The kept ranks as `(anchor, score)` pairs, flattened for the judge.
fn flat(ranked: &[Ranked]) -> Vec<f32> {
    ranked
        .iter()
        .flatten()
        .flat_map(|(a, s)| [*a as f32, *s])
        .collect()
}

/// Every image suppressed by `rule`, keeping up to `k` rows.
fn every_image(rule: &Suppress, k: usize) -> Vec<SuppressParams> {
    vec![
        SuppressParams {
            rule: *rule,
            max_det: k as u32,
        };
        BATCH
    ]
}

fn run32(c: &Crowd, k: usize, rule: &Suppress) -> Vec<Ranked> {
    select(
        (&c.boxes, &c.best, &c.class),
        (BATCH, ANCHORS, k),
        &every_image(rule, k),
        scaling(),
    )
}

fn run64(c: &Crowd, k: usize, rule: &Suppress) -> Vec<Ranked> {
    select(
        (&wide32(&c.boxes), &wide32(&c.best), &c.class),
        (BATCH, ANCHORS, k),
        &every_image(rule, k),
        scaling(),
    )
}

#[test]
fn the_box_decode_as_written_passes_and_one_stride_for_every_level_is_caught() {
    let dist = values(BATCH * ANCHORS * 4, 601, 0.2, 6.0);
    let want: Vec<f32> = boxes(&wide32(&dist), (BATCH, ANCHORS), &levels())
        .iter()
        .map(|v| *v as f32)
        .collect();
    let got = boxes(&dist, (BATCH, ANCHORS), &levels());
    passes("yolo_boxes_f32", "2 x 84 anchors", &cmp32(&got, &want));
    let flat_strides = AnchorLevels {
        strides: [8.0, 8.0, 8.0, 0.0],
        ..levels()
    };
    caught(
        "yolo_boxes_f32",
        "one stride for every level",
        &cmp32(&boxes(&dist, (BATCH, ANCHORS), &flat_strides), &want),
    );
    // The first anchor of the first level: the cell centre (0.5, 0.5) minus and plus the distances.
    let d = [1.0f32, 2.0, 3.0, 4.0];
    let one = boxes(&d, (1, 1), &levels());
    assert_eq!(
        one,
        [
            (0.5 - 1.0) * 8.0,
            (0.5 - 2.0) * 8.0,
            (0.5 + 3.0) * 8.0,
            (0.5 + 4.0) * 8.0
        ]
    );
}

#[test]
fn the_box_decode_reads_a_fourth_level_at_stride_64_and_a_decode_of_three_is_caught() {
    let dist = values(BATCH * P6_ANCHORS * 4, 603, 0.2, 6.0);
    let want: Vec<f32> = boxes(&wide32(&dist), (BATCH, P6_ANCHORS), &levels_p6())
        .iter()
        .map(|v| *v as f32)
        .collect();
    let got = boxes(&dist, (BATCH, P6_ANCHORS), &levels_p6());
    passes(
        "yolo_boxes_f32",
        "2 x 340 anchors, four levels",
        &cmp32(&got, &want),
    );
    // The P6 level read as more of P5 (the three-level decode the kernel had): its 4 anchors land on the
    // wrong cells and stride, which the judge catches.
    let three = AnchorLevels {
        count: 3,
        ..levels_p6()
    };
    caught(
        "yolo_boxes_f32",
        "the P6 level read as P5",
        &cmp32(&boxes(&dist, (BATCH, P6_ANCHORS), &three), &want),
    );
    // Anchor 336 is the first P6 cell (0.5, 0.5), 339 the last (1.5, 1.5), at stride 64.
    let d: Vec<f32> = (0..P6_ANCHORS * 4).map(|i| (i % 4) as f32).collect();
    let rows = boxes(&d, (1, P6_ANCHORS), &levels_p6());
    assert_eq!(
        rows[336 * 4..336 * 4 + 4],
        [0.5 * 64.0, -0.5 * 64.0, 2.5 * 64.0, 3.5 * 64.0]
    );
    assert_eq!(
        rows[339 * 4..339 * 4 + 4],
        [1.5 * 64.0, 0.5 * 64.0, 3.5 * 64.0, 4.5 * 64.0]
    );
    // Anchor 335 is still the last P5 cell (3, 3), at stride 32.
    assert_eq!(
        rows[335 * 4..335 * 4 + 4],
        [3.5 * 32.0, 2.5 * 32.0, 5.5 * 32.0, 6.5 * 32.0]
    );
}

#[test]
fn the_suppression_as_written_keeps_what_the_oracle_keeps_and_planted_defects_are_caught() {
    let c = crowd(611);
    for (rule, case) in [
        (RULE, "class-agnostic"),
        (
            Suppress {
                agnostic: false,
                ..RULE
            },
            "class-wise",
        ),
    ] {
        let got = run32(&c, ANCHORS, &rule);
        let want = run64(&c, ANCHORS, &rule);
        assert_eq!(got, want, "{case}: the keep sets");
        let kept = got[0].iter().filter(|(_, s)| *s > 0.0).count();
        let candidates = c.best[..ANCHORS].iter().filter(|v| **v > 0.25).count();
        assert!(
            kept > 5 && kept < candidates,
            "{case}: {kept} of {candidates} kept: the case must suppress something and keep something"
        );
        passes("yolo_nms_f32", case, &cmp32(&flat(&got), &flat(&want)));
    }
    let want = flat(&run64(&c, ANCHORS, &RULE));
    for (rule, defect) in [
        (Suppress { iou: 0.95, ..RULE }, "IoU threshold 0.95"),
        (Suppress { iou: 0.4, ..RULE }, "IoU threshold 0.4"),
        (Suppress { conf: 0.1, ..RULE }, "score floor 0.1"),
    ] {
        caught(
            "yolo_nms_f32",
            defect,
            &cmp32(&flat(&run32(&c, ANCHORS, &rule)), &want),
        );
    }
    // The class offset: class-wise keeps the twin of another class that class-agnostic drops.
    let wise = Suppress {
        agnostic: false,
        ..RULE
    };
    let want_wise = flat(&run64(&c, ANCHORS, &wise));
    caught(
        "yolo_nms_f32",
        "class offset omitted",
        &cmp32(&flat(&run32(&c, ANCHORS, &RULE)), &want_wise),
    );
}

#[test]
fn the_rows_copy_the_kept_boxes_exactly_and_pad_with_zero_rows() {
    let c = crowd(621);
    let k = 40;
    let e = 5;
    let extra = values(BATCH * ANCHORS * e, 622, -1.0, 1.0);
    let sel = run32(&c, k, &RULE);
    let out = rows((&c.boxes, &c.class, &extra), (ANCHORS, e), &sel);
    assert_eq!(out.len(), BATCH * k * (6 + e));
    for (n, ranks) in sel.iter().enumerate() {
        for (r, (anchor, score)) in ranks.iter().enumerate() {
            let row = &out[(n * k + r) * (6 + e)..(n * k + r + 1) * (6 + e)];
            if *score > 0.0 {
                let at = n * ANCHORS + *anchor as usize;
                assert_eq!(
                    row[..4],
                    c.boxes[at * 4..at * 4 + 4],
                    "the box as the head made it"
                );
                assert_eq!(row[4..6], [*score, c.class[at] as f32]);
                assert_eq!(row[6..], extra[at * e..(at + 1) * e]);
            } else {
                assert!(
                    row.iter().all(|v| *v == 0.0),
                    "a rank without a survivor is a zero row"
                );
            }
        }
    }
    assert!(
        out.chunks(6 + e).any(|r| r[4] > 0.0) && out.chunks(6 + e).any(|r| r[4] == 0.0),
        "the case has survivors and padding"
    );
}

/// One image of `n` boxes with the given scores, class 0 (or `class`), agnostic, scaling of one class over one pixel.
fn kept(boxes: &[[f32; 4]], best: &[f32], rule: &Suppress, k: usize) -> Vec<(u32, f32)> {
    let flat_boxes: Vec<f32> = boxes.iter().flatten().copied().collect();
    select(
        (&flat_boxes, best, &vec![0; best.len()]),
        (1, best.len(), k),
        &[SuppressParams {
            rule: *rule,
            max_det: k as u32,
        }],
        Scaling::of(1, (1, 1)),
    )
    .remove(0)
}

#[test]
fn equal_scores_go_to_the_lower_anchor_and_the_floor_is_strict() {
    let twin = [0.0, 0.0, 10.0, 10.0];
    let at = |ranks: &[(u32, f32)]| ranks.iter().map(|(a, _)| *a).collect::<Vec<_>>();
    // Two identical boxes, one score: the first survives, the second is its duplicate.
    assert_eq!(at(&kept(&[twin, twin], &[0.6, 0.6], &RULE, 2))[0], 0);
    assert_eq!(
        kept(&[twin, twin], &[0.6, 0.6], &RULE, 2),
        [(0, 0.6), (0, 0.0)]
    );
    // The higher score ranks first whatever its anchor.
    assert_eq!(
        kept(&[twin, twin], &[0.5, 0.6], &RULE, 2),
        [(1, 0.6), (0, 0.0)]
    );
    // Three tied scores, the last two overlapping the first: the lowest anchor leads, then disjoint ones.
    let far = [20.0, 20.0, 30.0, 30.0];
    assert_eq!(
        kept(&[far, twin, twin], &[0.5, 0.5, 0.5], &RULE, 3),
        [(0, 0.5), (1, 0.5), (0, 0.0)]
    );
    // The score floor is strict: exactly 0.25 is no candidate, the next float above it is.
    let floor = RULE.conf;
    assert_eq!(kept(&[twin], &[floor], &RULE, 1), [(0, 0.0)]);
    assert_eq!(
        kept(&[twin], &[floor.next_up()], &RULE, 1),
        [(0, floor.next_up())]
    );
    assert_eq!(
        kept(&[twin], &[f32::NAN], &RULE, 1),
        [(0, 0.0)],
        "a NaN score is no candidate"
    );
}

#[test]
fn it_is_greedy_nms_not_fast_nms_and_an_overlap_at_the_threshold_keeps_the_box() {
    // A overlaps B and B overlaps C but A does not overlap C. Greedy NMS drops B and keeps C (the only
    // box that dropped C, B, is itself gone); Fast-NMS would drop both.
    let a = [0.0, 0.0, 10.0, 10.0];
    let b = [4.0, 0.0, 14.0, 10.0];
    let c = [8.0, 0.0, 18.0, 10.0];
    let rule = Suppress { iou: 0.4, ..RULE };
    assert!(overlap(&a, &b) > 0.4 && overlap(&b, &c) > 0.4 && overlap(&a, &c) < 0.4);
    assert_eq!(
        kept(&[a, b, c], &[0.9, 0.8, 0.7], &rule, 3),
        [(0, 0.9), (2, 0.7), (0, 0.0)]
    );
    // `ovr > thresh` suppresses, so an overlap equal to the threshold keeps the box.
    let half = [5.0, 0.0, 15.0, 10.0]; // intersection 50, union 150: one third
    let third = overlap(&a, &half);
    let at_threshold = Suppress { iou: third, ..RULE };
    assert_eq!(
        kept(&[a, half], &[0.9, 0.8], &at_threshold, 2),
        [(0, 0.9), (1, 0.8)]
    );
    // Two boxes without any area overlap as NaN, which suppresses nothing.
    let point: [f32; 4] = [3.0, 3.0, 3.0, 3.0];
    assert!(overlap(&point, &point).is_nan());
    assert_eq!(
        kept(&[point, point], &[0.9, 0.8], &RULE, 2),
        [(0, 0.9), (1, 0.8)]
    );
}

#[test]
fn only_the_first_k_survivors_are_kept_and_the_class_offset_separates_classes() {
    // Five disjoint boxes, best first by anchor: k = 3 keeps the first three.
    let boxes_: Vec<[f32; 4]> = (0..5)
        .map(|i| [i as f32 * 20.0, 0.0, i as f32 * 20.0 + 10.0, 10.0])
        .collect();
    let scores = [0.9, 0.8, 0.7, 0.6, 0.5];
    assert_eq!(
        kept(&boxes_, &scores, &RULE, 3),
        [(0, 0.9), (1, 0.8), (2, 0.7)]
    );
    // Two classes' twin boxes: class-agnostic drops the second, class-wise keeps it (offset
    // `class * multiplier` in the scaled space; two classes make the multiplier 0.5).
    let twin = [0.0, 0.0, 10.0, 10.0];
    let flat_boxes: Vec<f32> = [twin, twin].iter().flatten().copied().collect();
    let run = |rule: &Suppress| {
        select(
            (&flat_boxes[..], &[0.6, 0.5][..], &[0, 1][..]),
            (1, 2, 2),
            &[SuppressParams {
                rule: *rule,
                max_det: 2,
            }],
            Scaling::of(2, (10, 10)),
        )
        .remove(0)
    };
    assert_eq!(run(&RULE), [(0, 0.6), (0, 0.0)]);
    assert_eq!(
        run(&Suppress {
            agnostic: false,
            ..RULE
        }),
        [(0, 0.6), (1, 0.5)]
    );
}

#[test]
fn the_scaling_is_the_nms_models_multiplier_and_longer_side() {
    let s = Scaling::of(80, (480, 640));
    assert_eq!(s.size, 640.0);
    assert_eq!(s.multiplier, (1.0f64 / 80.0) as f32);
    // No class, as `max(len(names), 1)`.
    assert_eq!(Scaling::of(0, (64, 64)).multiplier, 1.0);
}

#[test]
fn per_image_settings_as_written_keep_what_the_oracle_keeps_and_a_limit_ignored_is_caught() {
    let c = crowd(631);
    let mixed = [
        SuppressParams {
            rule: Suppress {
                agnostic: false,
                ..RULE
            },
            max_det: 40,
        },
        SuppressParams {
            rule: Suppress { iou: 0.4, ..RULE },
            max_det: 7,
        },
    ];
    let k = 40;
    let got = select(
        (&c.boxes, &c.best, &c.class),
        (BATCH, ANCHORS, k),
        &mixed,
        scaling(),
    );
    let want = select(
        (&wide32(&c.boxes), &wide32(&c.best), &c.class),
        (BATCH, ANCHORS, k),
        &mixed,
        scaling(),
    );
    assert_eq!(got, want, "the keep sets");
    passes(
        "yolo_nms_f32",
        "a different rule and limit per image",
        &cmp32(&flat(&got), &flat(&want)),
    );
    let kept = |n: usize| got[n].iter().filter(|(_, s)| *s > 0.0).count();
    assert_eq!(kept(1), 7, "the second image stops at its max_det");
    assert!(kept(0) > 7, "the first keeps more: {}", kept(0));
    // The limit read as the answer's row count (the kernel ignoring `max_det`).
    let unlimited = [
        mixed[0],
        SuppressParams {
            max_det: k as u32,
            ..mixed[1]
        },
    ];
    caught(
        "yolo_nms_f32",
        "max_det ignored",
        &cmp32(
            &flat(&select(
                (&c.boxes, &c.best, &c.class),
                (BATCH, ANCHORS, k),
                &unlimited,
                scaling(),
            )),
            &flat(&want),
        ),
    );
}
