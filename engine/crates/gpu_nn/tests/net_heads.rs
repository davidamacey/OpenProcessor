//! The steps of the classification tail and the oriented-box head (card P4.1) on the host runner,
//! on arena offsets: each step equals the composition of the host references the kernels are
//! judged by (so a wrong buffer, view or arena offset shows), the validation refuses what does not
//! fit, and the device lowering names the launchers and refuses what cuBLASLt and the norm
//! launchers cannot take.

use gpu_nn::net::cuda::{LowerError, Op, launches};
use gpu_nn::net::heads::{Dfl, GlobalPool, ObbDecode, ObbNms, ObbNmsBuffers, Softmax};
use gpu_nn::net::host::{Arena, Feed, run_with};
use gpu_nn::net::vit::Linear;
use gpu_nn::net::{
    BufferDesc, BufferId, Decode, DecodeBuffers, Program, ProgramError, ProgramInput, RowForm,
    Step, View, WeightDesc, WeightId,
};
use gpu_nn::reference::obb::{decode, rows_nms, rows_topk, suppress};
use gpu_nn::reference::select::topk;
use gpu_nn::reference::yolo::dfl;
use gpu_nn::shape::{AngleForm, Layout, Levels, MapShape, Suppress};

fn view(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

fn buffers(shapes: &[(usize, usize)]) -> Vec<BufferDesc> {
    shapes
        .iter()
        .map(|(rows, c)| BufferDesc { rows: *rows, c: *c })
        .collect()
}

/// Every buffer one after another, 256-byte aligned.
fn arena_of(program: &Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..program.buffers.len())
        .map(|i| {
            let here = at;
            at += program
                .buffer_bytes(BufferId(i as u32), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

fn values(len: usize, seed: u32, low: f32, high: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            low + (high - low) * (state as f32 / u32::MAX as f32)
        })
        .collect()
}

const BATCH: usize = 2;

// ------------------------------------------------------------------------------ classification

/// A 4x4 map of 8 channels, pooled, a linear layer to 8 logits (the last three are padding: zero
/// weights and a minus-infinity bias, as the lowering pads a class count that is not a multiple of
/// four for cuBLASLt's 16-byte alignment), and the softmax.
fn classify(logit_c: usize) -> Program {
    Program {
        buffers: buffers(&[(16, 8), (1, 8), (1, logit_c), (1, logit_c)]),
        weights: vec![WeightDesc { len: logit_c * 8 }, WeightDesc { len: logit_c }],
        steps: vec![
            Step::GlobalPool(GlobalPool {
                src: view(0, 8),
                dst: view(1, 8),
                in_hw: (4, 4),
            }),
            Step::Linear(Linear {
                src: view(1, 8),
                dst: view(2, logit_c),
                residual: None,
                weight: WeightId(0),
                bias: WeightId(1),
                rows: 1,
            }),
            Step::Softmax(Softmax {
                src: view(2, logit_c),
                dst: view(3, logit_c),
                rows: 1,
            }),
        ],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(3),
    }
}

#[test]
fn the_classification_tail_is_pool_linear_softmax_and_a_padded_class_gets_zero() {
    let program = classify(8);
    let arena = arena_of(&program, BATCH);
    let map = values(BATCH * 16 * 8, 11, -2.0, 2.0);
    let mut weight = values(8 * 8, 12, -0.5, 0.5);
    weight[5 * 8..].fill(0.0);
    let mut bias = values(8, 13, -1.0, 1.0);
    bias[5..].fill(f32::NEG_INFINITY);
    let got = run_with(
        &program,
        &[weight.clone(), bias.clone()],
        &arena,
        BATCH,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: &map,
        }],
    )
    .expect("a run");
    assert_eq!(got.len(), BATCH * 8);
    for n in 0..BATCH {
        let pooled: Vec<f64> = (0..8)
            .map(|c| {
                (0..16)
                    .map(|p| f64::from(map[(n * 16 + p) * 8 + c]))
                    .sum::<f64>()
                    / 16.0
            })
            .collect();
        let logits: Vec<f64> = (0..8)
            .map(|j| {
                (0..8)
                    .map(|i| pooled[i] * f64::from(weight[j * 8 + i]))
                    .sum::<f64>()
                    + f64::from(bias[j])
            })
            .collect();
        let top = logits[..5].iter().copied().fold(f64::MIN, f64::max);
        let total: f64 = logits[..5].iter().map(|l| (l - top).exp()).sum();
        for (j, l) in logits.iter().enumerate().take(5) {
            let want = (l - top).exp() / total;
            assert!(
                (f64::from(got[n * 8 + j]) - want).abs() < 1e-6,
                "image {n} class {j}"
            );
        }
        assert!(got[n * 8 + 5..(n + 1) * 8].iter().all(|p| *p == 0.0));
    }
}

#[test]
fn the_classification_steps_are_validated() {
    let mut program = classify(8);
    assert_eq!(program.validate(), Ok(()));
    let Step::GlobalPool(pool) = &mut program.steps[0] else {
        panic!("a pool");
    };
    pool.dst = view(1, 4);
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
    let mut program = classify(8);
    let Step::GlobalPool(pool) = &mut program.steps[0] else {
        panic!("a pool");
    };
    pool.in_hw = (5, 5);
    assert!(matches!(
        program.validate(),
        Err(ProgramError::ViewOutside {
            step: 0,
            what: "rows",
            ..
        })
    ));
    let mut program = classify(8);
    let Step::Softmax(softmax) = &mut program.steps[2] else {
        panic!("a softmax");
    };
    softmax.dst = view(3, 4);
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 2, .. })
    ));
}

#[test]
fn the_device_lowering_of_the_classification_tail_names_its_launchers() {
    let program = classify(8);
    let plan = launches(&program, &arena_of(&program, 2), 2).expect("lowers");
    let names: Vec<Vec<&str>> = plan
        .ops
        .iter()
        .map(|op| op.entries().iter().map(|(_, e)| *e).collect())
        .collect();
    assert_eq!(
        names,
        [vec!["yolo_avgpool_f32"], vec![], vec!["norm_softmax_f32"]]
    );
    assert!(plan.ops[1].needs_linear() && !plan.ops[1].needs_transformer());
    assert!(!plan.ops[0].needs_linear() && !plan.ops[0].needs_obb());
    let Op::AvgPool(p) = plan.ops[0] else {
        panic!("a pool op")
    };
    assert_eq!(p.dst.layout, Layout { pix: 8, img: 8 });
    // Five classes: the logits' image stride is 20 bytes, which cuBLASLt cannot take.
    let program = classify(5);
    assert!(matches!(
        launches(&program, &arena_of(&program, 2), 2),
        Err(LowerError::Unsupported { step: 1, .. })
    ));
}

// --------------------------------------------------------------------------------- the DFL step

#[test]
fn the_dfl_step_equals_the_reference() {
    let (pixels, reg_max) = (84, 16);
    let program = Program {
        buffers: buffers(&[(pixels, 4 * reg_max), (pixels, 4)]),
        weights: vec![],
        steps: vec![Step::Dfl(Dfl {
            src: view(0, 4 * reg_max),
            dst: view(1, 4),
            pixels,
            reg_max,
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(1),
    };
    let src = values(BATCH * pixels * 64, 21, -4.0, 4.0);
    let got = run_with(
        &program,
        &[],
        &arena_of(&program, BATCH),
        BATCH,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: &src,
        }],
    )
    .expect("a run");
    let shape = MapShape {
        batch: BATCH,
        h: pixels,
        w: 1,
        c: 64,
    };
    assert_eq!(
        got,
        dfl(&shape, &src, Layout::dense(pixels, 1, 64), reg_max)
    );
    let plan = launches(&program, &arena_of(&program, BATCH), BATCH).expect("lowers");
    assert_eq!(
        plan.ops[0].entries(),
        [(gpu_nn::kernels::NnKernels::Yolo, "yolo_dfl_f32")]
    );
}

// ------------------------------------------------------------------------------- oriented boxes

const ANCHORS: usize = 84;
const NC: usize = 3;

fn levels() -> Levels {
    Levels {
        widths: [8, 4, 2],
        offsets: [0, 64, 80],
        strides: [8.0, 16.0, 32.0],
    }
}

fn crowd(seed: u32) -> (Vec<f32>, Vec<f32>) {
    let n = BATCH * ANCHORS;
    let xy = values(n * 2, seed, 0.0, 14.0);
    let wh = values(n * 2, seed + 1, 4.0, 20.0);
    let theta = values(n, seed + 2, -0.8, 2.4);
    let mut boxes = Vec::with_capacity(n * 5);
    for i in 0..n {
        boxes.extend([xy[2 * i], xy[2 * i + 1], wh[2 * i], wh[2 * i + 1], theta[i]]);
    }
    (boxes, values(n * NC, seed + 3, 0.0, 0.9))
}

fn rule() -> Suppress {
    Suppress {
        conf: 0.25,
        iou: 0.7,
        agnostic: false,
    }
}

fn obb_nms_program(scratch: usize) -> Program {
    Program {
        buffers: buffers(&[
            (ANCHORS, NC),
            (ANCHORS, 5),
            (ANCHORS, 1),
            (ANCHORS, 1),
            (ANCHORS, 1),
            (2 * ANCHORS, 1),
            (scratch, 1),
            (ANCHORS, 7),
        ]),
        weights: vec![],
        steps: vec![Step::ObbNms(ObbNms {
            cls: BufferId(0),
            boxes: BufferId(1),
            nc: NC,
            anchors: ANCHORS,
            k: ANCHORS,
            rule: rule(),
            buffers: ObbNmsBuffers {
                best: BufferId(2),
                best_index: BufferId(3),
                masked: BufferId(4),
                sel: BufferId(5),
                scratch: BufferId(6),
                rows: BufferId(7),
            },
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(7),
    }
}

#[test]
fn the_rotated_suppression_step_equals_the_composition_of_its_references() {
    let program = obb_nms_program(4096);
    let (boxes, cls) = crowd(31);
    let got = run_with(
        &program,
        &[],
        &arena_of(&program, BATCH),
        BATCH,
        &[],
        &[
            Feed {
                buffer: BufferId(0),
                data: &cls,
            },
            Feed {
                buffer: BufferId(1),
                data: &boxes,
            },
        ],
    )
    .expect("a run");
    let best_of = topk(&cls, NC, 1);
    let best: Vec<f32> = best_of.iter().map(|(_, v)| *v).collect();
    let class: Vec<u32> = best_of.iter().map(|(i, _)| *i).collect();
    let masked = suppress((&boxes, &best, &class), (BATCH, ANCHORS), &rule());
    let sel: Vec<Vec<(u32, f32)>> = masked
        .chunks(ANCHORS)
        .map(|image| topk(image, ANCHORS, ANCHORS))
        .collect();
    let want = rows_nms((&boxes, &class), ANCHORS, &sel);
    assert_eq!(got, want);
    let kept = got.chunks(7).filter(|r| r[4] > 0.0).count();
    assert!(
        kept > 4 && kept < got.len() / 7,
        "{kept} survivors: some, and padding too"
    );
    // The survivors come best first.
    for image in got.chunks(ANCHORS * 7) {
        let scores: Vec<f32> = image.chunks(7).map(|r| r[4]).filter(|s| *s > 0.0).collect();
        assert!(scores.windows(2).all(|w| w[0] >= w[1]));
    }
}

#[test]
fn the_suppression_step_is_validated_and_lowered_with_its_scratch() {
    let mut program = obb_nms_program(4096);
    assert_eq!(program.validate(), Ok(()));
    let Step::ObbNms(n) = &mut program.steps[0] else {
        panic!("a suppression");
    };
    n.rule.iou = 1.5;
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
    let mut program = obb_nms_program(4096);
    program.buffers[7] = BufferDesc {
        rows: ANCHORS,
        c: 6,
    };
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
    let program = obb_nms_program(4096);
    let plan = launches(&program, &arena_of(&program, BATCH), BATCH).expect("lowers");
    assert!(plan.ops[0].needs_obb());
    let entries: Vec<&str> = plan.ops[0].entries().iter().map(|(_, e)| *e).collect();
    assert_eq!(
        entries,
        [
            "norm_argmax_small_f32",
            "obb_suppress_f32",
            "norm_topk_select",
            "obb_rows_nms_f32"
        ]
    );
    // One word too few for the top-k's keys.
    let tight = obb_nms_program(1);
    assert!(
        matches!(launches(&tight, &arena_of(&tight, BATCH), BATCH), Err(LowerError::Plan(m)) if m.contains("scratch"))
    );
}

#[test]
fn the_oriented_decode_step_equals_the_reference_in_both_angle_forms() {
    for form in [AngleForm::SigmoidShifted, AngleForm::Raw] {
        let program = Program {
            buffers: buffers(&[(ANCHORS, 4), (ANCHORS, 1), (ANCHORS, 5)]),
            weights: vec![],
            steps: vec![Step::ObbDecode(ObbDecode {
                dist: BufferId(0),
                angle: BufferId(1),
                out: BufferId(2),
                anchors: ANCHORS,
                levels: levels(),
                form,
            })],
            input: ProgramInput::Planes { hw: (0, 0) },
            output: BufferId(2),
        };
        let dist = values(BATCH * ANCHORS * 4, 41, 0.2, 6.0);
        let angle = values(BATCH * ANCHORS, 42, -3.0, 3.0);
        let got = run_with(
            &program,
            &[],
            &arena_of(&program, BATCH),
            BATCH,
            &[],
            &[
                Feed {
                    buffer: BufferId(0),
                    data: &dist,
                },
                Feed {
                    buffer: BufferId(1),
                    data: &angle,
                },
            ],
        )
        .expect("a run");
        assert_eq!(
            got,
            decode((&dist, &angle), (BATCH, ANCHORS), &levels(), form)
        );
    }
}

/// The one-to-one oriented head's decode step with `k` rows.
fn oriented_program(k: usize) -> Program {
    Program {
        buffers: buffers(&[
            (ANCHORS, NC),
            (ANCHORS, 5),
            (ANCHORS, 1),
            (2 * k, 1),
            (k * NC, 1),
            (2 * k, 1),
            (k, 7),
            (4096, 1),
            (ANCHORS, 1),
        ]),
        weights: vec![],
        steps: vec![Step::Decode(Decode {
            cls: BufferId(0),
            boxes: BufferId(1),
            nc: NC,
            anchors: ANCHORS,
            k,
            levels: levels(),
            buffers: DecodeBuffers {
                best: BufferId(2),
                best_index: BufferId(8),
                sel1: BufferId(3),
                cand: BufferId(4),
                sel2: BufferId(5),
                rows: BufferId(6),
                scratch: BufferId(7),
            },
            form: RowForm::Oriented,
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(6),
    }
}

/// The rows of `program` on the host runner for `cls` and `boxes`.
fn run_oriented(program: &Program, boxes: &[f32], cls: &[f32]) -> Vec<f32> {
    run_with(
        program,
        &[],
        &arena_of(program, BATCH),
        BATCH,
        &[],
        &[
            Feed {
                buffer: BufferId(0),
                data: cls,
            },
            Feed {
                buffer: BufferId(1),
                data: boxes,
            },
        ],
    )
    .expect("a run")
}

#[test]
fn the_oriented_rows_of_the_one_to_one_head_equal_the_reference() {
    let k = 20;
    let program = oriented_program(k);
    let (boxes, cls) = crowd(51);
    let got = run_oriented(&program, &boxes, &cls);
    let first: Vec<Vec<(u32, f32)>> = cls
        .chunks(ANCHORS * NC)
        .map(|image| {
            let best: Vec<f32> = topk(image, NC, 1).iter().map(|(_, v)| *v).collect();
            topk(&best, ANCHORS, k)
        })
        .collect();
    let second: Vec<Vec<(u32, f32)>> = first
        .iter()
        .enumerate()
        .map(|(n, ranked)| {
            let cand: Vec<f32> = ranked
                .iter()
                .flat_map(|(a, _)| {
                    let base = (n * ANCHORS + *a as usize) * NC;
                    cls[base..base + NC].to_vec()
                })
                .collect();
            topk(&cand, k * NC, k)
        })
        .collect();
    assert_eq!(got, rows_topk(&boxes, (ANCHORS, NC), (&first, &second)));
    // Rows of seven: a program whose rows buffer has six channels is refused.
    let mut wrong = program.clone();
    wrong.buffers[6] = BufferDesc { rows: k, c: 6 };
    assert!(matches!(
        wrong.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
    let plan = launches(&program, &arena_of(&program, BATCH), BATCH).expect("lowers");
    assert!(plan.ops[0].needs_obb());
    assert_eq!(
        plan.ops[0].entries().last().map(|e| e.1),
        Some("obb_rows_topk_f32")
    );
}

#[test]
fn an_image_with_no_class_score_to_select_answers_zero_rows_and_leaves_the_other_alone() {
    // What an FP16 pass that overflowed leaves: NaN scores. A NaN is never selected, so image 0's
    // first selection holds only the `(u32::MAX, -inf)` pad; its rows are zero, the second image's
    // are those of the same run without the NaN.
    let k = 20;
    let program = oriented_program(k);
    let (boxes, mut cls) = crowd(51);
    let clean = run_oriented(&program, &boxes, &cls);
    cls[..ANCHORS * NC].fill(f32::NAN);
    let got = run_oriented(&program, &boxes, &cls);
    let image = k * 7;
    assert!(
        got[..image].iter().all(|v| *v == 0.0),
        "the image with nothing to select is zero rows"
    );
    assert_eq!(got[image..], clean[image..], "the other image is untouched");
}

#[test]
fn an_image_with_fewer_class_scores_than_rows_pads_the_missing_ranks_with_zero_rows() {
    // Only three anchors score (nine candidates for twenty rows): the other ranks are not selectable
    // and are zero rows.
    let k = 20;
    let program = oriented_program(k);
    let (boxes, mut cls) = crowd(51);
    let live: Vec<f32> = cls[..3 * NC].to_vec();
    cls[..ANCHORS * NC].fill(f32::NAN);
    cls[..3 * NC].copy_from_slice(&live);
    let got = run_oriented(&program, &boxes, &cls);
    let rows = &got[..k * 7];
    let kept = rows.chunks(7).filter(|r| r[4] > 0.0).count();
    assert_eq!(
        kept,
        3 * NC,
        "every class of each live anchor is a candidate"
    );
    assert!(
        rows.chunks(7)
            .skip(kept)
            .all(|r| r.iter().all(|v| *v == 0.0)),
        "the ranks past the last selectable score are zero rows"
    );
}
