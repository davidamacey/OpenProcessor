//! The axis-aligned NMS steps (card P4.1, K10) on the host runner, on arena offsets: each step equals the
//! composition of the host references the kernels are judged by (so a wrong buffer, view or arena offset
//! shows), the validation refuses what does not fit, and the device lowering names the launchers.

use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::host::{Arena, Feed, HostError, run_suppressed, run_with};
use gpu_nn::net::nms::{BoxDecode, Nms, NmsBuffers};
use gpu_nn::net::{BufferDesc, BufferId, Program, ProgramError, ProgramInput, Step, View};
use gpu_nn::reference::nms::{boxes, rows, select};
use gpu_nn::reference::select::topk;
use gpu_nn::shape::{AnchorLevels, Scaling, Suppress, SuppressParams};

const BATCH: usize = 2;
const ANCHORS: usize = 84;
const NC: usize = 3;
const E: usize = 4;
const INPUT: (usize, usize) = (64, 64);

fn levels() -> AnchorLevels {
    AnchorLevels {
        count: 3,
        widths: [8, 4, 2, 0],
        offsets: [0, 64, 80, 0],
        strides: [8.0, 16.0, 32.0, 0.0],
    }
}

fn rule() -> Suppress {
    Suppress {
        conf: 0.25,
        iou: 0.7,
        agnostic: false,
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
            let unit = f64::from(state) / f64::from(u32::MAX);
            (f64::from(low) + unit * f64::from(high - low)) as f32
        })
        .collect()
}

/// 0 distances, 1 boxes, 2 class probabilities, 3 best, 4 best class, 5 work, 6 selection, 7 extras,
/// 8 the answer.
fn program(extra: bool) -> Program {
    let e = if extra { E } else { 0 };
    let id = BufferId;
    Program {
        buffers: buffers(&[
            (ANCHORS, 4),
            (ANCHORS, 4),
            (ANCHORS, NC),
            (ANCHORS, 1),
            (ANCHORS, 1),
            (ANCHORS, 1),
            (2 * ANCHORS, 1),
            (ANCHORS, E),
            (ANCHORS, 6 + e + 3),
        ]),
        weights: vec![],
        steps: vec![
            Step::BoxDecode(BoxDecode {
                dist: id(0),
                out: id(1),
                anchors: ANCHORS,
                levels: levels(),
            }),
            Step::Nms(Nms {
                cls: id(2),
                boxes: id(1),
                extra: extra.then_some(id(7)),
                nc: NC,
                anchors: ANCHORS,
                k: ANCHORS,
                e,
                rule: rule(),
                scaling: Scaling::of(NC, INPUT),
                buffers: NmsBuffers {
                    best: id(3),
                    best_index: id(4),
                    work: id(5),
                    sel: id(6),
                },
                out: View {
                    buf: id(8),
                    c_off: 0,
                    c: 6 + e,
                    row_off: 0,
                },
            }),
        ],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: id(8),
    }
}

/// Distances that make boxes of a dozen clusters of near-duplicates, and scores up to 0.9.
fn inputs(seed: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = BATCH * ANCHORS;
    // Every anchor of a level drawn from a few distance classes, so neighbouring cells overlap heavily.
    let base = values(12 * 4, seed, 1.5, 4.0);
    let pick = values(n, seed + 1, 0.0, 11.999);
    let mut dist = Vec::with_capacity(n * 4);
    for p in pick {
        dist.extend_from_slice(&base[p as usize * 4..p as usize * 4 + 4]);
    }
    (
        dist,
        values(n * NC, seed + 2, 0.0, 0.9),
        values(n * E, seed + 3, -1.0, 1.0),
    )
}

/// The program with only step `at`: a feed must be live from the first step.
fn only(program: &Program, at: usize) -> Program {
    Program {
        steps: vec![program.steps[at]],
        ..program.clone()
    }
}

/// Runs the box decode alone over `dist` and the suppression alone over the references' boxes.
fn run(
    program: &Program,
    batch: usize,
    (dist, cls, extra): &(Vec<f32>, Vec<f32>, Vec<f32>),
) -> Vec<f32> {
    let run_one = |p: &Program, feeds: &[Feed<'_>]| {
        run_with(p, &[], &arena_of(p, batch), batch, &[], feeds).expect("a run")
    };
    let decoded = {
        let p = only(program, 0);
        let out = run_one(
            &Program {
                output: BufferId(1),
                ..p
            },
            &[Feed {
                buffer: BufferId(0),
                data: dist,
            }],
        );
        let expected = boxes(dist, (batch, ANCHORS), &levels());
        assert_eq!(out, expected, "the box decode step");
        out
    };
    let mut feeds = vec![
        Feed {
            buffer: BufferId(1),
            data: &decoded,
        },
        Feed {
            buffer: BufferId(2),
            data: cls,
        },
    ];
    if matches!(program.steps[1], Step::Nms(Nms { extra: Some(_), .. })) {
        feeds.push(Feed {
            buffer: BufferId(7),
            data: extra,
        });
    }
    run_one(&only(program, 1), &feeds)
}

#[test]
fn the_nms_steps_equal_the_composition_of_their_references() {
    for with_extra in [true, false] {
        let program = program(with_extra);
        let e = if with_extra { E } else { 0 };
        let data = inputs(701);
        let got = run(&program, BATCH, &data);
        let (dist, cls, extra) = &data;
        let decoded = boxes(dist, (BATCH, ANCHORS), &levels());
        let best_of = topk(cls, NC, 1);
        let best: Vec<f32> = best_of.iter().map(|(_, v)| *v).collect();
        let class: Vec<u32> = best_of.iter().map(|(i, _)| *i).collect();
        let sel = select(
            (&decoded, &best, &class),
            (BATCH, ANCHORS, ANCHORS),
            &[SuppressParams {
                rule: rule(),
                max_det: ANCHORS as u32,
            }; BATCH],
            Scaling::of(NC, INPUT),
        );
        let extras = if with_extra { extra.clone() } else { vec![] };
        let want = rows((&decoded, &class, &extras), (ANCHORS, e), &sel);
        let width = 6 + e + 3;
        assert_eq!(got.len(), BATCH * ANCHORS * width);
        for (r, row) in got.chunks(width).enumerate() {
            assert_eq!(
                row[..6 + e],
                want[r * (6 + e)..(r + 1) * (6 + e)],
                "row {r}"
            );
            assert!(
                row[6 + e..].iter().all(|v| *v == 0.0),
                "the columns past the row are left alone"
            );
        }
        let kept = want.chunks(6 + e).filter(|r| r[4] > 0.0).count();
        assert!(
            kept > 4 && kept < BATCH * ANCHORS,
            "{kept} survivors: some, and padding too"
        );
        // Best first within each image.
        for image in got.chunks(ANCHORS * width) {
            let scores: Vec<f32> = image
                .chunks(width)
                .map(|r| r[4])
                .filter(|s| *s > 0.0)
                .collect();
            assert!(scores.windows(2).all(|w| w[0] >= w[1]));
        }
    }
}

/// A box decode over a 128 x 128 input with a P6 level (stride 64): 340 anchors in four levels.
fn p6_decode() -> (Program, AnchorLevels) {
    let levels = AnchorLevels {
        count: 4,
        widths: [16, 8, 4, 2],
        offsets: [0, 256, 320, 336],
        strides: [8.0, 16.0, 32.0, 64.0],
    };
    let program = Program {
        buffers: buffers(&[(340, 4), (340, 4)]),
        weights: vec![],
        steps: vec![Step::BoxDecode(BoxDecode {
            dist: BufferId(0),
            out: BufferId(1),
            anchors: 340,
            levels,
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(1),
    };
    (program, levels)
}

#[test]
fn the_box_decode_step_runs_a_p6_level_and_refuses_levels_that_do_not_fit() {
    let (program, levels) = p6_decode();
    assert_eq!(program.validate(), Ok(()));
    let dist = values(BATCH * 340 * 4, 721, 0.2, 6.0);
    let feeds = [Feed {
        buffer: BufferId(0),
        data: &dist,
    }];
    let got = run_with(
        &program,
        &[],
        &arena_of(&program, BATCH),
        BATCH,
        &[],
        &feeds,
    )
    .expect("a run");
    assert_eq!(got, boxes(&dist, (BATCH, 340), &levels));
    // The fourth level's cells are at stride 64: anchor 339 is cell (1, 1) of the last map.
    let at = 339 * 4;
    assert_eq!(got[at], (1.5 - dist[at]) * 64.0);
    for bad in [
        |l: &mut AnchorLevels| l.offsets[3] = 340,
        |l: &mut AnchorLevels| l.count = 5,
        |l: &mut AnchorLevels| l.count = 0,
    ] {
        let (mut p, _) = p6_decode();
        let Step::BoxDecode(d) = &mut p.steps[0] else {
            panic!("a decode");
        };
        bad(&mut d.levels);
        assert!(matches!(
            p.validate(),
            Err(ProgramError::Geometry { step: 0, .. })
        ));
    }
}

#[test]
fn an_image_gives_the_same_rows_alone_or_in_a_batch() {
    let program = program(true);
    let (dist, cls, extra) = inputs(711);
    let together = run(&program, BATCH, &(dist.clone(), cls.clone(), extra.clone()));
    let single = run(
        &program,
        1,
        &(
            dist[..ANCHORS * 4].to_vec(),
            cls[..ANCHORS * NC].to_vec(),
            extra[..ANCHORS * E].to_vec(),
        ),
    );
    let width = 6 + E + 3;
    assert_eq!(together[..ANCHORS * width], single[..]);
}

#[test]
fn the_steps_are_validated() {
    assert_eq!(program(true).validate(), Ok(()));
    assert_eq!(program(false).validate(), Ok(()));
    let geometry =
        |p: &Program| matches!(p.validate(), Err(ProgramError::Geometry { step: 1, .. }));
    fn nms(p: &mut Program) -> &mut Nms {
        let Step::Nms(n) = &mut p.steps[1] else {
            panic!("a suppression");
        };
        n
    }
    let mut p = program(true);
    nms(&mut p).rule.iou = 1.5;
    assert!(geometry(&p), "an overlap threshold above one");
    let mut p = program(true);
    nms(&mut p).extra = None;
    assert!(geometry(&p), "extras with columns but no buffer");
    let mut p = program(true);
    nms(&mut p).scaling.size = 0.0;
    assert!(geometry(&p), "a zero input size");
    let mut p = program(true);
    nms(&mut p).k = ANCHORS + 1;
    assert!(geometry(&p), "more rows than anchors");
    let mut p = program(true);
    nms(&mut p).out.c_off = 1;
    assert!(
        geometry(&p),
        "an answer that does not start at its first column"
    );
    let mut p = program(true);
    p.buffers[6] = BufferDesc {
        rows: ANCHORS,
        c: 1,
    };
    assert!(geometry(&p), "a selection of too few words");
    let mut p = program(true);
    let Step::BoxDecode(d) = &mut p.steps[0] else {
        panic!("a decode");
    };
    d.levels.offsets[2] = ANCHORS;
    assert!(matches!(
        p.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
}

#[test]
fn the_device_lowering_names_the_three_launches_and_the_box_decode() {
    for with_extra in [true, false] {
        let program = program(with_extra);
        let plan = launches(&program, &arena_of(&program, BATCH), BATCH).expect("lowers");
        assert!(matches!(plan.ops[0], Op::BoxDecode(_)));
        assert!(matches!(plan.ops[1], Op::Nms(_)));
        let names =
            |op: &Op| -> Vec<&'static str> { op.entries().iter().map(|(_, e)| *e).collect() };
        assert_eq!(names(&plan.ops[0]), ["yolo_boxes_f32"]);
        assert_eq!(
            names(&plan.ops[1]),
            ["norm_argmax_small_f32", "yolo_nms_f32", "yolo_rows_nms_f32"]
        );
        // Neither step needs the oriented-box area: the axis-aligned NMS is in the `yolo` area.
        assert!(!plan.ops[0].needs_obb() && !plan.ops[1].needs_obb());
    }
}

/// One image's data twice, so a difference between the two images' answers is the settings alone.
fn twice(seed: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (dist, cls, extra) = inputs(seed);
    (
        [&dist[..ANCHORS * 4], &dist[..ANCHORS * 4]].concat(),
        [&cls[..ANCHORS * NC], &cls[..ANCHORS * NC]].concat(),
        [&extra[..ANCHORS * E], &extra[..ANCHORS * E]].concat(),
    )
}

fn params(iou: f32, agnostic: bool, max_det: u32) -> SuppressParams {
    SuppressParams {
        rule: Suppress {
            iou,
            agnostic,
            ..rule()
        },
        max_det,
    }
}

/// The suppression step alone over the references' boxes, with the settings of each image given.
fn suppressed(settings: &[SuppressParams]) -> Vec<f32> {
    let program = program(true);
    let (dist, cls, extra) = twice(731);
    let decoded = boxes(&dist, (BATCH, ANCHORS), &levels());
    let p = only(&program, 1);
    run_suppressed(
        &p,
        &[],
        &arena_of(&p, BATCH),
        BATCH,
        &[],
        (
            &[
                Feed {
                    buffer: BufferId(1),
                    data: &decoded,
                },
                Feed {
                    buffer: BufferId(2),
                    data: &cls,
                },
                Feed {
                    buffer: BufferId(7),
                    data: &extra,
                },
            ],
            settings,
        ),
    )
    .expect("a run")
}

fn kept_per_image(out: &[f32]) -> Vec<usize> {
    let width = 6 + E + 3;
    out.chunks(ANCHORS * width)
        .map(|image| image.chunks(width).filter(|r| r[4] > 0.0).count())
        .collect()
}

#[test]
fn an_overlap_threshold_given_for_one_image_changes_what_that_image_keeps() {
    let loose = kept_per_image(&suppressed(&[
        params(0.95, false, 300),
        params(0.95, false, 300),
    ]));
    let mixed = kept_per_image(&suppressed(&[
        params(0.95, false, 300),
        params(0.2, false, 300),
    ]));
    assert_eq!(
        loose[0], loose[1],
        "the same data and settings, the same kept"
    );
    assert_eq!(
        mixed[0], loose[0],
        "the image that kept its threshold is unchanged"
    );
    assert!(
        mixed[1] < loose[1],
        "a tighter overlap keeps fewer: {mixed:?} against {loose:?}"
    );
}

#[test]
fn the_class_rule_and_the_row_limit_are_per_image_too() {
    let wise = kept_per_image(&suppressed(&[
        params(0.5, false, 300),
        params(0.5, true, 300),
    ]));
    assert!(
        wise[1] < wise[0],
        "class-agnostic keeps fewer than class-wise on the same data: {wise:?}"
    );
    let limited = kept_per_image(&suppressed(&[
        params(0.5, false, 300),
        params(0.5, false, 3),
    ]));
    assert_eq!(limited[0], wise[0]);
    assert_eq!(limited[1], 3);
}

#[test]
fn settings_equal_to_the_programs_own_change_nothing() {
    let own = SuppressParams {
        rule: rule(),
        max_det: ANCHORS as u32,
    };
    assert_eq!(suppressed(&[own, own]), suppressed(&[]));
}

#[test]
fn settings_that_do_not_fit_are_refused_before_anything_runs() {
    let program = program(true);
    let p = only(&program, 1);
    let try_run = |settings: &[SuppressParams]| {
        run_suppressed(&p, &[], &arena_of(&p, BATCH), BATCH, &[], (&[], settings))
    };
    let Err(HostError::Operands(why)) = try_run(&[params(0.5, false, 10)]) else {
        panic!("one row for two images");
    };
    assert!(why.contains("1 images on a batch of 2"), "{why}");
    for (bad, what) in [
        (params(1.5, false, 10), "iou"),
        (params(f32::NAN, false, 10), "iou"),
        (params(0.5, false, 0), "max_det"),
    ] {
        let Err(HostError::Operands(why)) = try_run(&[params(0.5, false, 10), bad]) else {
            panic!("{what} out of bounds");
        };
        assert!(why.contains("image 1") && why.contains(what), "{why}");
    }
    // A program with no suppression has nothing to set.
    let plain = Program {
        steps: vec![program.steps[0]],
        output: BufferId(1),
        ..program
    };
    assert!(matches!(
        run_suppressed(
            &plain,
            &[],
            &arena_of(&plain, BATCH),
            BATCH,
            &[],
            (&[], &[params(0.5, false, 10); BATCH])
        ),
        Err(HostError::Operands(_))
    ));
}

#[test]
fn a_program_reports_the_settings_it_was_built_with() {
    let own = program(true).suppression().expect("a suppression");
    assert_eq!(own.rule, rule());
    assert_eq!(own.max_det as usize, ANCHORS);
    assert_eq!(own.words(), [0.25, 0.7, 0.0, ANCHORS as f32]);
    let plain = Program {
        steps: vec![program(true).steps[0]],
        output: BufferId(1),
        ..program(true)
    };
    assert_eq!(plain.suppression(), None);
}
