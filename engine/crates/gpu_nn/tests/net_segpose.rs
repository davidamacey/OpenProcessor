//! The steps of the segmentation and pose heads (card P4.1, K11) on the host runner, on arena offsets: each
//! step equals the host reference the kernel is judged by (so a wrong buffer, view or arena offset shows), the
//! validation refuses what does not fit, and the device lowering names the launchers.

use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::host::{Arena, Feed, run_with};
use gpu_nn::net::segpose::{ConvT2, Keypoints, Masks, RowsExtra};
use gpu_nn::net::{
    BufferDesc, BufferId, Program, ProgramError, ProgramInput, Step, View, WeightDesc, WeightId,
};
use gpu_nn::reference::segpose::{convt2, keypoints, mask_logits, masks, rows_extra, unpack};
use gpu_nn::reference::yolo::Ranked;
use gpu_nn::shape::{KeypointForm, Layout, Levels, MapShape};

const BATCH: usize = 2;

fn view(buf: u32, c_off: usize, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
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

fn program(
    buffers: Vec<BufferDesc>,
    weights: Vec<WeightDesc>,
    steps: Vec<Step>,
    out: u32,
) -> Program {
    Program {
        buffers,
        weights,
        steps,
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(out),
    }
}

// ------------------------------------------------------------------------------ the transposed convolution

fn convt2_program() -> Program {
    program(
        buffers(&[(6, 4), (24, 5)]),
        vec![WeightDesc { len: 4 * 5 * 8 }, WeightDesc { len: 5 }],
        vec![Step::ConvT2(ConvT2 {
            src: view(0, 0, 4),
            dst: view(1, 0, 5),
            weight: WeightId(0),
            bias: WeightId(1),
            wc: 8,
            in_hw: (2, 3),
        })],
        1,
    )
}

#[test]
fn the_transposed_convolution_step_equals_the_reference() {
    let p = convt2_program();
    assert_eq!(p.validate(), Ok(()));
    let src = values(BATCH * 6 * 4, 1, -2.0, 2.0);
    let weight = values(4 * 5 * 8, 2, -0.5, 0.5);
    let bias = values(5, 3, -0.5, 0.5);
    let got = run_with(
        &p,
        &[weight.clone(), bias.clone()],
        &arena_of(&p, BATCH),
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
        h: 2,
        w: 3,
        c: 4,
    };
    let want = convt2(
        &shape,
        &src,
        Layout::dense(2, 3, 4),
        (&weight, &bias),
        (5, 8),
    );
    assert_eq!(got, want);
}

#[test]
fn the_transposed_convolution_is_validated_and_lowered() {
    let mut p = convt2_program();
    p.buffers[1].rows = 23;
    assert!(matches!(
        p.validate(),
        Err(ProgramError::ViewOutside { .. })
    ));
    let mut p = convt2_program();
    p.weights[0].len = 4 * 5 * 7;
    assert!(matches!(
        p.validate(),
        Err(ProgramError::WeightLength { .. })
    ));
    let p = convt2_program();
    let plan = launches(&p, &arena_of(&p, BATCH), BATCH).expect("lowers");
    assert!(matches!(plan.ops[0], Op::ConvT2(_)));
    assert_eq!(plan.ops[0].entries().len(), 1);
}

// ------------------------------------------------------------------------------------- the keypoints

fn levels() -> Levels {
    Levels {
        widths: [8, 4, 2],
        offsets: [0, 64, 80],
        strides: [8.0, 16.0, 32.0],
    }
}

fn keypoints_program(form: KeypointForm, dims: usize, nk: usize) -> Program {
    program(
        buffers(&[(84, nk), (84, nk)]),
        vec![],
        vec![Step::Keypoints(Keypoints {
            raw: BufferId(0),
            out: BufferId(1),
            anchors: 84,
            nk,
            dims,
            form,
            levels: levels(),
        })],
        1,
    )
}

#[test]
fn the_keypoint_step_equals_the_reference_in_both_forms() {
    for (form, dims, nk) in [(KeypointForm::Plain, 3, 15), (KeypointForm::Scaled, 2, 8)] {
        let p = keypoints_program(form, dims, nk);
        assert_eq!(p.validate(), Ok(()));
        let raw = values(BATCH * 84 * nk, 11, -3.0, 3.0);
        let got = run_with(
            &p,
            &[],
            &arena_of(&p, BATCH),
            BATCH,
            &[],
            &[Feed {
                buffer: BufferId(0),
                data: &raw,
            }],
        )
        .expect("a run");
        assert_eq!(
            got,
            keypoints(&raw, (BATCH, 84, nk), (dims, form), &levels())
        );
    }
}

#[test]
fn the_keypoint_step_refuses_a_count_that_is_not_whole_keypoints() {
    let p = keypoints_program(KeypointForm::Plain, 3, 14);
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
    let p = keypoints_program(KeypointForm::Plain, 4, 16);
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
    let p = keypoints_program(KeypointForm::Scaled, 3, 15);
    let plan = launches(&p, &arena_of(&p, BATCH), BATCH).expect("lowers");
    assert_eq!(plan.ops[0].entries()[0].1, "yolo_kpts_f32");
}

// ------------------------------------------------------------------------------ rows and their extras

const K: usize = 6;
const NC: usize = 3;
const E: usize = 4;
const ANCHORS: usize = 84;

/// rows6, both selections and the extras into one answer buffer of `6 + E` columns.
fn rows_program() -> Program {
    program(
        buffers(&[(K, 6), (2 * K, 1), (2 * K, 1), (ANCHORS, E), (K, 6 + E)]),
        vec![],
        vec![Step::RowsExtra(RowsExtra {
            rows6: BufferId(0),
            sel1: BufferId(1),
            sel2: BufferId(2),
            extra: BufferId(3),
            out: view(4, 0, 6 + E),
            anchors: ANCHORS,
            nc: NC,
            k: K,
            e: E,
        })],
        4,
    )
}

fn pairs(rank: &[Ranked]) -> Vec<f32> {
    rank.iter()
        .flatten()
        .flat_map(|(id, score)| [f32::from_bits(*id), *score])
        .collect()
}

#[test]
fn the_rows_step_appends_the_extras_of_each_ranks_anchor() {
    let p = rows_program();
    assert_eq!(p.validate(), Ok(()));
    let rows6 = values(BATCH * K * 6, 21, 0.0, 9.0);
    let extra = values(BATCH * ANCHORS * E, 22, -3.0, 3.0);
    let first: Vec<Ranked> = (0..BATCH)
        .map(|n| {
            (0..K)
                .map(|r| (((r * 11 + n * 5) % ANCHORS) as u32, 0.5))
                .collect()
        })
        .collect();
    let second: Vec<Ranked> = (0..BATCH)
        .map(|_| (0..K).map(|r| ((r * NC + r % NC) as u32, 0.4)).collect())
        .collect();
    let (sel1, sel2) = (pairs(&first), pairs(&second));
    let feeds = [
        Feed {
            buffer: BufferId(0),
            data: &rows6,
        },
        Feed {
            buffer: BufferId(1),
            data: &sel1,
        },
        Feed {
            buffer: BufferId(2),
            data: &sel2,
        },
        Feed {
            buffer: BufferId(3),
            data: &extra,
        },
    ];
    let got = run_with(&p, &[], &arena_of(&p, BATCH), BATCH, &[], &feeds).expect("a run");
    let want = rows_extra((&rows6, &extra), (ANCHORS, NC, K, E), (&first, &second));
    assert_eq!(got, want);
}

#[test]
fn the_rows_step_is_validated_and_lowered() {
    let mut p = rows_program();
    p.buffers[4].c = 6 + E - 1;
    assert!(matches!(
        p.validate(),
        Err(ProgramError::ViewOutside { .. } | ProgramError::Geometry { .. })
    ));
    let mut p = rows_program();
    p.buffers[3].rows = ANCHORS - 1;
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
    let p = rows_program();
    let plan = launches(&p, &arena_of(&p, BATCH), BATCH).expect("lowers");
    assert_eq!(plan.ops[0].entries()[0].1, "yolo_rows_extra_f32");
}

// -------------------------------------------------------------------------------------------- masks

const NM: usize = 3;
const PROTO: (usize, usize) = (4, 4);
const OUT: (usize, usize) = (16, 16);
const WORDS: usize = 16 * 16 / 4;

/// Prototypes, the answer rows (box, score, class, coefficients, then the packed masks) and the logits.
fn masks_program() -> Program {
    let c = 6 + NM + WORDS;
    program(
        buffers(&[(16, NM), (K, c), (K, 16)]),
        vec![],
        vec![Step::Masks(Masks {
            protos: view(0, 0, NM),
            rows: view(1, 0, 6 + NM),
            logits: BufferId(2),
            out: view(1, 6 + NM, WORDS),
            proto_hw: PROTO,
            out_hw: OUT,
            k: K,
            nm: NM,
        })],
        1,
    )
}

#[test]
fn the_mask_step_writes_the_packed_masks_after_the_rows_columns() {
    let p = masks_program();
    assert_eq!(p.validate(), Ok(()));
    let c = 6 + NM + WORDS;
    let protos = values(BATCH * 16 * NM, 31, -1.5, 1.5);
    let mut answer = vec![0.0f32; BATCH * K * c];
    for (i, row) in answer.chunks_mut(c).enumerate() {
        let wh = values(2, 40 + i as u32, 8.0, 16.0);
        row[..6].copy_from_slice(&[
            1.0,
            1.0,
            1.0 + wh[0],
            1.0 + wh[1],
            if i == 5 { 0.0 } else { 0.9 },
            0.0,
        ]);
        row[6..6 + NM].copy_from_slice(&values(NM, 60 + i as u32, -1.0, 1.0));
    }
    let feeds = [
        Feed {
            buffer: BufferId(0),
            data: &protos,
        },
        Feed {
            buffer: BufferId(1),
            data: &answer,
        },
    ];
    let got = run_with(&p, &[], &arena_of(&p, BATCH), BATCH, &[], &feeds).expect("a run");
    // The rows' own columns are untouched; the words are the reference's.
    let proto_layout = Layout::dense(PROTO.0, PROTO.1, NM);
    let logits = mask_logits((&protos, proto_layout), (&answer, c), (BATCH, K, 16, NM));
    let words = masks(&logits, (&answer, c), (BATCH, K), (PROTO, OUT));
    for (i, row) in got.chunks(c).enumerate() {
        assert_eq!(&row[..6 + NM], &answer[i * c..i * c + 6 + NM], "row {i}");
        let packed: Vec<u32> = row[6 + NM..].iter().map(|v| v.to_bits()).collect();
        assert_eq!(packed, words[i * WORDS..(i + 1) * WORDS], "row {i}");
    }
    let first = unpack(&words[..WORDS], OUT.0 * OUT.1);
    assert!(first.contains(&1) && first.contains(&0));
    // The padded row (score 0) has no pixel.
    assert!(
        unpack(&words[5 * WORDS..6 * WORDS], OUT.0 * OUT.1)
            .iter()
            .all(|v| *v == 0)
    );
}

#[test]
fn the_mask_step_is_validated_and_lowered() {
    let mut p = masks_program();
    let Step::Masks(m) = &mut p.steps[0] else {
        panic!("a mask step")
    };
    m.out = view(1, 6 + NM + 1, WORDS - 1);
    assert!(
        matches!(p.validate(), Err(ProgramError::Geometry { .. })),
        "masks must follow the rows"
    );
    let mut p = masks_program();
    let Step::Masks(m) = &mut p.steps[0] else {
        panic!("a mask step")
    };
    m.out_hw = (16, 15);
    assert!(
        matches!(p.validate(), Err(ProgramError::Geometry { .. })),
        "the words fit the size"
    );
    let mut p = masks_program();
    p.buffers[2].c = 15;
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
    let p = masks_program();
    let plan = launches(&p, &arena_of(&p, BATCH), BATCH).expect("lowers");
    let entries: Vec<&str> = plan.ops[0].entries().iter().map(|(_, e)| *e).collect();
    assert_eq!(entries, ["yolo_mask_logits_f32", "yolo_masks_f32"]);
}
