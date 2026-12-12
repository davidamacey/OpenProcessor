//! The transpose step (lane `v8-k4-transpose`), on any machine: the host runner against a plain
//! loop on the shapes of the blendshape model at batch 1, 2 and 16, the refusals of validation by
//! name, and the lowering onto the `nhwc_to_nchw` kernel of the `elementwise` area in FP32 and FP16.

mod transpose_programs;

use gpu_nn::kernels::NnKernels;
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{LowerError, Op, TileChoice, launches, launches_fp16};
use gpu_nn::net::fp16::{Format, Fp16Program, island_steps};
use gpu_nn::net::host::{run, run_tokens};
use gpu_nn::net::vit::Transpose;
use gpu_nn::net::{BufferDesc, Conv, Program, ProgramError, Step};
use gpu_nn::shape::AttnShape;
use transpose_programs::{
    BATCHES, SHAPES, arena_of, arena_of16, bits, expected, expected16, ids, program, program16,
    whole,
};

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

fn transposed(p: &mut Program) -> &mut Transpose {
    let Step::Transpose(t) = &mut p.steps[1] else {
        panic!("the transpose is step 1");
    };
    t
}

fn refusal(p: &Program) -> ProgramError {
    p.validate().expect_err("a refused program")
}

#[test]
fn the_host_runner_transposes_every_shape_of_the_blendshape_model_at_every_batch() {
    for (rows, c) in SHAPES {
        let (p, weights) = program(rows, c);
        for batch in BATCHES {
            let ids = ids(batch, rows);
            let got = run_tokens(&p, &weights, &arena_of(&p, batch), batch, &ids).expect("a run");
            assert_eq!(
                bits(&got),
                bits(&expected(rows, c, batch, &ids)),
                "[{rows}, {c}] at batch {batch}"
            );
        }
    }
}

#[test]
fn the_host_runner_transposes_a_row_table_at_every_batch() {
    for (rows, c) in SHAPES {
        let (p, weights) = program16(rows, c);
        for batch in BATCHES {
            let got = run(&p, &weights, &arena_of(&p, batch), batch, &[]).expect("a run");
            assert_eq!(
                bits(&got),
                bits(&expected16(rows, c, batch)),
                "[{rows}, {c}] at batch {batch}"
            );
        }
    }
}

#[test]
fn a_transpose_writes_as_many_channels_as_the_source_has_tokens() {
    let (mut p, _) = program(4, 6);
    p.buffers[1] = BufferDesc { rows: 6, c: 5 };
    let t = transposed(&mut p);
    t.dst = whole(1, 5);
    let ProgramError::Geometry { step, reason } = refusal(&p) else {
        panic!("a geometry refusal");
    };
    assert_eq!(step, 1);
    assert!(
        reason.contains("as many channels as the source has tokens"),
        "{reason}"
    );
}

#[test]
fn a_transpose_writes_as_many_tokens_as_the_source_has_channels() {
    // The destination buffer has 5 rows, the source 6 channels.
    let (mut p, _) = program(4, 6);
    p.buffers[1] = BufferDesc { rows: 5, c: 4 };
    assert!(matches!(
        refusal(&p),
        ProgramError::ViewOutside {
            step: 1,
            buffer: 1,
            what: "rows"
        }
    ));
}

#[test]
fn a_transpose_reads_more_tokens_than_the_source_holds() {
    let (mut p, _) = program(4, 6);
    transposed(&mut p).rows = 5;
    assert!(matches!(
        refusal(&p),
        ProgramError::ViewOutside {
            step: 1,
            buffer: 0,
            what: "rows"
        }
    ));
}

#[test]
fn a_transpose_of_no_tokens_is_refused() {
    let (mut p, _) = program(4, 6);
    transposed(&mut p).rows = 0;
    let ProgramError::Geometry { step: 1, reason } = refusal(&p) else {
        panic!("a geometry refusal");
    };
    assert!(reason.contains("no tokens"), "{reason}");
}

#[test]
fn a_transpose_in_place_is_refused() {
    // One buffer cannot hold a map and its transpose: every element would be read after a write.
    let (mut p, _) = program(4, 4);
    transposed(&mut p).dst = whole(0, 4);
    let ProgramError::Geometry { step: 1, reason } = refusal(&p) else {
        panic!("a geometry refusal");
    };
    assert!(reason.contains("other than its source"), "{reason}");
}

#[test]
fn the_lowering_names_the_nhwc_to_nchw_kernel_of_the_elementwise_area() {
    let (p, _) = program(97, 64);
    let plan = launches(&p, &arena_of(&p, 2), 2).expect("lowers");
    let op = plan
        .ops
        .iter()
        .find(|o| matches!(o, Op::Transpose(_)))
        .expect("a transpose op");
    assert_eq!(
        op.entries(),
        [(NnKernels::Elementwise, "elementwise_nhwc_to_nchw_f32")]
    );
    assert!(
        op.needs_transformer(),
        "the runner loads the elementwise area with the transformer's"
    );
}

#[test]
fn the_lowering_refuses_views_that_are_not_whole_buffers() {
    // The kernel reads contiguous images: a channel range of a wider buffer is not one.
    let (mut p, _) = program(4, 6);
    p.buffers[0] = BufferDesc { rows: 4, c: 8 };
    let t = transposed(&mut p);
    t.src = whole(0, 6);
    p.validate().expect("valid for the host runner");
    let arena = arena_of(&p, 1);
    assert!(matches!(
        launches(&p, &arena, 1),
        Err(LowerError::Unsupported { step: 1, .. })
    ));
}

#[test]
fn the_fp16_form_transposes_in_fp16_between_casts_and_names_the_f16_kernel() {
    let (p, _) = program16(97, 64);
    assert_eq!(island_steps(&p), [false, false]);
    let fp = Fp16Program::new(&p).expect("an FP16 form");
    assert_eq!(fp.formats[0], Format::F16, "the row table writes FP16");
    // The answer is FP32: the transpose writes an FP16 twin of it and one cast takes that to FP32.
    assert_eq!(fp.casts.len(), 1);
    assert_eq!(fp.casts[0].to, Format::F32);
    assert_eq!(fp.formats[fp.casts[0].src.buf.0 as usize], Format::F16);
    let plan = launches_fp16(&fp, &arena_of16(&fp, 2), 2, &Fixed).expect("lowers");
    let op = plan
        .ops
        .iter()
        .find(|o| matches!(o, Op::Transpose16(_)))
        .expect("an FP16 transpose op");
    assert_eq!(
        op.entries(),
        [(NnKernels::Elementwise, "elementwise_nhwc_to_nchw_f16")]
    );
    assert!(op.needs_transformer());
}
