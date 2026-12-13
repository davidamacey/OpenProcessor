//! The values step on any machine: a program fed `f32` values (the blendshape model's points) loads
//! them into a buffer; the host runner answers them exactly at every batch, the refusals of validation
//! and of the input's size are named, and the lowering and the FP16 form take the step as an FP32 island.

mod values_programs;

use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Op, TileChoice, launches, launches_fp16};
use gpu_nn::net::fp16::{Format, Fp16Program};
use gpu_nn::net::host::{HostError, run, run_fp16};
use gpu_nn::net::{BufferDesc, Conv, Program, ProgramError, ProgramInput, Step};
use gpu_nn::shape::AttnShape;
use values_programs::{BATCHES, SHAPES, arena_of, arena_of16, bits, bytes, program, values, whole};

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

fn refusal(p: &Program) -> ProgramError {
    p.validate().expect_err("a refused program")
}

#[test]
fn the_host_runner_loads_the_values_of_every_image_at_every_batch() {
    for (rows, c) in SHAPES {
        let (p, weights) = program(rows, c);
        for batch in BATCHES {
            let input = values(batch, rows, c);
            let got =
                run(&p, &weights, &arena_of(&p, batch), batch, &bytes(&input)).expect("a run");
            assert_eq!(bits(&got), bits(&input), "[{rows}, {c}] at batch {batch}");
        }
    }
}

#[test]
fn an_input_of_another_size_is_refused() {
    let (p, weights) = program(3, 8);
    let input = bytes(&values(2, 3, 8));
    let err = run(&p, &weights, &arena_of(&p, 2), 2, &input[..input.len() - 4]).expect_err("short");
    assert!(
        matches!(&err, HostError::Operands(m) if m.contains("input has")),
        "{err}"
    );
}

#[test]
fn values_load_only_into_the_whole_buffer_of_a_program_fed_values() {
    let (mut p, _) = program(3, 8);
    p.input = ProgramInput::Planes { hw: (4, 4) };
    let ProgramError::Geometry { step: 0, reason } = refusal(&p) else {
        panic!("a geometry refusal");
    };
    assert!(reason.contains("not fed values"), "{reason}");

    let (mut p, _) = program(3, 8);
    p.buffers[0] = BufferDesc { rows: 4, c: 8 };
    let ProgramError::Geometry { step: 0, reason } = refusal(&p) else {
        panic!("a geometry refusal");
    };
    assert!(reason.contains("one whole buffer"), "{reason}");

    let (mut p, _) = program(3, 8);
    let Step::LoadValues(l) = &mut p.steps[0] else {
        panic!("the load is step 0");
    };
    l.dst = whole(0, 4);
    assert!(matches!(
        refusal(&p),
        ProgramError::Geometry { step: 0, .. }
    ));
}

#[test]
fn the_lowering_copies_the_input_into_the_buffer_with_no_kernel() {
    let (p, _) = program(8, 152);
    let plan = launches(&p, &arena_of(&p, 2), 2).expect("lowers");
    assert_eq!(plan.input_bytes, 2 * 8 * 152 * 4);
    let Some(Op::Load(load)) = plan.ops.first() else {
        panic!("the load is the first op");
    };
    assert_eq!(load.values, 2 * 8 * 152);
    assert!(plan.ops[0].entries().is_empty(), "a copy runs no kernel");
}

#[test]
fn the_fp16_form_keeps_the_load_an_fp32_island_and_casts_what_the_convolution_reads() {
    let (p, weights) = program(8, 152);
    let fp = Fp16Program::new(&p).expect("an FP16 form");
    assert_eq!(fp.fp16_steps, [false, true]);
    assert_eq!(fp.formats[0], Format::F32, "the loaded buffer stays FP32");
    assert_eq!(fp.casts.len(), 2, "one cast in, one out");
    let plan = launches_fp16(&fp, &arena_of16(&fp, 2), 2, &Fixed).expect("lowers");
    assert!(plan.ops.iter().any(|o| matches!(o, Op::Load(_))));
    // the host runner at FP16 rounds the convolution's input: the values are exact in FP16
    let input = values(2, 8, 152);
    let got = run_fp16(&p, &weights, &arena_of(&p, 2), 2, &bytes(&input)).expect("a run");
    assert_eq!(bits(&got), bits(&input));
}
