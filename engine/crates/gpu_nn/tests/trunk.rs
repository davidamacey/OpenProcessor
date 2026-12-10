//! The tail program of a network trunk that runs in `TensorRT`: a program fed [`ProgramInput::Maps`]
//! (plan 09 section 3.2), and the trunk session's layout, which needs no card.

use gpu_nn::net::heads::Softmax;
use gpu_nn::net::session::arena;
use gpu_nn::net::{
    BufferDesc, BufferId, FirstConv, MAX_MAPS, Maps, Program, ProgramError, ProgramInput, Step,
    View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

const ROWS: usize = 16;
const C: usize = 8;

fn whole(buf: u32) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c: C,
        row_off: 0,
    }
}

fn softmax(src: u32, dst: u32) -> Step {
    Step::Softmax(Softmax {
        src: whole(src),
        dst: whole(dst),
        rows: ROWS,
    })
}

/// Buffers 0 and 2 are maps the trunk fills; the tail reads 0 first (step 0 into 1, step 1 into
/// 3) and map 2 only at step 2: without the maps' own liveness the planner may give 2 the bytes
/// of 0, which the trunk has already written over when the tail starts.
fn tail() -> Program {
    Program {
        buffers: vec![BufferDesc { rows: ROWS, c: C }; 5],
        weights: Vec::new(),
        steps: vec![softmax(0, 1), softmax(1, 3), softmax(2, 4)],
        input: ProgramInput::Maps(Maps::new(&[BufferId(0), BufferId(2)]).expect("two maps")),
        output: BufferId(4),
    }
}

#[test]
fn a_tail_fed_maps_validates_and_has_no_input_bytes() {
    let p = tail();
    p.validate().expect("a tail validates");
    assert_eq!(p.input.bytes(3), 0);
}

#[test]
fn every_map_is_live_from_step_zero() {
    let lives = tail().lifetimes();
    assert_eq!(lives[0].map(|l| l.0), Some(0));
    assert_eq!(
        lives[2].map(|l| l.0),
        Some(0),
        "map 2 is first read at step 2"
    );
}

#[test]
fn no_buffer_shares_bytes_with_a_map_the_trunk_has_written() {
    let p = tail();
    let plan = arena(&p, 2).expect("a plan");
    let bytes = p.buffer_bytes(BufferId(0), 2);
    let span = |i: usize| plan.offsets[i]..plan.offsets[i] + bytes;
    let overlaps = |a: usize, b: usize| span(a).start < span(b).end && span(b).start < span(a).end;
    // Buffer 1 is written by step 0, while map 2 still holds the trunk's values.
    assert!(!overlaps(2, 0), "the two maps share bytes");
    assert!(!overlaps(2, 1), "map 2 shares bytes with a step's output");
    assert!(!overlaps(2, 3), "map 2 shares bytes with a step's output");
}

#[test]
fn a_map_the_program_does_not_have_is_refused() {
    let mut p = tail();
    p.input = ProgramInput::Maps(Maps::new(&[BufferId(0), BufferId(9)]).expect("two ids"));
    assert!(matches!(
        p.validate(),
        Err(ProgramError::Unknown {
            what: "buffer",
            index: 9,
            ..
        })
    ));
}

#[test]
fn naming_a_map_twice_is_refused() {
    let mut p = tail();
    p.input = ProgramInput::Maps(Maps::new(&[BufferId(2), BufferId(2)]).expect("two ids"));
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
}

#[test]
fn more_maps_than_the_array_holds_are_refused_at_construction() {
    let ids: Vec<BufferId> = (0..=MAX_MAPS as u32).map(BufferId).collect();
    let error = Maps::new(&ids).expect_err("too many");
    assert_eq!(error.given, MAX_MAPS + 1);
    assert!(Maps::new(&ids[..MAX_MAPS]).is_ok());
}

#[test]
fn a_first_layer_in_a_program_fed_maps_is_refused() {
    let mut p = tail();
    p.weights = vec![WeightDesc { len: C * 8 }, WeightDesc { len: C }];
    p.steps.insert(
        0,
        Step::First(FirstConv {
            dst: whole(1),
            weight: WeightId(0),
            bias: WeightId(1),
            wc: 8,
            k: 1,
            stride: 1,
            pad: 0,
            act: Activation::None,
            centred: false,
            in_hw: (4, 4),
        }),
    );
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
}

#[test]
fn the_ids_come_back_in_the_order_given() {
    let m = Maps::new(&[BufferId(7), BufferId(3), BufferId(5)]).expect("three");
    assert_eq!(
        m.ids().collect::<Vec<_>>(),
        [BufferId(7), BufferId(3), BufferId(5)]
    );
    assert_eq!(m.ids().len(), 3);
}
