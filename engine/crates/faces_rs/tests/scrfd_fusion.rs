//! The detector's box and keypoint heads of a level read the tower alike with no activation, so the
//! lowering joins them into one launch (plan 12, F5). The class score keeps its own launch: its sigmoid
//! is the epilogue of that launch. Each output element sums the same products in the same order, so the
//! fused program answers the unfused one bit for bit.

mod common;

use common::{Golden, fixture};
use faces_rs::Fusion;
use faces_rs::exec::HostSession;
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{ScrfdSpec, lower_with};
use faces_rs::weights;
use gpu_nn::net::{ConvKind, Program, Step};

const SIZE: (usize, usize) = (64, 64);

fn dense_convs(p: &Program) -> usize {
    p.steps
        .iter()
        .filter(|s| matches!(s, Step::Conv(c) if c.kind == ConvKind::Dense))
        .count()
}

#[test]
fn the_box_and_keypoint_heads_of_each_level_are_one_launch() {
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("the fixture's spec");
    let off = lower_with(&spec, SIZE, Fusion::Off).expect("unfused");
    let on = lower_with(&spec, SIZE, Fusion::Siblings).expect("fused");
    assert_eq!(dense_convs(&off.program) - dense_convs(&on.program), 3);
    on.program.validate().expect("a valid program");
    let a = spec.head.anchors;
    let widths: Vec<usize> = on
        .program
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Conv(c) if c.dst.c_off == a => Some(c.dst.c),
            _ => None,
        })
        .collect();
    assert_eq!(widths, [14 * a; 3]);
}

#[test]
fn the_fused_program_answers_the_unfused_one_bit_for_bit() {
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("the fixture's weights");
    let g = Golden::open(&dir);
    let input: Vec<u8> = ["img0", "img1", "img2"]
        .iter()
        .flat_map(|image| g.u8(&format!("{image}/input")))
        .collect();
    let run = |fusion| {
        let lowered = lower_with(&spec, SIZE, fusion).expect("lowers");
        let session = HostSession::new(lowered, &ckpt).expect("a session");
        session.run(3, &input).expect("a run")
    };
    let (off, on) = (run(Fusion::Off), run(Fusion::Siblings));
    assert_eq!(off.len(), on.len());
    assert!(off.iter().zip(&on).all(|(a, b)| a.to_bits() == b.to_bits()));
}
