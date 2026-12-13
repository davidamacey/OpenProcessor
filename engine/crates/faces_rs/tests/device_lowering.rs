//! The device lowering of every face family's committed tiny model, on any machine: each program
//! lowers to the launches the card runs, FP32 and FP16, at every batch a session captures, on the
//! arena the session plans for it (`gpu_nn::net::cuda::dual`'s plan: `session::arena` or
//! `session::arena_fp16` per batch). The launchers' layout rules (a product's operands, row and image
//! strides on 16 bytes, cuBLASLt through cudakit's `MATMUL_ALIGNMENT`; tensor-core rows of 16 bytes)
//! are checked by that lowering, so a model whose layout breaks one fails here and not first at the
//! frame engine's preload on a card.
//!
//! The tiny landmarker has the real model's two heads (1,434 landmark values and one presence logit),
//! so its output row is the real row.

mod common;

use common::fixture;
use faces_rs::Lowered;
use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::blendshape::{self, BlendshapeSpec};
use faces_rs::facemesh::{self, FacemeshSpec, LANDMARK_VALUES, OUTPUT_CHANNELS, PRESENCE_CHANNEL};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use gpu_nn::net::Step;
use gpu_nn::net::cuda::{LaunchPlan, launches, launches_fp16};
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::session::{arena, arena_fp16};
use gpu_nn::net::tune::{Tiles, TuneTable};

/// The batches a session of the frame engine captures (it serves up to 8 crops per run).
const BATCHES: std::ops::RangeInclusive<usize> = 1..=8;

fn manifest(name: &str) -> Manifest {
    Manifest::read(&fixture(name)).expect("the fixture's model.json")
}

fn every_family() -> Vec<(&'static str, Lowered)> {
    let scrfd = ScrfdSpec::from_manifest(&manifest("tiny_scrfd")).expect("a spec");
    let arcface = ArcfaceSpec::from_manifest(&manifest("tiny_arcface")).expect("a spec");
    let mesh = FacemeshSpec::from_manifest(&manifest("tiny_facemesh")).expect("a spec");
    let shapes = BlendshapeSpec::from_manifest(&manifest("tiny_blendshape")).expect("a spec");
    vec![
        ("scrfd", scrfd::lower(&scrfd, (64, 64)).expect("lowers")),
        (
            "arcface",
            arcface::lower(&arcface, (32, 32)).expect("lowers"),
        ),
        ("facemesh", facemesh::lower(&mesh).expect("lowers")),
        ("blendshape", blendshape::lower(&shapes).expect("lowers")),
    ]
}

fn fp32(lowered: &Lowered, batch: usize) -> Result<LaunchPlan, String> {
    let program = &lowered.program;
    let plan = arena(program, batch).map_err(|e| e.to_string())?;
    launches(program, &plan, batch).map_err(|e| e.to_string())
}

fn fp16(lowered: &Lowered, batch: usize) -> Result<LaunchPlan, String> {
    let fp = Fp16Program::new(&lowered.program).map_err(|e| e.to_string())?;
    let plan = arena_fp16(&fp, batch).map_err(|e| e.to_string())?;
    let tunes = TuneTable::new();
    launches_fp16(&fp, &plan, batch, &Tiles(&tunes)).map_err(|e| e.to_string())
}

#[test]
fn every_face_family_lowers_to_the_card_at_both_precisions_and_every_batch() {
    type Lower = fn(&Lowered, usize) -> Result<LaunchPlan, String>;
    let precisions: [(&str, Lower); 2] = [("fp32", fp32), ("fp16", fp16)];
    for (family, lowered) in every_family() {
        for batch in BATCHES {
            for (precision, lower) in precisions {
                let launch = lower(&lowered, batch);
                assert!(
                    launch.is_ok(),
                    "{family} {precision} batch {batch} does not lower to the card: {}",
                    launch.err().unwrap_or_default()
                );
            }
        }
    }
}

#[test]
fn the_landmarker_row_puts_each_head_on_16_bytes() {
    let mesh = FacemeshSpec::from_manifest(&manifest("tiny_facemesh")).expect("a spec");
    let program = facemesh::lower(&mesh).expect("lowers").program;
    let row = program.buffers[program.output.0 as usize];
    assert_eq!((row.rows, row.c), (1, OUTPUT_CHANNELS));
    assert_eq!((4 * OUTPUT_CHANNELS) % 16, 0, "the row stride");
    assert_eq!(
        (4 * PRESENCE_CHANNEL) % 16,
        0,
        "the presence logit's offset"
    );
    assert!((LANDMARK_VALUES..OUTPUT_CHANNELS).contains(&PRESENCE_CHANNEL));
    let heads: Vec<(usize, usize)> = program
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::MapLinear(l) => Some((l.dst.c_off, l.dst.c)),
            _ => None,
        })
        .collect();
    assert_eq!(
        heads,
        [
            (0, PRESENCE_CHANNEL),
            (PRESENCE_CHANNEL, OUTPUT_CHANNELS - PRESENCE_CHANNEL)
        ],
        "the two heads cover the row, each from a 16-byte channel"
    );
}
