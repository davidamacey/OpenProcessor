//! The lowered reader on the host runner of `gpu_nn` against the reference: every stage on a batch
//! of the six synthetic crops, the decoded classes and text against ONNX Runtime's, an image alone
//! or in a batch giving the same bits, the memory plan, and the steps the program is made of.

mod cct_common;
mod common;

use cct_common::{CROPS, golden, nchw_to_rows, tiny_cct};
use common::assert_close;
use gpu_nn::net::Step;
use vit_rs::cct::exec::HostSession;
use vit_rs::cct::reference::{Stages, forward};
use vit_rs::cct::{CctSpec, Stop, lower};
use vit_rs::plan;
use vit_rs::weights::Checkpoint;

/// Looser than the reference against ONNX Runtime: the program's tanh is two sigmoid epilogues and its
/// sums are in the kernels' order.
const TOL: f32 = 2e-4;

fn crops() -> (Vec<Vec<u8>>, Vec<u8>) {
    let g = golden();
    let images: Vec<Vec<u8>> = CROPS.iter().map(|n| g.u8s(&format!("{n}/image"))).collect();
    let batch = images.concat();
    (images, batch)
}

fn session(spec: &CctSpec, ckpt: &Checkpoint, stop: Stop) -> HostSession {
    HostSession::new(spec, ckpt, stop).expect("a session")
}

#[test]
fn every_stage_of_the_lowered_program_matches_the_reference_on_a_batch_of_crops() {
    let (_, spec, ckpt) = tiny_cct();
    let (images, batch) = crops();
    let stages: Vec<Stages> = images
        .iter()
        .map(|image| forward(&spec, &ckpt, image).expect("a reference pass"))
        .collect();
    let cases: Vec<(Stop, Vec<&Vec<f32>>)> = vec![
        (Stop::Stem, stages.iter().map(|s| &s.stem).collect()),
        (Stop::Embedded, stages.iter().map(|s| &s.embedded).collect()),
        (
            Stop::Blocks(1),
            stages.iter().map(|s| &s.blocks[0]).collect(),
        ),
        (
            Stop::Blocks(spec.layers),
            stages.iter().map(|s| &s.blocks[spec.layers - 1]).collect(),
        ),
        (Stop::Reduced, stages.iter().map(|s| &s.reduced).collect()),
        (
            Stop::Post(spec.post_layers),
            stages
                .iter()
                .map(|s| &s.post[spec.post_layers - 1])
                .collect(),
        ),
        (Stop::Logits, stages.iter().map(|s| &s.logits).collect()),
    ];
    for (stop, want) in cases {
        let got = session(&spec, &ckpt, stop)
            .run(images.len(), &batch)
            .expect("a run");
        let per = got.len() / images.len();
        for (i, expect) in want.iter().enumerate() {
            assert_close(
                &format!("crop {i} {stop:?}"),
                &got[i * per..(i + 1) * per],
                expect,
                TOL,
            );
        }
    }
}

#[test]
fn the_reader_reads_the_source_graphs_classes_and_text_on_every_crop() {
    let (manifest, spec, ckpt) = tiny_cct();
    let g = golden();
    let (_, batch) = crops();
    let reads = session(&spec, &ckpt, Stop::Logits)
        .read(CROPS.len(), &batch)
        .expect("a read");
    assert_eq!(reads.len(), CROPS.len());
    for (name, read) in CROPS.iter().zip(&reads) {
        let want = g.i32s(&format!("{name}/indices"));
        assert_eq!(read.indices, want, "{name}");
        let text = read
            .text(&manifest.class_names, &spec.pad_char)
            .expect("text");
        let source = vit_rs::cct::Read {
            indices: want,
            scores: vec![],
        }
        .text(&manifest.class_names, &spec.pad_char)
        .expect("the source's text");
        assert_eq!(text, source, "{name}");
    }
}

#[test]
fn a_crop_alone_or_in_a_batch_gives_the_same_bits() {
    let (_, spec, ckpt) = tiny_cct();
    let (images, batch) = crops();
    let model = session(&spec, &ckpt, Stop::Logits);
    let together = model.run(images.len(), &batch).expect("a batch");
    let per = together.len() / images.len();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (i, image) in images.iter().enumerate() {
        let alone = model.run(1, image).expect("one crop");
        assert_eq!(
            bits(&together[i * per..(i + 1) * per]),
            bits(&alone),
            "crop {i}"
        );
    }
}

#[test]
fn the_program_is_the_steps_the_card_names_and_its_memory_is_planned() {
    let (_, spec, _) = tiny_cct();
    let lowered = lower(&spec, Stop::Logits).expect("a lowering");
    lowered.program.validate().expect("a valid program");
    let count = |pick: fn(&Step) -> bool| lowered.program.steps.iter().filter(|s| pick(s)).count();
    let blocks = spec.layers + spec.post_layers;
    assert_eq!(count(|s| matches!(s, Step::MaxBlur(_))), 1);
    assert_eq!(count(|s| matches!(s, Step::First(_))), 1);
    // The reducer's attention and every block's.
    assert_eq!(count(|s| matches!(s, Step::Sdpa(_))), blocks + 1);
    // qkv and out per block, k and v and out for the reducer.
    assert_eq!(count(|s| matches!(s, Step::Linear(_))), 2 * blocks + 2);
    // Two dynamic tanh per block and one in the reducer, two convolutions each; the stem's three, the
    // embedding, two per MLP, the head.
    assert_eq!(
        count(|s| matches!(s, Step::Conv(_))),
        2 * (2 * blocks + 1) + 3 + 1 + 2 * blocks + 1
    );
    assert_eq!(
        count(|s| matches!(s, Step::LayerNorm(_) | Step::Gelu(_) | Step::Rope(_))),
        0
    );
    let batch = 4;
    let arena = plan::arena(&lowered.program, batch).expect("a plan");
    let whole: u64 = (0..lowered.program.buffers.len())
        .map(|i| {
            lowered
                .program
                .buffer_bytes(gpu_nn::net::BufferId(i as u32), batch)
        })
        .sum();
    assert!(
        arena.total_bytes < whole,
        "{} bytes planned for {whole} of buffers",
        arena.total_bytes
    );
    // A stop is a prefix: it plans less.
    let stem = lower(&spec, Stop::Stem).expect("a lowering");
    assert!(
        plan::arena(&stem.program, batch)
            .expect("a plan")
            .total_bytes
            <= arena.total_bytes
    );
}

#[test]
fn the_stem_of_the_reference_and_the_program_have_the_same_layout() {
    // `Stop::Stem` is NHWC rows of the last stem channels, which `nchw_to_rows` lays ONNX's NCHW as.
    let (_, spec, ckpt) = tiny_cct();
    let g = golden();
    let image = g.u8s("plate0/image");
    let got = session(&spec, &ckpt, Stop::Stem)
        .run(1, &image)
        .expect("a run");
    let channels = *spec.stem_channels.last().expect("a stem");
    let want = nchw_to_rows(
        &g.f32s("plate0/stem"),
        (channels, spec.input_height / 2, spec.input_width / 2),
    );
    assert_close("stem against ONNX Runtime", &got, &want, 1e-4);
}
