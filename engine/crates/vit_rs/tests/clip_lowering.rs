//! The lowered CLIP-family towers on the host runner of `gpu_nn` against the reference: every
//! stage of the image tower and of both text towers on the committed fixtures, a batch against
//! single rows (BI-1 on the host), the memory plan, and every typed refusal of the lowering and of
//! a host session.

mod common;

use common::{Golden, assert_close, fixture, image_tower, padded_rows, text_tower};
use gpu_nn::net::ProgramInput;
use vit_rs::SpecError;
use vit_rs::clip::HostSession;
use vit_rs::exec::RunError;
use vit_rs::mobileclip::{self, Stop as ImageStop};
use vit_rs::plan;
use vit_rs::text::{self, Stop as TextStop};

const TOL: f32 = 2e-4;

fn session_of_image(stop: &ImageStop) -> HostSession {
    let (manifest, spec, ckpt) = image_tower();
    HostSession::new(
        mobileclip::lower(&spec, &manifest, stop).expect("lowers"),
        &ckpt,
    )
    .expect("a session")
}

fn images() -> (Vec<Vec<u8>>, Vec<mobileclip::ImageStages>) {
    let (_, spec, ckpt) = image_tower();
    let golden = Golden::open(&fixture("tiny_mci"));
    let pixels: Vec<Vec<u8>> = ["img0", "img1"]
        .iter()
        .map(|i| golden.u8s(&format!("{i}.pixels")))
        .collect();
    let stages = pixels
        .iter()
        .map(|p| mobileclip::forward(&spec, &ckpt, p).expect("a reference pass"))
        .collect();
    (pixels, stages)
}

#[test]
fn every_stage_of_the_lowered_image_tower_matches_the_reference() {
    let (pixels, stages) = images();
    let batch = pixels.concat();
    let names: Vec<String> = stages[0].stages.iter().map(|(n, _)| n.clone()).collect();
    // stem, a position encoding, four stages, three downsamplings, the head.
    assert_eq!(names.len(), 1 + 1 + 4 + 3 + 1);
    for name in &names {
        let got = session_of_image(&ImageStop::Stage(name.clone()))
            .run_image(2, &batch)
            .expect("a run");
        let per = got.len() / 2;
        for (i, reference) in stages.iter().enumerate() {
            assert_close(
                &format!("image {i} stage {name}"),
                &got[i * per..(i + 1) * per],
                reference.stage(name).expect("a stage"),
                TOL,
            );
        }
    }
    let pooled = session_of_image(&ImageStop::Pooled)
        .run_image(2, &batch)
        .expect("a run");
    let embedding = session_of_image(&ImageStop::Embedding)
        .run_image(2, &batch)
        .expect("a run");
    for (i, reference) in stages.iter().enumerate() {
        let (p, e) = (pooled.len() / 2, embedding.len() / 2);
        assert_close(
            "pooled",
            &pooled[i * p..(i + 1) * p],
            &reference.pooled,
            TOL,
        );
        assert_close(
            "embedding",
            &embedding[i * e..(i + 1) * e],
            &reference.embedding,
            TOL,
        );
    }
}

#[test]
fn an_image_alone_or_in_a_batch_gives_the_same_bits() {
    let (pixels, _) = images();
    let session = session_of_image(&ImageStop::Embedding);
    let together = session.run_image(2, &pixels.concat()).expect("a batch");
    let alone = session.run_image(1, &pixels[1]).expect("one image");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&together[together.len() / 2..]), bits(&alone));
}

#[test]
fn the_image_program_reuses_memory_and_reads_planar_pixels() {
    let session = session_of_image(&ImageStop::Embedding);
    let program = session.program();
    assert_eq!(program.input, ProgramInput::Planes { hw: (96, 96) });
    let arena = plan::arena(program, 2).expect("a plan");
    let sum: u64 = (0..program.buffers.len())
        .map(|i| program.buffer_bytes(gpu_nn::net::BufferId(i as u32), 2))
        .sum();
    assert!(
        arena.total_bytes < sum / 2,
        "{} arena bytes for {sum} bytes of buffers",
        arena.total_bytes
    );
}

fn text_session(folder: &str, tokens: usize, stop: TextStop) -> HostSession {
    let (_, spec, ckpt) = text_tower(folder);
    HostSession::new(text::lower(&spec, tokens, stop).expect("lowers"), &ckpt).expect("a session")
}

#[test]
fn every_stage_of_both_lowered_text_towers_matches_the_reference() {
    for folder in ["tiny_mc_text", "tiny_pe_text"] {
        let (spec, ckpt) = {
            let (_, s, c) = text_tower(folder);
            (s, c)
        };
        let rows = padded_rows(folder, spec.context_length);
        let tokens = spec.context_length;
        let ids: Vec<i32> = rows.iter().flatten().map(|id| *id as i32).collect();
        let stages: Vec<_> = rows
            .iter()
            .map(|r| text::forward(&spec, &ckpt, r).expect("a reference pass"))
            .collect();
        let mut cases: Vec<(TextStop, Vec<&[f32]>)> = vec![
            (
                TextStop::Embedded,
                stages.iter().map(|s| s.embedded.as_slice()).collect(),
            ),
            (
                TextStop::Normed,
                stages.iter().map(|s| s.normed.as_slice()).collect(),
            ),
            (
                TextStop::Pooled,
                stages.iter().map(|s| s.pooled.as_slice()).collect(),
            ),
            (
                TextStop::Embedding,
                stages.iter().map(|s| s.embedding.as_slice()).collect(),
            ),
        ];
        for b in 0..spec.layers {
            cases.push((
                TextStop::Blocks(b + 1),
                stages.iter().map(|s| s.blocks[b].as_slice()).collect(),
            ));
        }
        for (stop, want) in cases {
            let got = text_session(folder, tokens, stop)
                .run_text(2, &ids)
                .expect("a run");
            let per = got.len() / 2;
            for (i, want) in want.iter().enumerate() {
                assert_close(
                    &format!("{folder} row {i} {stop:?}"),
                    &got[i * per..(i + 1) * per],
                    want,
                    TOL,
                );
            }
        }
    }
}

#[test]
fn a_shorter_row_of_the_variable_length_tower_matches_the_reference_on_those_ids() {
    let (_, spec, ckpt) = text_tower("tiny_pe_text");
    let golden = Golden::open(&fixture("tiny_pe_text"));
    let row = golden.i64s("row0.ids");
    let short = &row[..9];
    let want = text::forward(&spec, &ckpt, short).expect("a reference pass");
    let ids: Vec<i32> = short.iter().map(|id| *id as i32).collect();
    let got = text_session("tiny_pe_text", 9, TextStop::Embedding)
        .run_text(1, &ids)
        .expect("a run");
    assert_close("embedding of 9 ids", &got, &want.embedding, TOL);
}

#[test]
fn a_text_row_alone_or_in_a_batch_gives_the_same_bits() {
    for folder in ["tiny_mc_text", "tiny_pe_text"] {
        let ids: Vec<i32> = padded_rows(folder, 16)
            .into_iter()
            .flatten()
            .map(|id| id as i32)
            .collect();
        let per = ids.len() / 2;
        let session = text_session(folder, per, TextStop::Embedding);
        let together = session.run_text(2, &ids).expect("a batch");
        let alone = session.run_text(1, &ids[per..]).expect("one row");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&together[together.len() / 2..]),
            bits(&alone),
            "{folder}"
        );
    }
}

#[test]
fn the_lowering_refuses_what_the_tower_does_not_serve() {
    let (_, spec, _) = text_tower("tiny_mc_text");
    for tokens in [0, 17, 10] {
        assert!(
            matches!(
                text::lower(&spec, tokens, TextStop::Embedding),
                Err(SpecError::Spec(_))
            ),
            "{tokens} ids"
        );
    }
    assert!(matches!(
        text::lower(&spec, 16, TextStop::Blocks(3)),
        Err(SpecError::Spec(_))
    ));
    let (manifest, image, _) = image_tower();
    assert!(matches!(
        mobileclip::lower(&image, &manifest, &ImageStop::Stage("stage9".into())),
        Err(SpecError::Spec(m)) if m.contains("stage9")
    ));
}

#[test]
fn the_image_session_refuses_an_empty_batch_the_wrong_size_and_ids() {
    let image = session_of_image(&ImageStop::Embedding);
    assert!(matches!(image.run_image(0, &[]), Err(RunError::EmptyBatch)));
    assert!(matches!(
        image.run_image(1, &[0; 5]),
        Err(RunError::Host(_))
    ));
    assert!(matches!(
        image.run_text(1, &[0; 16]),
        Err(RunError::Host(_))
    ));
}

#[test]
fn the_text_session_refuses_pixels_a_wrong_count_and_ids_outside_the_vocabulary() {
    let text = text_session("tiny_pe_text", 16, TextStop::Embedding);
    assert!(matches!(
        text.run_image(1, &[0; 16]),
        Err(RunError::Host(_))
    ));
    assert!(matches!(text.run_text(1, &[0; 15]), Err(RunError::Host(_))));
    let mut ids = [1i32; 16];
    ids[3] = 200;
    assert!(
        matches!(text.run_text(1, &ids), Err(RunError::Host(e)) if e.to_string().contains("token id 200 at position 3"))
    );
    ids[3] = -1;
    assert!(matches!(text.run_text(1, &ids), Err(RunError::Host(_))));
}
