//! The lowered program on the host runner of `gpu_nn` against the reference: every stage of both
//! buckets, a batch against single images (BI-1 on the host), the memory plan, and the shapes of
//! the two buckets.

mod common;

use common::{BUCKETS, Golden, assert_close, tiny};
use gpu_nn::net::ProgramInput;
use vit_rs::arch::{PeSpec, Stop, lower};
use vit_rs::exec::{HostSession, RunError};
use vit_rs::plan;
use vit_rs::reference::{Stages, forward};
use vit_rs::weights::Checkpoint;

fn session(spec: &PeSpec, ckpt: &Checkpoint, size: usize, stop: Stop) -> HostSession {
    HostSession::new(spec, ckpt, (size, size), stop).expect("a session")
}

#[test]
fn every_stage_of_the_lowered_program_matches_the_reference_in_both_buckets() {
    let (_, spec, ckpt) = tiny();
    let g = Golden::read();
    for size in BUCKETS {
        let images: Vec<Vec<u8>> = (0..2)
            .map(|k| g.u8s(&format!("s{size}/{k}/image")))
            .collect();
        let batch: Vec<u8> = images.concat();
        let stages: Vec<_> = images
            .iter()
            .map(|image| forward(&spec, &ckpt, (size, size), image).expect("a reference pass"))
            .collect();
        let tokens = spec.bucket((size, size)).expect("a bucket").tokens;
        let per_image =
            |pick: fn(&Stages) -> Vec<f32>| -> Vec<Vec<f32>> { stages.iter().map(pick).collect() };
        let cases = [
            (Stop::Embedded, per_image(|s| s.embedded.clone())),
            (Stop::Blocks(1), per_image(|s| s.blocks[0].clone())),
            (Stop::Blocks(2), per_image(|s| s.blocks[1].clone())),
            (Stop::Normed, per_image(|s| s.normed.clone())),
            (Stop::Pooled, per_image(|s| s.pooled.clone())),
            (Stop::Embedding, per_image(|s| s.embedding.clone())),
        ];
        for (stop, want) in cases {
            let got = session(&spec, &ckpt, size, stop)
                .run(2, &batch)
                .expect("a run");
            let per = got.len() / 2;
            for i in 0..2 {
                assert_close(
                    &format!("{size} px image {i} {stop:?} ({tokens} tokens)"),
                    &got[i * per..(i + 1) * per],
                    &want[i],
                    2e-4,
                );
            }
        }
    }
}

#[test]
fn an_image_alone_or_in_a_batch_gives_the_same_bits() {
    let (_, spec, ckpt) = tiny();
    let g = Golden::read();
    for size in BUCKETS {
        let images: Vec<Vec<u8>> = (0..2)
            .map(|k| g.u8s(&format!("s{size}/{k}/image")))
            .collect();
        let model = session(&spec, &ckpt, size, Stop::Embedding);
        let together = model.run(2, &images.concat()).expect("a batch");
        let alone = model.run(1, &images[1]).expect("one image");
        let per = together.len() / 2;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&together[per..]), bits(&alone), "{size} px");
    }
}

#[test]
fn the_two_buckets_have_their_own_shapes_and_share_one_set_of_tensors() {
    let (_, spec, _) = tiny();
    let big = lower(&spec, (32, 32), Stop::Embedding).expect("32 px");
    let small = lower(&spec, (24, 24), Stop::Embedding).expect("24 px");
    assert_eq!(
        (big.bucket.grid_h, big.bucket.grid_w, big.bucket.tokens),
        (8, 8, 65)
    );
    assert_eq!(
        (
            small.bucket.grid_h,
            small.bucket.grid_w,
            small.bucket.tokens
        ),
        (6, 6, 37)
    );
    assert_eq!(big.program.input, ProgramInput::Planes { hw: (32, 32) });
    assert_eq!(small.program.input, ProgramInput::Planes { hw: (24, 24) });
    // The same steps over fewer tokens; only the position and rotary tables differ in size.
    assert_eq!(big.program.steps.len(), small.program.steps.len());
    assert_eq!(big.weights.len(), small.weights.len());
    let differing: Vec<_> = big
        .weights
        .iter()
        .zip(&small.weights)
        .filter(|(a, b)| a.len != b.len)
        .map(|(a, _)| a.source.clone())
        .collect();
    assert_eq!(differing.len(), 3, "{differing:?}");
    for (a, b) in big.weights.iter().zip(&small.weights) {
        assert_eq!(a.source, b.source);
    }
    big.program.validate().expect("a valid program");
    small.program.validate().expect("a valid program");
}

#[test]
fn the_memory_plan_reuses_buffers_across_blocks() {
    let (_, spec, _) = tiny();
    let lowered = lower(&spec, (32, 32), Stop::Embedding).expect("a lowering");
    let arena = plan::arena(&lowered.program, 2).expect("a plan");
    let sum: u64 = (0..lowered.program.buffers.len())
        .map(|i| {
            lowered
                .program
                .buffer_bytes(gpu_nn::net::BufferId(i as u32), 2)
        })
        .sum();
    assert!(
        arena.total_bytes > 0 && arena.total_bytes < sum,
        "{} of {sum}",
        arena.total_bytes
    );
}

#[test]
fn a_size_that_is_not_a_bucket_and_an_empty_batch_are_refused() {
    let (_, spec, ckpt) = tiny();
    assert!(matches!(
        HostSession::new(&spec, &ckpt, (28, 28), Stop::Embedding),
        Err(RunError::Spec(vit_rs::SpecError::UnsupportedBucket {
            hw: (28, 28),
            ..
        }))
    ));
    assert!(matches!(
        session(&spec, &ckpt, 24, Stop::Embedding).run(0, &[]),
        Err(RunError::EmptyBatch)
    ));
    assert!(matches!(
        session(&spec, &ckpt, 24, Stop::Embedding).run(1, &[0; 5]),
        Err(RunError::Host(_))
    ));
}
