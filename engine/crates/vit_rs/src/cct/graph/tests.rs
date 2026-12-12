//! The head padding is exact: the program with every head padded with zero channels
//! ([`attention_head_dim`]) gives the bits of the program with the heads as they are, on the host
//! runner, because a zero channel adds `0.0` to every dot product and carries a zero value.

use super::*;
use crate::cct::{expected_tensors, weights};
use crate::exec::run_program;
use crate::manifest::Manifest;

fn tiny() -> (CctSpec, crate::weights::Checkpoint) {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_cct");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let spec = CctSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = crate::weights::read(&dir, &manifest, &expected_tensors(&spec))
        .expect("the fixture's weights");
    (spec, ckpt)
}

/// Planar `uint8` crops from a fixed linear congruential sequence.
fn crops(spec: &CctSpec, batch: usize) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    (0..batch * 3 * spec.input_height * spec.input_width)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

fn run(
    spec: &CctSpec,
    ckpt: &crate::weights::Checkpoint,
    stop: Stop,
    widen: fn(usize) -> usize,
) -> Vec<u32> {
    let lowered = lower_with(spec, stop, widen).expect("a lowering");
    let host = weights::build(&lowered.weights, ckpt, spec).expect("weights");
    run_program(&lowered.program, &host, 3, &crops(spec, 3))
        .expect("a run")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn unpadded(head_dim: usize) -> usize {
    head_dim
}

#[test]
fn padded_heads_give_the_bits_of_the_heads_as_they_are() {
    let (spec, ckpt) = tiny();
    // The tiny reader's heads are 12 and 6 channels: both are padded to 32.
    assert_eq!(attention_head_dim(spec.head_dim()), 32);
    assert_eq!(attention_head_dim(spec.reducer_head_dim()), 32);
    for stop in [
        Stop::Blocks(1),
        Stop::Blocks(spec.layers),
        Stop::Reduced,
        Stop::Post(spec.post_layers),
        Stop::Logits,
    ] {
        assert_eq!(
            run(&spec, &ckpt, stop, attention_head_dim),
            run(&spec, &ckpt, stop, unpadded),
            "{stop:?}"
        );
    }
}

#[test]
fn the_padded_program_has_padded_projections_and_the_unpadded_scale() {
    let (spec, _) = tiny();
    let lowered = lower(&spec, Stop::Logits).expect("a lowering");
    lowered.program.validate().expect("a valid program");
    let sdpa: Vec<&Sdpa> = lowered
        .program
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Sdpa(a) => Some(a),
            _ => None,
        })
        .collect();
    assert_eq!(sdpa.len(), spec.layers + spec.post_layers + 1);
    for a in &sdpa {
        assert_eq!(a.head_dim, 32);
        assert_eq!(a.q.c, a.heads * 32);
    }
    // The softmax scale is the model's head's, not the padded one's.
    assert_eq!(sdpa[0].scale, (spec.head_dim() as f32).powf(-0.5));
    assert_eq!(
        sdpa[spec.layers].scale,
        (spec.reducer_head_dim() as f32).powf(-0.5)
    );
}

#[test]
fn rows_and_columns_pad_each_head_with_zeros() {
    let pad = HeadPad {
        groups: 2,
        from: 2,
        to: 3,
    };
    let rows = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    // [groups * from][cols = 2] -> [groups * to][2]
    assert_eq!(
        weights::pad_rows(&rows, pad, 2),
        [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0]
    );
    // [rows = 2][groups * from = 4] -> [2][groups * to = 6]
    assert_eq!(
        weights::pad_cols(&rows, pad),
        [1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 5.0, 6.0, 0.0, 7.0, 8.0, 0.0]
    );
    let same = HeadPad {
        groups: 2,
        from: 2,
        to: 2,
    };
    assert_eq!(weights::pad_rows(&rows, same, 2), rows);
    assert_eq!(weights::pad_cols(&rows, same), rows);
}
