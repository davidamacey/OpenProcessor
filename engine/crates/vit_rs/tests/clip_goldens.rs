//! The converted CLIP-family towers against `PyTorch`, stage by stage, on the committed synthetic
//! fixtures (`tests/fixtures/make_clip_fixtures.py`).
//!
//! The goldens come from the source library's own *unfolded* model (batch norms, layer scales and
//! the reparameterisable branches all in place), the reference runs the folded tensors the
//! converter wrote: agreement at every stage is the proof that the folds are exact.

mod common;

use common::{Golden, assert_close, fixture};
use vit_rs::arch::tensors::check_manifest;
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::{self, MciSpec};
use vit_rs::text::{self, TextSpec};
use vit_rs::weights::{self, Checkpoint};

const TOL: f32 = 1e-4;

fn image_tower() -> (MciSpec, Checkpoint) {
    let dir = fixture("tiny_mci");
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = MciSpec::from_manifest(&manifest).expect("spec");
    let plan = mobileclip::expected_tensors(&spec, &manifest).expect("tensors");
    check_manifest(&manifest, &plan).expect("the manifest holds exactly the tensors");
    (
        spec,
        weights::read(&dir, &manifest, &plan).expect("weights"),
    )
}

fn text_tower(folder: &str) -> (TextSpec, Checkpoint) {
    let dir = fixture(folder);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = TextSpec::from_manifest(&manifest).expect("spec");
    let plan = text::expected_tensors(&spec);
    (
        spec,
        weights::read(&dir, &manifest, &plan).expect("weights"),
    )
}

#[test]
fn the_image_tower_matches_pytorch_at_every_stage_of_both_images() {
    let (spec, ckpt) = image_tower();
    let golden = Golden::open(&fixture("tiny_mci"));
    for image in ["img0", "img1"] {
        let got = mobileclip::forward(&spec, &ckpt, &golden.u8s(&format!("{image}.pixels")))
            .expect("a forward pass");
        // stem, a position encoding, four stages, three downsamplings, the head.
        assert_eq!(got.stages.len(), 1 + 1 + 4 + 3 + 1);
        for (name, values) in &got.stages {
            assert_close(name, values, &golden.f32s(&format!("{image}.{name}")), TOL);
        }
        assert_close(
            "pooled",
            &got.pooled,
            &golden.f32s(&format!("{image}.pooled")),
            TOL,
        );
        assert_close(
            "projected",
            &got.projected,
            &golden.f32s(&format!("{image}.projected")),
            TOL,
        );
        assert_close(
            "embedding",
            &got.embedding,
            &golden.f32s(&format!("{image}.embedding")),
            TOL,
        );
        let norm: f32 = got.embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "the embedding is unit length, got {norm}"
        );
    }
}

#[test]
fn the_two_images_make_different_stages() {
    // The tiny random tower's deep stages are nearly input-independent by construction (a
    // random network averages its input away); the early stages are not, which keeps the
    // golden comparison from passing on a constant.
    let (spec, ckpt) = image_tower();
    let golden = Golden::open(&fixture("tiny_mci"));
    let one = mobileclip::forward(&spec, &ckpt, &golden.u8s("img0.pixels")).expect("pass");
    let two = mobileclip::forward(&spec, &ckpt, &golden.u8s("img1.pixels")).expect("pass");
    for name in ["stem", "stage0", "stage1"] {
        let (a, b) = (
            one.stage(name).expect("stage"),
            two.stage(name).expect("stage"),
        );
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let gap = a
            .iter()
            .zip(b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            gap > 0.01 * scale,
            "{name}: the images must not collapse ({gap} of {scale})"
        );
    }
}

#[test]
fn each_text_tower_matches_pytorch_at_every_stage_of_both_rows() {
    for folder in ["tiny_mc_text", "tiny_pe_text"] {
        let (spec, ckpt) = text_tower(folder);
        let golden = Golden::open(&fixture(folder));
        for row in ["row0", "row1"] {
            let ids = golden.i64s(&format!("{row}.ids"));
            let got = text::forward(&spec, &ckpt, &ids).expect("a forward pass");
            let what = |stage: &str| format!("{folder} {row} {stage}");
            assert_close(
                &what("embedded"),
                &got.embedded,
                &golden.f32s(&format!("{row}.embedded")),
                TOL,
            );
            assert_eq!(got.blocks.len(), spec.layers);
            for (i, block) in got.blocks.iter().enumerate() {
                assert_close(
                    &what(&format!("block.{i}")),
                    block,
                    &golden.f32s(&format!("{row}.block.{i}")),
                    TOL,
                );
            }
            assert_close(
                &what("normed"),
                &got.normed,
                &golden.f32s(&format!("{row}.normed")),
                TOL,
            );
            assert_close(
                &what("pooled"),
                &got.pooled,
                &golden.f32s(&format!("{row}.pooled")),
                TOL,
            );
            assert_close(
                &what("embedding"),
                &got.embedding,
                &golden.f32s(&format!("{row}.embedding")),
                TOL,
            );
        }
    }
}

/// A row that differs from `ids` only after position `from`, with ids that stay in the vocabulary
/// and below the end-of-text id.
fn changed_after(ids: &[i64], from: usize) -> Vec<i64> {
    let mut out = ids.to_vec();
    for (i, id) in out.iter_mut().enumerate().skip(from) {
        if *id != 0 && i != text::eot_position(ids) {
            *id = (*id % 7) + 1;
        }
    }
    out
}

#[test]
fn a_causal_tower_ignores_later_tokens_and_a_non_causal_one_does_not() {
    let pos = 2;
    let width_of = |spec: &TextSpec| spec.width;
    let (spec, ckpt) = text_tower("tiny_pe_text");
    let ids = Golden::open(&fixture("tiny_pe_text")).i64s("row0.ids");
    let other = changed_after(&ids, pos + 1);
    assert_ne!(ids, other);
    let (a, b) = (
        text::forward(&spec, &ckpt, &ids).expect("pass").blocks,
        text::forward(&spec, &ckpt, &other).expect("pass").blocks,
    );
    let w = width_of(&spec);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(
            x[..(pos + 1) * w],
            y[..(pos + 1) * w],
            "rows up to {pos} are causal"
        );
        assert_ne!(
            x[(pos + 1) * w..],
            y[(pos + 1) * w..],
            "later rows see their own tokens"
        );
    }
    let (spec, ckpt) = text_tower("tiny_mc_text");
    let ids = Golden::open(&fixture("tiny_mc_text")).i64s("row0.ids");
    let other = changed_after(&ids, pos + 1);
    let (a, b) = (
        text::forward(&spec, &ckpt, &ids).expect("pass").blocks,
        text::forward(&spec, &ckpt, &other).expect("pass").blocks,
    );
    assert_ne!(
        a[0][..pos * spec.width],
        b[0][..pos * spec.width],
        "no mask: early rows see later tokens"
    );
}

#[test]
fn the_pooled_row_is_the_end_of_text_token() {
    let (spec, ckpt) = text_tower("tiny_pe_text");
    let ids = Golden::open(&fixture("tiny_pe_text")).i64s("row0.ids");
    let eot = text::eot_position(&ids);
    assert_eq!(ids[eot], i64::try_from(spec.vocab_size).expect("vocab") - 1);
    let got = text::forward(&spec, &ckpt, &ids).expect("pass");
    let w = spec.width;
    let manual: Vec<f32> = (0..spec.output_dim)
        .map(|o| {
            (0..w)
                .map(|c| {
                    got.normed[eot * w + c]
                        * ckpt.get("text_projection").expect("t")[c * spec.output_dim + o]
                })
                .sum()
        })
        .collect();
    assert_close("pooled", &got.pooled, &manual, 1e-5);
}
