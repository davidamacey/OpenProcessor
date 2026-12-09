//! The tiny YOLO26 model of the fixtures against `PyTorch` and against itself: the architecture's
//! tensors are the `PyTorch` model's, the FP32 reference matches `PyTorch` layer by layer and in the
//! final rows, the lowered program on the host runner matches the reference, a corrupted tensor is
//! refused by its hash, and an image gives the same bits alone or in a batch (BI-1).

mod common;

use common::{assert_close, assert_same_rows, bytes, golden, tiny, tiny_dir};
use yolors::arch::{WeightPlan, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::reference::{Weights, forward};
use yolors::weights::{self, LoadError};

fn weights_of(plan: &[WeightPlan]) -> (yolors::manifest::Manifest, Vec<Vec<f32>>) {
    let (manifest, _) = tiny();
    let loaded = weights::load(&tiny_dir(), &manifest, plan).expect("verified weights");
    (manifest, loaded)
}

#[test]
fn the_architecture_needs_exactly_the_tensors_of_the_pytorch_model() {
    let (manifest, spec) = tiny();
    let plan = expected_tensors(&spec).expect("the tensors");
    assert_eq!(plan.len(), manifest.tensors.len());
    for w in &plan {
        assert_eq!(manifest.tensors[&w.name].shape, w.shape, "{}", w.name);
    }
}

#[test]
fn the_reference_matches_pytorch_layer_by_layer_and_in_the_rows() {
    let (_, spec) = tiny();
    let w = Weights::read(&tiny_dir().join("model.safetensors")).expect("weights");
    let gold = golden();
    for name in ["small", "big"] {
        let image = gold.get(&format!("{name}/input"));
        let out = forward(&spec, &w, image);
        if name == "small" {
            for (i, layer) in out.layers.iter().enumerate() {
                assert_close(
                    &format!("layer {i}"),
                    &layer.data,
                    &gold.get(&format!("small/layer.{i}")).data,
                    2e-4,
                );
            }
        }
        assert_close(
            &format!("{name} boxes"),
            &out.boxes.data,
            &gold.get(&format!("{name}/head.boxes")).data,
            2e-4,
        );
        assert_close(
            &format!("{name} logits"),
            &out.logits.data,
            &gold.get(&format!("{name}/head.logits")).data,
            2e-4,
        );
        let want = gold.get(&format!("{name}/rows"));
        assert_eq!(out.rows.shape, want.shape, "{name} rows");
        let per = want.shape[1] * 6;
        for (i, (g, w)) in out
            .rows
            .data
            .chunks(per)
            .zip(want.data.chunks(per))
            .enumerate()
        {
            assert_same_rows(&format!("{name} image {i} rows"), g, w);
        }
    }
}

#[test]
fn the_lowered_program_on_the_host_matches_the_reference_rows() {
    let (_, spec) = tiny();
    let w = Weights::read(&tiny_dir().join("model.safetensors")).expect("weights");
    let gold = golden();
    for (name, hw) in [("small", (64, 64)), ("big", (160, 160))] {
        let image = gold.get(&format!("{name}/input"));
        let plan = lower(&spec, hw).expect("lowering").weights;
        let (_, loaded) = weights_of(&plan);
        let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
        let n = image.shape[0];
        let found = session.run(n, &bytes(image)).expect("a run");
        let want = forward(&spec, &w, image).rows;
        let k = want.shape[1];
        for (i, answer) in found.iter().enumerate() {
            let d = answer.detections().expect("a detector's answer");
            assert_eq!(d.rows.len(), k, "{name}: rows of image {i}");
            let got: Vec<f32> = d
                .rows
                .iter()
                .flat_map(|r| {
                    [
                        r.bbox[0],
                        r.bbox[1],
                        r.bbox[2],
                        r.bbox[3],
                        r.score,
                        r.class as f32,
                    ]
                })
                .collect();
            assert_close(
                &format!("{name} image {i}"),
                &got,
                &want.data[i * k * 6..(i + 1) * k * 6],
                1e-4,
            );
        }
    }
}

#[test]
fn an_image_alone_or_in_a_batch_gives_the_same_bits() {
    let (_, spec) = tiny();
    let gold = golden();
    let image = gold.get("small/input");
    let plan = lower(&spec, (64, 64)).expect("lowering").weights;
    let (_, loaded) = weights_of(&plan);
    let (session, _) = HostSession::new(&spec, (64, 64), loaded).expect("a session");
    let all = bytes(image);
    let together = session.run(2, &all).expect("a batch");
    let alone = session.run(1, &all[..all.len() / 2]).expect("one image");
    let (together, alone) = (
        together[0].detections().expect("a detector's answer"),
        alone[0].detections().expect("a detector's answer"),
    );
    assert_eq!(together.rows.len(), alone.rows.len());
    for (a, b) in together.rows.iter().zip(&alone.rows) {
        assert_eq!(a.bbox.map(f32::to_bits), b.bbox.map(f32::to_bits));
        assert_eq!((a.score.to_bits(), a.class), (b.score.to_bits(), b.class));
    }
}

#[test]
fn a_corrupted_tensor_is_refused_naming_both_digests() {
    let (manifest, spec) = tiny();
    let plan = expected_tensors(&spec).expect("the tensors");
    let dir = tempfile::tempdir().expect("a folder");
    let mut bytes = std::fs::read(tiny_dir().join("model.safetensors")).expect("the weights");
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    std::fs::write(dir.path().join("model.safetensors"), bytes).expect("a corrupted copy");
    let error = weights::load(dir.path(), &manifest, &plan).expect_err("a hash mismatch");
    assert!(
        matches!(&error, LoadError::Tensor { reason, .. } if reason.contains("manifest declares sha256")),
        "{error}"
    );
}
