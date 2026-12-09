//! A one-class model whose class tower keeps the width of the model it was trained from: the head's
//! hidden width is what the weights say (Ultralytics 8.4.220 `Detect.__init__` builds it from the class
//! count at construction, and a trained model that is given other classes keeps the tower it has), never
//! a formula of the class count.

mod common;

use common::{assert_close, bytes, wide_cls, wide_cls_dir, wide_cls_golden};
use yolors::SpecError;
use yolors::arch::{Spec, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::manifest::Manifest;
use yolors::reference::{Weights, forward};
use yolors::weights;

#[test]
fn the_class_tower_is_as_wide_as_the_weights_say() {
    let (manifest, spec) = wide_cls();
    assert_eq!(manifest.num_classes, 1);
    let plan = expected_tensors(&spec).expect("the tensors");
    assert_eq!(plan.len(), manifest.tensors.len());
    for w in &plan {
        assert_eq!(manifest.tensors[&w.name].shape, w.shape, "{}", w.name);
    }
    let tower = plan
        .iter()
        .find(|w| w.name.ends_with("one2one_cv3.0.0.1.conv.weight"))
        .expect("the class tower's first pointwise convolution");
    assert_eq!(
        tower.shape[0], 20,
        "the hidden width is the weights', not max(8, min(1, 100))"
    );
}

#[test]
fn the_wide_tower_runs_and_matches_pytorch() {
    let (manifest, spec) = wide_cls();
    let w = Weights::read(&wide_cls_dir().join("model.safetensors")).expect("weights");
    let gold = wide_cls_golden();
    let image = gold.get("small/input");
    let want = gold.get("small/rows");
    let rows = forward(&spec, &w, image).rows;
    assert_eq!(rows.shape, want.shape);
    assert_close("reference rows", &rows.data, &want.data, 2e-4);
    let plan = lower(&spec, (64, 64)).expect("lowering").weights;
    let loaded = weights::load(&wide_cls_dir(), &manifest, &plan).expect("verified weights");
    let (session, _) = HostSession::new(&spec, (64, 64), loaded).expect("a session");
    let found = session.run(image.shape[0], &bytes(image)).expect("a run");
    let k = want.shape[1];
    for (i, answer) in found.iter().enumerate() {
        let d = answer.detections().expect("a detector's answer");
        assert_eq!(d.rows.len(), k);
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
            &format!("image {i}"),
            &got,
            &want.data[i * k * 6..(i + 1) * k * 6],
            1e-4,
        );
    }
}

/// The fixture's manifest with the pointwise width of one class tower level changed.
fn manifest_with_level_width(level: &str, width: u64) -> Manifest {
    let text = std::fs::read_to_string(wide_cls_dir().join("model.json")).expect("model.json");
    let mut json: serde_json::Value = serde_json::from_str(&text).expect("json");
    let head = json["spec"]["layers"]
        .as_array_mut()
        .and_then(|layers| layers.last_mut())
        .expect("the head");
    head["children"]["one2one_cv3"]["children"][level]["children"]["0"]["children"]["1"]["attrs"]
        ["c2"] = width.into();
    Manifest::parse(&json.to_string()).expect("a manifest")
}

#[test]
fn class_towers_of_different_widths_are_refused() {
    let manifest = manifest_with_level_width("1", 24);
    let error = Spec::from_manifest(&manifest).expect_err("towers of two widths");
    assert!(
        matches!(&error, SpecError::BadArguments { reason, .. } if reason.contains("hidden width")),
        "{error:?}"
    );
}
