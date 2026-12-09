//! Every typed refusal: a manifest or spec the crate does not build, weights that are not the
//! manifest's, and input shapes that are not buckets.

mod common;

use std::fs;
use std::path::Path;

use ppocr_rs::graph::{lower_det, lower_rec};
use ppocr_rs::manifest::Manifest;
use ppocr_rs::tensors::{det_tensors, rec_tensors};
use ppocr_rs::weights::{self, LoadError};
use ppocr_rs::{DetSpec, RecSpec, SpecError};
use serde_json::{Value, json};

/// What is wrong with a spec, and the edit that makes it so.
type Case = (&'static str, Box<dyn FnOnce(&mut Value)>);

fn manifest_text(name: &str) -> Value {
    serde_json::from_str(
        &fs::read_to_string(common::dir(name).join("model.json")).expect("model.json"),
    )
    .expect("json")
}

fn parse(v: &Value) -> Result<Manifest, SpecError> {
    Manifest::parse(&v.to_string())
}

fn det_with(edit: impl FnOnce(&mut Value)) -> Result<DetSpec, SpecError> {
    let mut v = manifest_text("tiny_det");
    edit(&mut v["spec"]);
    DetSpec::from_manifest(&parse(&v)?)
}

fn rec_with(edit: impl FnOnce(&mut Value)) -> Result<RecSpec, SpecError> {
    let mut v = manifest_text("tiny_rec");
    edit(&mut v["spec"]);
    RecSpec::from_manifest(&parse(&v)?)
}

#[test]
fn the_fixtures_specs_are_read() {
    det_with(|_| {}).expect("the detector");
    rec_with(|_| {}).expect("the recogniser");
}

#[test]
fn a_manifest_of_another_model_or_unverified_is_refused() {
    let det = parse(&manifest_text("tiny_det")).expect("a manifest");
    assert!(matches!(
        RecSpec::from_manifest(&det),
        Err(SpecError::UnknownArchitecture(a)) if a == "ppocr_det"
    ));
    let mut v = manifest_text("tiny_det");
    v["architecture"] = json!("pe");
    assert!(matches!(parse(&v), Err(SpecError::UnknownArchitecture(a)) if a == "pe"));
    let mut v = manifest_text("tiny_det");
    v["verification"]["passed"] = json!(false);
    assert_eq!(parse(&v).err(), Some(SpecError::Unverified));
    assert!(matches!(
        Manifest::read(Path::new("/nonexistent/folder")),
        Err(SpecError::Manifest(_))
    ));
}

#[test]
fn a_detector_the_lowering_does_not_build_is_refused_by_name() {
    let spec = |m: &str| matches!(det_with(|s| s["kind"] = json!(m)), Err(SpecError::Spec(_)));
    assert!(spec("rec"));
    let cases: Vec<Case> = vec![
        ("an unknown attribute", Box::new(|s| s["extra"] = json!(1))),
        (
            "a block that does not follow the one before",
            Box::new(|s| s["blocks"][1]["c_in"] = json!(20)),
        ),
        (
            "a residual of unequal channels",
            Box::new(|s| s["blocks"][1]["residual"] = json!(true)),
        ),
        (
            "a stride of the recogniser",
            Box::new(|s| s["blocks"][1]["stride"] = json!([2, 1])),
        ),
        (
            "a tap that is not the last of its resolution",
            Box::new(|s| s["taps"] = json!([0, 1, 4, 6])),
        ),
        (
            "three feature levels",
            Box::new(|s| s["taps"] = json!([0, 2, 4])),
        ),
        (
            "another large kernel",
            Box::new(|s| s["neck"]["lk"] = json!(7)),
        ),
        (
            "other branch kernels",
            Box::new(|s| s["neck"]["ks"] = json!([5, 3])),
        ),
        (
            "an unaligned channel count",
            Box::new(|s| s["blocks"][0]["hidden"] = json!(18)),
        ),
        (
            "a squeeze-excite wider than its input",
            Box::new(|s| s["blocks"][0]["se"] = json!(16)),
        ),
        (
            "an input height",
            Box::new(|s| s["input_height"] = json!(48)),
        ),
    ];
    for (what, edit) in cases {
        assert!(det_with(edit).is_err(), "{what} was accepted");
    }
}

#[test]
fn a_recogniser_the_lowering_does_not_build_is_refused_by_name() {
    let cases: Vec<Case> = vec![
        ("an unknown attribute", Box::new(|s| s["extra"] = json!(1))),
        (
            "heads that do not divide the width",
            Box::new(|s| s["heads"] = json!(3)),
        ),
        ("no layers", Box::new(|s| s["layers"] = json!([]))),
        (
            "a stride of the detector",
            Box::new(|s| s["blocks"][1]["stride"] = json!([2, 2])),
        ),
        (
            "a body that leaves the wrong height",
            Box::new(|s| s["blocks"][3]["stride"] = json!([1, 1])),
        ),
        (
            "another input height",
            Box::new(|s| s["input_height"] = json!(32)),
        ),
        (
            "a hidden width of the wrong alignment",
            Box::new(|s| s["layers"][0]["hidden"] = json!(30)),
        ),
        ("no classes", Box::new(|s| s["classes"] = json!(0))),
    ];
    for (what, edit) in cases {
        assert!(rec_with(edit).is_err(), "{what} was accepted");
    }
}

#[test]
fn a_manifest_whose_tensors_are_not_the_architectures_is_refused_by_name() {
    let (_, spec, _) = common::tiny_det();
    let plan = det_tensors(&spec);
    let mut v = manifest_text("tiny_det");
    v["tensors"]["pre.weight"]["shape"] = json!([1, 2, 3, 4]);
    let manifest = parse(&v).expect("a manifest");
    let err = weights::read(&common::dir("tiny_det"), &manifest, &plan).expect_err("a wrong shape");
    assert!(
        matches!(&err, LoadError::Spec(SpecError::Tensors(m)) if m.contains("pre.weight")),
        "{err}"
    );
    let mut v = manifest_text("tiny_det");
    v["tensors"]
        .as_object_mut()
        .expect("a table")
        .remove("head.up2.bias");
    let err = weights::read(
        &common::dir("tiny_det"),
        &parse(&v).expect("a manifest"),
        &plan,
    )
    .expect_err("a missing tensor");
    assert!(
        matches!(&err, LoadError::Spec(SpecError::Tensors(m)) if m.contains("head.up2.bias")),
        "{err}"
    );
    let mut v = manifest_text("tiny_det");
    v["tensors"]["region.weight"] = v["tensors"]["pre.bias"].clone();
    let err = weights::read(
        &common::dir("tiny_det"),
        &parse(&v).expect("a manifest"),
        &plan,
    )
    .expect_err("an extra tensor");
    assert!(
        matches!(&err, LoadError::Spec(SpecError::Tensors(m)) if m.contains("region.weight")),
        "{err}"
    );
}

#[test]
fn a_weight_file_that_is_not_the_manifests_is_refused() {
    let (manifest, spec, _) = common::tiny_rec();
    let plan = rec_tensors(&spec);
    let folder = tempfile::tempdir().expect("a folder");
    let src = common::dir("tiny_rec").join("model.safetensors");
    // One flipped byte in the last tensor's data: the digest of that tensor no longer matches.
    let mut bytes = fs::read(&src).expect("the weights");
    let last = bytes.len() - 1;
    bytes[last] ^= 0x40;
    fs::write(folder.path().join(&manifest.file.name), &bytes).expect("a copy");
    let err = weights::read(folder.path(), &manifest, &plan).expect_err("a changed tensor");
    assert!(
        matches!(&err, LoadError::Tensor { reason, .. } if reason.contains("sha256")),
        "{err}"
    );
    // The untouched file loads.
    fs::copy(&src, folder.path().join(&manifest.file.name)).expect("a copy");
    weights::read(folder.path(), &manifest, &plan).expect("the file");
}

#[test]
fn an_input_that_is_not_a_bucket_is_refused_and_one_that_is_lowers() {
    let (_, det, _) = common::tiny_det();
    for hw in [(33, 64), (64, 0), (0, 64), (2048, 64), (64, 2016), (30, 64)] {
        assert!(
            matches!(lower_det(&det, hw), Err(SpecError::Shape(_))),
            "{hw:?}"
        );
    }
    lower_det(&det, (32, 1920)).expect("the widest");
    let (_, rec, _) = common::tiny_rec();
    for w in [0, 8, 15, 2049, 4096] {
        assert!(
            matches!(lower_rec(&rec, w), Err(SpecError::Shape(_))),
            "{w}"
        );
    }
    for w in [16, 17, 75, 2048] {
        lower_rec(&rec, w)
            .unwrap_or_else(|e| panic!("{w}: {e}"))
            .program
            .validate()
            .expect("valid");
    }
}

#[test]
fn a_host_run_refuses_an_empty_batch_and_an_input_of_the_wrong_size() {
    use ppocr_rs::exec::{HostSession, RunError};

    let (_, spec, ckpt) = common::tiny_det();
    let session =
        HostSession::new(lower_det(&spec, (64, 96)).expect("a bucket"), &ckpt).expect("a session");
    assert!(matches!(session.run(0, &[]), Err(RunError::EmptyBatch)));
    let wrong = vec![0_u8; 3 * 64 * 96 - 1];
    match session.run(1, &wrong) {
        Err(RunError::InputSize { got, want, .. }) => {
            assert_eq!((got, want), (3 * 64 * 96 - 1, 3 * 64 * 96));
        }
        other => panic!("expected InputSize, got {other:?}"),
    }
    assert!(session.run(1, &vec![0_u8; 3 * 64 * 96]).is_ok());
}
