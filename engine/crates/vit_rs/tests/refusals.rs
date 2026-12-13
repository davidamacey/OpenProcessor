//! Every typed refusal: a manifest, a spec or a weight file that is not a model this crate builds.

mod common;

use common::{tiny, tiny_dir};
use vit_rs::SpecError;
use vit_rs::arch::{PeSpec, Stop, expected_tensors, lower};
use vit_rs::manifest::Manifest;
use vit_rs::weights::{self, LoadError};

fn manifest_text() -> serde_json::Value {
    serde_json::from_str(
        &std::fs::read_to_string(tiny_dir().join("model.json")).expect("model.json"),
    )
    .expect("json")
}

fn spec_with(edit: impl FnOnce(&mut serde_json::Value)) -> Result<PeSpec, SpecError> {
    let mut json = manifest_text();
    edit(&mut json["spec"]);
    PeSpec::from_manifest(&Manifest::parse(&json.to_string()).expect("a manifest"))
}

#[test]
fn a_manifest_of_another_family_or_an_unverified_one_is_refused() {
    let mut json = manifest_text();
    json["architecture"] = "yolo26".into();
    assert!(matches!(
        Manifest::parse(&json.to_string()),
        Err(SpecError::UnknownArchitecture(name)) if name == "yolo26"
    ));
    let mut json = manifest_text();
    json["verification"]["passed"] = false.into();
    assert_eq!(
        Manifest::parse(&json.to_string()),
        Err(SpecError::Unverified)
    );
    assert!(matches!(Manifest::parse("{"), Err(SpecError::Manifest(_))));
}

#[test]
fn forms_of_the_model_that_are_not_built_are_refused_by_name() {
    for (what, edit) in [
        (
            "no class token",
            ("use_cls_token", serde_json::Value::Bool(false)),
        ),
        ("no rotary", ("use_rope2d", serde_json::Value::Bool(false))),
        ("token pooling", ("pool_type", "tok".into())),
        ("layer scale", ("ls_init_value", 1e-5.into())),
    ] {
        let error = spec_with(|s| s[edit.0] = edit.1.clone()).expect_err(what);
        assert!(matches!(error, SpecError::NotBuilt(_)), "{what}: {error}");
    }
}

#[test]
fn a_geometry_the_kernels_do_not_take_is_refused() {
    // 160-wide heads are past the attention kernel's 128; a bucket must be a whole number of patches.
    for (what, edit) in [
        ("head width", ("heads", 1.into())),
        ("pooling heads", ("pool_heads", 3.into())),
        ("buckets", ("buckets", serde_json::json!([32, 30]))),
        ("unknown field", ("surprise", 1.into())),
    ] {
        let error = spec_with(|s| {
            if edit.0 == "heads" {
                s["width"] = 160.into();
            }
            s[edit.0] = edit.1.clone();
        })
        .expect_err(what);
        assert!(matches!(error, SpecError::Spec(_)), "{what}: {error}");
    }
}

#[test]
fn a_size_outside_the_buckets_is_refused() {
    let (_, spec, _) = tiny();
    for size in [0, 16, 28, 33, 64] {
        assert!(
            matches!(
                lower(&spec, (size, size), Stop::Embedding),
                Err(SpecError::UnsupportedBucket { .. })
            ),
            "{size}"
        );
    }
    assert!(matches!(
        lower(&spec, (32, 32), Stop::Blocks(3)),
        Err(SpecError::Spec(_))
    ));
}

#[test]
fn a_tensor_table_that_is_not_the_architectures_is_refused() {
    let (manifest, spec, _) = tiny();
    let plan = expected_tensors(&spec);
    let mut missing = manifest.clone();
    missing.tensors.remove("proj");
    let mut extra = manifest.clone();
    extra.tensors.insert(
        "text_projection".to_owned(),
        manifest.tensors["proj"].clone(),
    );
    let mut shape = manifest.clone();
    shape.tensors.get_mut("proj").expect("proj").shape = vec![80, 128];
    let mut half = manifest;
    half.tensors.get_mut("proj").expect("proj").precision = "fp16".to_owned();
    for (what, bad, fragment) in [
        ("missing", missing, "`proj` is missing"),
        ("extra", extra, "`text_projection` is in the manifest"),
        ("shape", shape, "`proj` has shape"),
        ("precision", half, "not fp32"),
    ] {
        let error = weights::read(&tiny_dir(), &bad, &plan).expect_err(what);
        assert!(error.to_string().contains(fragment), "{what}: {error}");
    }
}

#[test]
fn a_corrupted_tensor_is_refused_naming_both_digests() {
    let (manifest, spec, _) = tiny();
    let dir = tempfile::tempdir().expect("a folder");
    let mut bytes = std::fs::read(tiny_dir().join("model.safetensors")).expect("the weights");
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    std::fs::write(dir.path().join("model.safetensors"), bytes).expect("a corrupted copy");
    let error = weights::read(dir.path(), &manifest, &expected_tensors(&spec))
        .expect_err("a hash mismatch");
    assert!(
        matches!(&error, LoadError::Tensor { reason, .. } if reason.contains("manifest declares sha256")),
        "{error}"
    );
}
