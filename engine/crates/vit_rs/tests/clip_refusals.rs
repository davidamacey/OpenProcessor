//! Every typed refusal of the CLIP-family towers: a manifest, a spec, a weight file or an input
//! that is not one this crate builds.

mod common;

use common::{Golden, fixture};
use vit_rs::SpecError;
use vit_rs::arch::PeSpec;
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::{self, MciSpec};
use vit_rs::reference::ReferenceError;
use vit_rs::text::{self, TextError, TextSpec};
use vit_rs::weights::{self, LoadError};

fn manifest_json(folder: &str) -> serde_json::Value {
    serde_json::from_str(
        &std::fs::read_to_string(fixture(folder).join("model.json")).expect("model.json"),
    )
    .expect("json")
}

fn mci_with(edit: impl FnOnce(&mut serde_json::Value)) -> Result<MciSpec, SpecError> {
    let mut json = manifest_json("tiny_mci");
    edit(&mut json["spec"]);
    MciSpec::from_manifest(&Manifest::parse(&json.to_string()).expect("a manifest"))
}

fn text_with(edit: impl FnOnce(&mut serde_json::Value)) -> Result<TextSpec, SpecError> {
    let mut json = manifest_json("tiny_pe_text");
    edit(&mut json["spec"]);
    TextSpec::from_manifest(&Manifest::parse(&json.to_string()).expect("a manifest"))
}

#[test]
fn a_manifest_of_another_family_is_refused_by_every_reader() {
    let mci = Manifest::read(&fixture("tiny_mci")).expect("manifest");
    let text = Manifest::read(&fixture("tiny_mc_text")).expect("manifest");
    assert!(
        matches!(PeSpec::from_manifest(&mci), Err(SpecError::UnknownArchitecture(n)) if n == "mobileclip")
    );
    assert!(
        matches!(TextSpec::from_manifest(&mci), Err(SpecError::UnknownArchitecture(n)) if n == "mobileclip")
    );
    assert!(
        matches!(MciSpec::from_manifest(&text), Err(SpecError::UnknownArchitecture(n)) if n == "clip_text")
    );
    assert!(
        matches!(PeSpec::from_manifest(&text), Err(SpecError::UnknownArchitecture(n)) if n == "clip_text")
    );
}

#[test]
fn an_unknown_or_unverified_manifest_is_refused() {
    let mut json = manifest_json("tiny_mci");
    json["architecture"] = "yolo26".into();
    assert!(matches!(
        Manifest::parse(&json.to_string()),
        Err(SpecError::UnknownArchitecture(n)) if n == "yolo26"
    ));
    let mut json = manifest_json("tiny_mci");
    json["verification"]["passed"] = false.into();
    assert_eq!(
        Manifest::parse(&json.to_string()),
        Err(SpecError::Unverified)
    );
}

#[test]
fn forms_of_the_image_tower_that_are_not_built_are_refused_by_name() {
    for (what, edit) in [
        (
            "another input scale",
            ("input_scale", serde_json::json!(127.5)),
        ),
        (
            "an unknown mixer",
            (
                "token_mixers",
                serde_json::json!(["repmixer", "repmixer", "repmixer", "conv"]),
            ),
        ),
    ] {
        let error = mci_with(|s| s[edit.0] = edit.1.clone()).expect_err(what);
        assert!(matches!(error, SpecError::NotBuilt(_)), "{what}: {error}");
    }
}

#[test]
fn an_inconsistent_image_spec_is_refused() {
    for (what, edit) in [
        (
            "a stage count that disagrees",
            ("embed_dims", serde_json::json!([8, 16, 32])),
        ),
        ("an even kernel", ("ffn_kernel", serde_json::json!(6))),
        ("a head of 48 channels", ("head_dim", serde_json::json!(48))),
        (
            "a squeezed first stage",
            (
                "se_downsamples",
                serde_json::json!([true, false, true, true]),
            ),
        ),
        ("two buckets", ("buckets", serde_json::json!([96, 64]))),
        (
            "a fractional head width",
            ("head_ratio", serde_json::json!(2.3)),
        ),
    ] {
        let error = mci_with(|s| s[edit.0] = edit.1.clone()).expect_err(what);
        assert!(matches!(error, SpecError::Spec(_)), "{what}: {error}");
    }
    assert!(matches!(
        mci_with(|s| s["surprise"] = 1.into()),
        Err(SpecError::Spec(_))
    ));
}

#[test]
fn forms_and_geometries_of_the_text_tower_that_are_not_built_are_refused() {
    let error = text_with(|s| s["pool_type"] = "first".into()).expect_err("pool");
    assert!(matches!(error, SpecError::NotBuilt(_)), "{error}");
    // The attention kernel takes a head of 1 to 128 channels; 160 is past it.
    let error = text_with(|s| {
        s["width"] = 160.into();
        s["heads"] = 1.into();
    })
    .expect_err("a head of 160 channels");
    assert!(
        matches!(&error, SpecError::Spec(m) if m.contains("head width")),
        "{error}"
    );
    for (what, edit) in [
        ("no layers", ("layers", serde_json::json!(0))),
        ("a fractional MLP", ("mlp_ratio", serde_json::json!(2.3))),
    ] {
        let error = text_with(|s| s[edit.0] = edit.1.clone()).expect_err(what);
        assert!(matches!(error, SpecError::Spec(_)), "{what}: {error}");
    }
}

#[test]
fn a_planted_wrong_tensor_or_a_changed_file_is_refused_at_load() {
    let dir = fixture("tiny_pe_text");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = TextSpec::from_manifest(&manifest).expect("spec");
    // A manifest that lists another digest for a tensor.
    let mut json = manifest_json("tiny_pe_text");
    json["tensors"]["text_projection"]["sha256"] = "0".repeat(64).into();
    let planted = Manifest::parse(&json.to_string()).expect("manifest");
    let error = weights::read(&dir, &planted, &text::expected_tensors(&spec)).expect_err("digest");
    assert!(
        matches!(&error, LoadError::Tensor { name, .. } if name == "text_projection"),
        "{error}"
    );
    // A manifest that lists a tensor with another shape.
    let mut json = manifest_json("tiny_pe_text");
    json["tensors"]["text_projection"]["shape"] = serde_json::json!([1, 1]);
    let planted = Manifest::parse(&json.to_string()).expect("manifest");
    assert!(weights::read(&dir, &planted, &text::expected_tensors(&spec)).is_err());
    // An image tower whose manifest lacks a squeeze block cannot name its tensors.
    let mut json = manifest_json("tiny_mci");
    json["tensors"]
        .as_object_mut()
        .expect("table")
        .remove("head.se.reduce.weight");
    let planted = Manifest::parse(&json.to_string()).expect("manifest");
    let spec = MciSpec::from_manifest(&planted).expect("spec");
    assert!(matches!(
        mobileclip::expected_tensors(&spec, &planted),
        Err(SpecError::Tensors(_))
    ));
}

#[test]
fn an_image_of_the_wrong_size_is_refused() {
    let (spec, ckpt) = {
        let dir = fixture("tiny_mci");
        let manifest = Manifest::read(&dir).expect("manifest");
        let spec = MciSpec::from_manifest(&manifest).expect("spec");
        let plan = mobileclip::expected_tensors(&spec, &manifest).expect("plan");
        let ckpt = weights::read(&dir, &manifest, &plan).expect("weights");
        (spec, ckpt)
    };
    assert!(matches!(
        mobileclip::forward(&spec, &ckpt, &[0u8; 10]),
        Err(ReferenceError::Image { hw: (96, 96), .. })
    ));
}

#[test]
fn text_inputs_the_towers_do_not_serve_are_refused() {
    for (folder, fixed) in [("tiny_mc_text", true), ("tiny_pe_text", false)] {
        let dir = fixture(folder);
        let manifest = Manifest::read(&dir).expect("manifest");
        let spec = TextSpec::from_manifest(&manifest).expect("spec");
        let ckpt = weights::read(&dir, &manifest, &text::expected_tensors(&spec)).expect("weights");
        let ids = Golden::open(&dir).i64s("row0.ids");
        assert!(matches!(
            text::forward(&spec, &ckpt, &[]),
            Err(TextError::Length { got: 0, .. })
        ));
        let too_long = vec![1; spec.context_length + 1];
        assert!(matches!(
            text::forward(&spec, &ckpt, &too_long),
            Err(TextError::Length { .. })
        ));
        let mut outside = ids.clone();
        outside[1] = i64::try_from(spec.vocab_size).expect("vocab");
        assert!(matches!(
            text::forward(&spec, &ckpt, &outside),
            Err(TextError::TokenOutOfRange { at: 1, .. })
        ));
        outside[1] = -1;
        assert!(matches!(
            text::forward(&spec, &ckpt, &outside),
            Err(TextError::TokenOutOfRange { .. })
        ));
        let short = &ids[..=text::eot_position(&ids)];
        let result = text::forward(&spec, &ckpt, short);
        if fixed {
            assert!(
                matches!(result, Err(TextError::FixedLength { .. })),
                "{folder}"
            );
        } else {
            assert!(
                result.is_ok(),
                "{folder}: a variable-length tower serves a short row"
            );
        }
    }
}
