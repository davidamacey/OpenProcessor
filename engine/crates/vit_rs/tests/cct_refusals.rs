//! Every typed refusal of the reader: a manifest, a spec, a weight file, a stop or an answer that is
//! not what this crate builds.

mod cct_common;
mod common;

use cct_common::{cct_dir, tiny_cct};
use vit_rs::SpecError;
use vit_rs::arch::PeSpec;
use vit_rs::cct::exec::HostSession;
use vit_rs::cct::{CctSpec, DecodeError, Read, Stop, expected_tensors, lower, read};
use vit_rs::exec::RunError;
use vit_rs::manifest::Manifest;
use vit_rs::weights::{self, LoadError};

fn manifest_json() -> serde_json::Value {
    serde_json::from_str(
        &std::fs::read_to_string(cct_dir().join("model.json")).expect("model.json"),
    )
    .expect("json")
}

fn spec_with(edit: impl FnOnce(&mut serde_json::Value)) -> Result<CctSpec, SpecError> {
    let mut json = manifest_json();
    edit(&mut json);
    CctSpec::from_manifest(&Manifest::parse(&json.to_string()).expect("a manifest"))
}

#[test]
fn a_manifest_of_another_family_is_refused_by_each_family() {
    let manifest = Manifest::read(&cct_dir()).expect("the fixture");
    let pe = PeSpec::from_manifest(&manifest).expect_err("not a PE model");
    assert!(matches!(pe, SpecError::UnknownArchitecture(name) if name == "cct"));
    let mut json = manifest_json();
    json["architecture"] = "pe".into();
    let as_pe = Manifest::parse(&json.to_string()).expect("a pe manifest");
    assert!(matches!(
        CctSpec::from_manifest(&as_pe),
        Err(SpecError::UnknownArchitecture(name)) if name == "pe"
    ));
    json["architecture"] = "resnet".into();
    assert!(matches!(
        Manifest::parse(&json.to_string()),
        Err(SpecError::UnknownArchitecture(name)) if name == "resnet"
    ));
    json["architecture"] = "cct".into();
    json["verification"]["passed"] = false.into();
    assert_eq!(
        Manifest::parse(&json.to_string()),
        Err(SpecError::Unverified)
    );
}

#[test]
fn a_geometry_or_a_class_table_the_reader_does_not_build_is_refused() {
    type Edit = fn(&mut serde_json::Value);
    let cases: [(&str, Edit); 12] = [
        ("input not a multiple of 4", |j| {
            j["spec"]["input_height"] = 18.into();
        }),
        ("grid that is not the quarter", |j| {
            j["spec"]["grid_width"] = 7.into();
        }),
        ("tokens that are not the grid", |j| {
            j["spec"]["tokens"] = 33.into();
        }),
        ("heads that do not divide the width", |j| {
            j["spec"]["heads"] = 5.into();
        }),
        ("reducer heads of zero", |j| {
            j["spec"]["reducer_heads"] = 0.into();
        }),
        ("a head past the kernel's 128", |j| {
            j["spec"]["width"] = 400.into();
            j["spec"]["heads"] = 2.into();
        }),
        ("grayscale", |j| j["spec"]["input_channels"] = 1.into()),
        ("a stem of three layers", |j| {
            j["spec"]["stem_channels"] = serde_json::json!([4, 6, 8]);
        }),
        ("a patch of three", |j| j["spec"]["patch"] = 3.into()),
        ("an unknown field", |j| j["spec"]["surprise"] = 1.into()),
        ("a pad character outside the classes", |j| {
            j["spec"]["pad_char"] = "Z".into();
        }),
        ("repeated class names", |j| j["class_names"][1] = "0".into()),
    ];
    for (what, edit) in cases {
        let error = spec_with(edit).expect_err(what);
        assert!(
            matches!(error, SpecError::Spec(_) | SpecError::NotBuilt(_)),
            "{what}: {error}"
        );
    }
    let few = spec_with(|j| {
        j["class_names"].as_array_mut().expect("names").pop();
    })
    .expect_err("one name short");
    assert!(matches!(few, SpecError::Spec(_)), "{few}");
    let long = spec_with(|j| j["class_names"][2] = "AB".into()).expect_err("two characters");
    assert!(matches!(long, SpecError::Spec(_)), "{long}");
}

#[test]
fn a_stop_past_the_blocks_is_refused() {
    let (_, spec, _) = tiny_cct();
    assert!(matches!(
        lower(&spec, Stop::Blocks(spec.layers + 1)),
        Err(SpecError::Spec(_))
    ));
    assert!(matches!(
        lower(&spec, Stop::Post(spec.post_layers + 1)),
        Err(SpecError::Spec(_))
    ));
    lower(&spec, Stop::Blocks(0)).expect("a stop before the first block");
}

#[test]
fn a_tensor_table_that_is_not_the_architectures_is_refused() {
    let (manifest, spec, _) = tiny_cct();
    let plan = expected_tensors(&spec);
    let mut missing = manifest.clone();
    missing.tensors.remove("pos_embed");
    let mut extra = manifest.clone();
    extra.tensors.insert(
        "region.weight".to_owned(),
        manifest.tensors["pos_embed"].clone(),
    );
    let mut shape = manifest.clone();
    shape.tensors.get_mut("head.weight").expect("head").shape = vec![3, 3];
    let mut half = manifest;
    half.tensors.get_mut("pos_embed").expect("pos").precision = "fp16".to_owned();
    for (what, bad, fragment) in [
        ("missing", missing, "`pos_embed` is missing"),
        ("extra", extra, "`region.weight` is in the manifest"),
        ("shape", shape, "`head.weight` has shape"),
        ("precision", half, "not fp32"),
    ] {
        let error = weights::read(&cct_dir(), &bad, &plan).expect_err(what);
        assert!(error.to_string().contains(fragment), "{what}: {error}");
    }
}

#[test]
fn a_corrupted_tensor_is_refused_naming_both_digests() {
    let (manifest, spec, _) = tiny_cct();
    let dir = tempfile::tempdir().expect("a folder");
    let mut bytes = std::fs::read(cct_dir().join("model.safetensors")).expect("the weights");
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

#[test]
fn a_session_refuses_an_empty_batch_an_input_of_the_wrong_size_and_a_read_before_the_logits() {
    let (_, spec, ckpt) = tiny_cct();
    let session = HostSession::new(&spec, &ckpt, Stop::Logits).expect("a session");
    assert!(matches!(session.run(0, &[]), Err(RunError::EmptyBatch)));
    assert!(matches!(session.run(1, &[0; 5]), Err(RunError::Host(_))));
    let stem = HostSession::new(&spec, &ckpt, Stop::Stem).expect("a session");
    let crop = vec![0; 3 * spec.input_height * spec.input_width];
    assert!(matches!(stem.read(1, &crop), Err(RunError::NotLogits)));
}

#[test]
fn an_answer_that_cannot_be_decoded_is_refused() {
    assert!(matches!(
        read(&[0.0; 7], 3),
        Err(DecodeError::Shape { len: 7, classes: 3 })
    ));
    assert!(matches!(read(&[], 3), Err(DecodeError::Shape { .. })));
    assert!(matches!(
        read(&[1.0, 2.0], 0),
        Err(DecodeError::Shape { .. })
    ));
    assert!(matches!(
        read(&[1.0, f32::NAN, 0.0], 3),
        Err(DecodeError::NotFinite)
    ));
    assert!(matches!(
        read(&[1.0, f32::INFINITY, 0.0], 3),
        Err(DecodeError::NotFinite)
    ));
    let alphabet: Vec<String> = ["A", "B", "_"].map(str::to_owned).to_vec();
    let bad = Read {
        indices: vec![0, 3],
        scores: vec![1.0, 1.0],
    };
    assert!(matches!(
        bad.text(&alphabet, "_"),
        Err(DecodeError::Class {
            class: 3,
            classes: 3
        })
    ));
    let negative = Read {
        indices: vec![-1],
        scores: vec![1.0],
    };
    assert!(matches!(
        negative.text(&alphabet, "_"),
        Err(DecodeError::Class { class: -1, .. })
    ));
}

#[test]
fn the_first_maximum_wins_a_tie_and_the_pad_is_dropped_wherever_it_stands() {
    let answer = read(
        &[
            2.0, 2.0, 0.0, /* slot 2 */ 0.0, 0.0, 5.0, /* slot 3 */ 1.0, 0.0, 0.0,
        ],
        3,
    )
    .expect("a read");
    assert_eq!(answer.indices, vec![0, 2, 0]);
    // A tie of two classes: each has probability 1 / (2 + e^-2).
    let tie = 1.0 / (2.0 + (-2.0f32).exp());
    assert!((answer.scores[0] - tie).abs() < 1e-6);
    let alphabet: Vec<String> = ["A", "B", "_"].map(str::to_owned).to_vec();
    assert_eq!(answer.text(&alphabet, "_").expect("text"), "AA");
}
