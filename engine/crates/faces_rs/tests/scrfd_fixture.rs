//! The detector on the committed tiny model (`tests/fixtures/make_fixtures.py`: SCRFD at 64 x 64, random
//! weights): the manifest and weights are read fail-closed, the FP32 reference equals ONNX Runtime on the
//! source graph at every stage and on the nine head tensors, and the lowered program run by the host
//! runner equals the reference.

mod common;

use common::{BOX_PX, Golden, SCORE_ABS, STAGE_RTOL, copy_of, fixture, relative, worst};
use faces_rs::SpecError;
use faces_rs::exec::HostSession;
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::reference::forward;
use faces_rs::scrfd::{Heads, ScrfdSpec, lower};
use faces_rs::weights::{self, Checkpoint, LoadError};
use gpu_nn::net::Step;

const SIZE: (usize, usize) = (64, 64);
const IMAGES: [&str; 3] = ["img0", "img1", "img2"];

fn tiny() -> (Manifest, ScrfdSpec, Checkpoint) {
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("the fixture's weights");
    (manifest, spec, ckpt)
}

fn golden() -> Golden {
    Golden::open(&fixture("tiny_scrfd"))
}

/// The three levels' tensors of the golden, in the layout of `Heads`.
fn assert_heads_against_oracle(g: &Golden, image: &str, heads: &Heads, label: &str) {
    for level in &heads.levels {
        let s = level.stride;
        let stride = s as f32;
        let want_scores = g.f32(&format!("{image}/score_{s}"));
        assert_eq!(want_scores.len(), level.scores.len(), "{label} score_{s}");
        assert!(
            worst(&want_scores, &level.scores) < SCORE_ABS,
            "{label} score_{s}: {}",
            worst(&want_scores, &level.scores)
        );
        for (name, got) in [("bbox", &level.boxes), ("kps", &level.points)] {
            let want = g.f32(&format!("{image}/{name}_{s}"));
            // Distances are in strides; the frame engine multiplies them by the stride into pixels.
            let px = |v: &[f32]| v.iter().map(|d| d * stride).collect::<Vec<_>>();
            assert!(
                worst(&px(&want), &px(got)) < BOX_PX,
                "{label} {name}_{s}: {} px",
                worst(&px(&want), &px(got))
            );
        }
    }
}

#[test]
fn the_manifest_spec_and_weights_are_read_and_the_tensor_table_is_exact() {
    let (manifest, spec, ckpt) = tiny();
    assert_eq!(manifest.architecture, "scrfd");
    assert_eq!(manifest.class_names, ["face"]);
    assert_eq!(spec.stem, [4, 4, 6]);
    assert_eq!(spec.head.anchors, 2);
    assert_eq!(spec.tensors().len(), manifest.tensors.len());
    assert_eq!(ckpt.get("head.2.kps.bias").expect("a tensor").len(), 20);
}

#[test]
fn the_reference_forward_equals_onnx_runtime_at_every_stage_and_on_the_heads() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    for image in IMAGES {
        let pixels = g.u8(&format!("{image}/input"));
        let out = forward(&spec, &ckpt, &pixels, SIZE).expect("a forward pass");
        let stage = |name: &str, got: &[f32]| {
            let want = g.f32(&format!("{image}/{name}"));
            assert!(
                relative(&want, got) < STAGE_RTOL,
                "{image} {name}: {}",
                relative(&want, got)
            );
        };
        stage("stem", &out.stem.data);
        for (name, map) in &out.blocks {
            stage(name, &map.data);
        }
        for (i, map) in out.neck.iter().enumerate() {
            stage(&format!("neck.{i}"), &map.data);
        }
        assert_eq!(out.blocks.len(), 5);
        assert_heads_against_oracle(&g, image, &out.heads, "reference");
    }
}

#[test]
fn the_lowered_program_equals_the_reference_and_the_oracle_and_is_batch_invariant() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    let lowered = lower(&spec, SIZE).expect("lowers");
    lowered.program.validate().expect("a valid program");
    let session = HostSession::new(lowered, &ckpt).expect("a session");
    let inputs: Vec<Vec<u8>> = IMAGES.iter().map(|i| g.u8(&format!("{i}/input"))).collect();
    let batch = session.run(3, &inputs.concat()).expect("a batch run");
    let all = Heads::split(&spec, SIZE, &batch, 3);
    for (n, image) in IMAGES.iter().enumerate() {
        let reference = forward(&spec, &ckpt, &inputs[n], SIZE).expect("a forward pass");
        for (got, want) in all[n].levels.iter().zip(&reference.heads.levels) {
            assert!(relative(&want.scores, &got.scores) < 1e-5, "{image} scores");
            assert!(relative(&want.boxes, &got.boxes) < 1e-5, "{image} boxes");
            assert!(relative(&want.points, &got.points) < 1e-5, "{image} points");
        }
        assert_heads_against_oracle(&g, image, &all[n], "lowered");
        // An image alone is the same bits as the image in a batch (BI-1).
        let alone = session.run(1, &inputs[n]).expect("a single run");
        assert_eq!(Heads::split(&spec, SIZE, &alone, 1)[0], all[n], "{image}");
    }
}

#[test]
fn the_program_has_the_shape_the_lowering_documents() {
    let (_, spec, _) = tiny();
    let program = lower(&spec, SIZE).expect("lowers").program;
    let count = |f: fn(&Step) -> bool| program.steps.iter().filter(|s| f(s)).count();
    // One first layer, centred; one max-blur stem pool; two shortcuts' worth of upsample; no Prelu.
    assert_eq!(count(|s| matches!(s, Step::First(f) if f.centred)), 1);
    assert_eq!(count(|s| matches!(s, Step::MaxBlur(_))), 1);
    assert_eq!(count(|s| matches!(s, Step::Upsample2(_))), 2);
    assert_eq!(count(|s| matches!(s, Step::Prelu(_))), 0);
    let block_relus = count(
        |s| matches!(s, Step::Conv(c) if c.act == gpu_nn::shape::Activation::ReluAfterResidual),
    );
    assert_eq!(block_relus, 5, "one per basic block");
    // The three levels write one buffer of sum(cells) rows and 15 channels per anchor.
    let out = program.buffers[program.output.0 as usize];
    assert_eq!((out.rows, out.c), (64 + 16 + 4, 30));
}

#[test]
fn an_input_that_is_not_a_multiple_of_32_is_refused_by_the_lowering_and_the_reference() {
    let (_, spec, ckpt) = tiny();
    assert_eq!(
        lower(&spec, (48, 64)).unwrap_err(),
        SpecError::InputSize {
            height: 48,
            width: 64,
            multiple: 32
        }
    );
    assert!(lower(&spec, (0, 64)).is_err());
    assert!(forward(&spec, &ckpt, &[0; 3 * 48 * 64], (48, 64)).is_err());
}

#[test]
fn a_damaged_weight_file_a_missing_or_an_extra_tensor_and_an_unverified_manifest_are_refused() {
    let (manifest, spec, _) = tiny();
    // A byte flipped in the data: the digest of some tensor no longer matches.
    let dir = copy_of("tiny_scrfd");
    let path = dir.path().join("model.safetensors");
    let mut bytes = std::fs::read(&path).expect("the weights");
    let last = bytes.len() - 1;
    bytes[last] ^= 0x40;
    std::fs::write(&path, bytes).expect("damaged weights");
    let err = weights::read(dir.path(), &manifest, &spec.tensors()).unwrap_err();
    assert!(
        matches!(&err, LoadError::Tensor { reason, .. } if reason.contains("sha256")),
        "{err}"
    );
    // A tensor the architecture needs that the manifest lacks, and one it does not use.
    let mut fewer = manifest.clone();
    fewer.tensors.remove("neck.fpn.0.bias");
    assert!(matches!(
        weights::read(&fixture("tiny_scrfd"), &fewer, &spec.tensors()),
        Err(LoadError::Spec(SpecError::Tensors(m))) if m.contains("neck.fpn.0.bias")
    ));
    let mut more = manifest.clone();
    more.tensors.insert(
        "head.0.scale".to_owned(),
        manifest.tensors["head.0.cls.bias"].clone(),
    );
    assert!(matches!(
        weights::read(&fixture("tiny_scrfd"), &more, &spec.tensors()),
        Err(LoadError::Spec(SpecError::Tensors(m))) if m.contains("head.0.scale")
    ));
    // A manifest whose verification did not pass is not a model.
    let text = std::fs::read_to_string(fixture("tiny_scrfd").join("model.json")).expect("text");
    let unverified = text.replacen("\"passed\": true", "\"passed\": false", 1);
    assert_eq!(
        Manifest::parse(&unverified).unwrap_err(),
        SpecError::Unverified
    );
}

/// A manifest of a model the crate does not build and whose verification also failed is refused as
/// the unknown model: the architecture is read before the verdict, as in every family.
#[test]
fn an_unknown_model_is_refused_before_its_verification_verdict_is_read() {
    let text = std::fs::read_to_string(fixture("tiny_scrfd").join("model.json")).expect("text");
    let both = text
        .replacen("\"passed\": true", "\"passed\": false", 1)
        .replacen(
            "\"architecture\": \"scrfd\"",
            "\"architecture\": \"yolo\"",
            1,
        );
    assert_ne!(both, text, "the fixture's manifest changed shape");
    assert_eq!(
        Manifest::parse(&both).unwrap_err(),
        SpecError::UnknownArchitecture("yolo".to_owned())
    );
}

#[test]
fn another_family_and_a_form_the_crate_does_not_build_are_refused_by_name() {
    let (manifest, spec, _) = tiny();
    let other = Manifest::read(&fixture("tiny_arcface")).expect("the recogniser's manifest");
    assert_eq!(
        ScrfdSpec::from_manifest(&other).unwrap_err(),
        SpecError::UnknownArchitecture("iresnet".to_owned())
    );
    let mut three = manifest.clone();
    three.spec["stages"].as_array_mut().expect("stages").pop();
    assert!(matches!(
        ScrfdSpec::from_manifest(&three),
        Err(SpecError::NotBuilt(m)) if m.contains("stages")
    ));
    let mut scaled = manifest.clone();
    scaled.spec["normalize"]["scale"] = serde_json::json!(1.0);
    assert!(matches!(
        ScrfdSpec::from_manifest(&scaled),
        Err(SpecError::NotBuilt(m)) if m.contains("normalisation")
    ));
    let mut renamed = manifest;
    renamed.class_names = vec!["person".to_owned()];
    assert!(matches!(
        ScrfdSpec::from_manifest(&renamed),
        Err(SpecError::Spec(m)) if m.contains("face")
    ));
    drop(spec);
}
