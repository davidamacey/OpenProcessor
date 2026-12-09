//! The recogniser on the committed tiny model (`tests/fixtures/make_fixtures.py`: ArcFace at 32 x 32,
//! random weights): the FP32 reference equals ONNX Runtime on the source graph at every stage and the
//! embedding at cosine 0.99999, and the lowered program run by the host runner equals the reference.

mod common;

use common::{COSINE_MIN, Golden, STAGE_RTOL, cosine, fixture, relative};
use faces_rs::SpecError;
use faces_rs::arcface::reference::forward;
use faces_rs::arcface::{ArcfaceSpec, lower};
use faces_rs::exec::HostSession;
use faces_rs::manifest::Manifest;
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::Step;
use gpu_nn::shape::Activation;

const SIZE: (usize, usize) = (32, 32);
const IMAGES: [&str; 3] = ["img0", "img1", "img2"];

fn tiny() -> (Manifest, ArcfaceSpec, Checkpoint) {
    let dir = fixture("tiny_arcface");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let spec = ArcfaceSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("the fixture's weights");
    (manifest, spec, ckpt)
}

fn golden() -> Golden {
    Golden::open(&fixture("tiny_arcface"))
}

#[test]
fn the_manifest_spec_and_weights_are_read_and_the_tensor_table_is_exact() {
    let (manifest, spec, ckpt) = tiny();
    assert_eq!(manifest.architecture, "iresnet");
    assert!(manifest.class_names.is_empty());
    assert_eq!((spec.stem, spec.embedding, spec.final_map), (4, 12, [2, 2]));
    assert_eq!(spec.tensors().len(), manifest.tensors.len());
    assert_eq!(ckpt.get("fc.weight").expect("a tensor").len(), 12 * 10 * 4);
}

#[test]
fn the_reference_forward_equals_onnx_runtime_at_every_stage_and_the_embedding() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    for image in IMAGES {
        let out = forward(&spec, &ckpt, &g.u8(&format!("{image}/input"))).expect("a forward pass");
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
        assert_eq!(out.blocks.len(), 5);
        let want = g.f32(&format!("{image}/output"));
        assert!(cosine(&want, &out.embedding) > COSINE_MIN, "{image}");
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
    assert_eq!(batch.len(), 3 * 12);
    for (n, image) in IMAGES.iter().enumerate() {
        let got = &batch[n * 12..(n + 1) * 12];
        let reference = forward(&spec, &ckpt, &inputs[n]).expect("a forward pass");
        assert!(relative(&reference.embedding, got) < 1e-5, "{image}");
        let want = g.f32(&format!("{image}/output"));
        assert!(
            cosine(&want, got) > COSINE_MIN,
            "{image}: {}",
            cosine(&want, got)
        );
        let alone = session.run(1, &inputs[n]).expect("a single run");
        assert_eq!(alone, got, "{image}: an image alone is the same bits");
    }
}

#[test]
fn the_program_has_the_shape_the_lowering_documents() {
    let (_, spec, _) = tiny();
    let program = lower(&spec, SIZE).expect("lowers").program;
    let count = |f: fn(&Step) -> bool| program.steps.iter().filter(|s| f(s)).count();
    assert_eq!(count(|s| matches!(s, Step::First(f) if f.centred)), 1);
    // The stem's and every block's PReLU; every block's batch norm is a 1 x 1 depthwise convolution.
    assert_eq!(count(|s| matches!(s, Step::Prelu(_))), 1 + 5);
    assert_eq!(
        count(|s| matches!(s, Step::Conv(c) if c.kind == gpu_nn::net::ConvKind::Depthwise)),
        5
    );
    assert_eq!(count(|s| matches!(s, Step::MapLinear(_))), 1);
    // No activation follows a sum: the pre-activation blocks add and move on.
    assert_eq!(
        count(|s| matches!(s, Step::Conv(c) if c.act == Activation::ReluAfterResidual)),
        0
    );
    let out = program.buffers[program.output.0 as usize];
    assert_eq!((out.rows, out.c), (1, 12));
}

#[test]
fn another_input_size_another_family_and_a_form_the_crate_does_not_build_are_refused() {
    let (manifest, spec, ckpt) = tiny();
    assert!(matches!(
        lower(&spec, (64, 64)),
        Err(SpecError::InputSize { .. })
    ));
    assert!(forward(&spec, &ckpt, &[0; 3 * 16 * 16]).is_err());
    let other = Manifest::read(&fixture("tiny_scrfd")).expect("the detector's manifest");
    assert_eq!(
        ArcfaceSpec::from_manifest(&other).unwrap_err(),
        SpecError::UnknownArchitecture("scrfd".to_owned())
    );
    let mut strided = manifest.clone();
    strided.spec["stages"][1]["stride"] = serde_json::json!(1);
    assert!(matches!(
        ArcfaceSpec::from_manifest(&strided),
        Err(SpecError::NotBuilt(_))
    ));
    let mut map = manifest.clone();
    map.spec["final_map"] = serde_json::json!([3, 3]);
    assert!(matches!(
        ArcfaceSpec::from_manifest(&map),
        Err(SpecError::Spec(_))
    ));
    let mut classes = manifest;
    classes.class_names = vec!["face".to_owned()];
    assert!(matches!(
        ArcfaceSpec::from_manifest(&classes),
        Err(SpecError::Spec(m)) if m.contains("no class names")
    ));
}
