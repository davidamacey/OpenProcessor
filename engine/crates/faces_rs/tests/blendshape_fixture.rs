//! The blendshape model on the committed tiny model (`tests/fixtures/make_mesh_fixtures.py`: the real
//! operators, the real 146-point input and normalisation and the published constants, on 17 tokens of 8
//! channels): the reference equals LiteRT on the source graph, the host's normalisation equals the
//! graph's first operators, and the lowered program run by the host runner equals the reference.

mod common;

use common::{fixture, relative};
use faces_rs::SpecError;
use faces_rs::blendshape::points::{INPUT_VALUES, input_values, normalise};
use faces_rs::blendshape::{BlendshapeSpec, INPUT_SCALE, LAYER_NORM_EPS, lower};
use faces_rs::exec::HostSession;
use faces_rs::facemesh::FacemeshSpec;
use faces_rs::manifest::Manifest;
use faces_rs::reference::tflite::{self, Tensor, Weights};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::fp16::{Fp16Program, Precision};
use gpu_nn::net::{ProgramInput, Step};

const POINTS: [&str; 3] = ["pts0", "pts1", "pts2"];
const SCORES: usize = 52;

fn tiny() -> (Manifest, BlendshapeSpec, Checkpoint) {
    let dir = fixture("tiny_blendshape");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let spec = BlendshapeSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("the fixture's weights");
    (manifest, spec, ckpt)
}

fn golden() -> common::Golden {
    common::Golden::open(&fixture("tiny_blendshape"))
}

fn pairs(flat: &[f32]) -> Vec<[f32; 2]> {
    flat.chunks(2).map(|p| [p[0], p[1]]).collect()
}

/// Every tensor of the reference run on `points`, by reference.
fn run_reference(
    spec: &BlendshapeSpec,
    ckpt: &Checkpoint,
    points: &[f32],
) -> std::collections::BTreeMap<String, Tensor> {
    let weights: Weights = spec
        .shapes
        .iter()
        .map(|(n, shape)| {
            let values = ckpt.get(n).expect("a tensor");
            (n.clone(), Tensor::from_f32(shape.clone(), values))
        })
        .collect();
    tflite::run(
        &spec.graph,
        &weights,
        Tensor::from_f32(vec![1, 146, 2], points),
    )
    .expect("the reference runs")
}

fn scores(spec: &BlendshapeSpec, ckpt: &Checkpoint, points: &[f32]) -> Vec<f32> {
    let env = run_reference(spec, ckpt, points);
    env[&spec.graph.outputs[0].reference]
        .data
        .iter()
        .map(|v| *v as f32)
        .collect()
}

fn session(spec: &BlendshapeSpec, ckpt: &Checkpoint) -> HostSession {
    let lowered = lower(spec).expect("lowers");
    lowered.program.validate().expect("a valid program");
    HostSession::new(lowered, ckpt).expect("a session")
}

fn run(session: &HostSession, points: &[f32]) -> Vec<f32> {
    let values = input_values(&pairs(points)).expect("an input");
    assert_eq!(values.len(), INPUT_VALUES);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let rows = session.run(1, &bytes).expect("a run");
    rows[..SCORES].to_vec()
}

#[test]
fn the_spec_is_matched_and_the_constants_are_the_published_ones() {
    let (manifest, spec, ckpt) = tiny();
    assert_eq!(manifest.architecture, "blendshape_v2");
    assert_eq!(
        (spec.tokens(), spec.channels(), spec.blocks.len()),
        (17, 8, 2)
    );
    assert_eq!(spec.names.len(), SCORES);
    assert_eq!(spec.names[9], "eyeBlinkLeft");
    assert_eq!(spec.tensors().len(), manifest.tensors.len());
    spec.check_constants(&ckpt)
        .expect("the published constants");
    assert_eq!((INPUT_SCALE, LAYER_NORM_EPS), (0.5, 1.013_279e-6));
}

#[test]
fn a_file_with_other_constants_is_refused() {
    let (_, spec, ckpt) = tiny();
    for name in [&spec.scale, &spec.eps] {
        let mut tensors = std::collections::BTreeMap::new();
        for plan in spec.tensors() {
            let values = ckpt.get(&plan.name).expect("a tensor").to_vec();
            tensors.insert(plan.name, values);
        }
        tensors.insert(name.clone(), vec![0.25]);
        let changed = Checkpoint::from_tensors(tensors);
        assert!(
            matches!(spec.check_constants(&changed), Err(SpecError::NotBuilt(m)) if m.contains(name.as_str())),
            "{name}"
        );
    }
}

#[test]
fn the_reference_equals_litert_on_the_source_graph() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    for set in POINTS {
        let points = g.f32(&format!("{set}/input"));
        let want = g.f32(&format!("{set}/scores"));
        let got = scores(&spec, &ckpt, &points);
        assert!(
            relative(&want, &got) < 1e-5,
            "{set} {}",
            relative(&want, &got)
        );
    }
}

#[test]
fn the_hosts_normalisation_is_the_graphs_first_operators() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    for set in POINTS {
        let points = g.f32(&format!("{set}/input"));
        let env = run_reference(&spec, &ckpt, &points);
        // operator 6 is the DIV that ends the normalisation
        let want: Vec<f32> = env[spec.graph.ops[6].out()]
            .data
            .iter()
            .map(|v| *v as f32)
            .collect();
        let got: Vec<f32> = normalise(&pairs(&points)).expect("normalised").concat();
        assert!(
            relative(&want, &got) < 1e-6,
            "{set} {}",
            relative(&want, &got)
        );
    }
}

#[test]
fn the_program_equals_the_reference_and_litert() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    let session = session(&spec, &ckpt);
    for set in POINTS {
        let points = g.f32(&format!("{set}/input"));
        let got = run(&session, &points);
        let reference = scores(&spec, &ckpt, &points);
        assert!(
            relative(&reference, &got) < 1e-5,
            "{set} {}",
            relative(&reference, &got)
        );
        let litert = g.f32(&format!("{set}/scores"));
        assert!(relative(&litert, &got) < 1e-4, "{set}");
    }
}

#[test]
fn the_fp16_form_exists_and_agrees_with_fp32() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    let lowered = lower(&spec).expect("lowers");
    let form = Fp16Program::new(&lowered.program).expect("an FP16 form");
    assert!(!form.fp16_steps[0], "the load is an FP32 island step");
    let session = HostSession::new(lowered, &ckpt).expect("a session");
    let points = g.f32("pts0/input");
    let values = input_values(&pairs(&points)).expect("an input");
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let fp32 = session.run(1, &bytes).expect("fp32");
    let fp16 = session.run_at(Precision::Fp16, 1, &bytes).expect("fp16");
    assert_eq!(fp16.precision, Precision::Fp16);
    let worst = fp32[..SCORES]
        .iter()
        .zip(&fp16.rows[..SCORES])
        .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst < 2e-2, "the scores differ by {worst}");
}

#[test]
fn the_program_has_the_steps_the_blocks_ask_for() {
    let (_, spec, _) = tiny();
    let program = lower(&spec).expect("lowers").program;
    assert_eq!(program.input, ProgramInput::Values { rows: 8, c: 152 });
    let count = |f: fn(&Step) -> bool| program.steps.iter().filter(|s| f(s)).count();
    assert!(matches!(program.steps[0], Step::LoadValues(_)));
    assert_eq!(
        count(|s| matches!(s, Step::Transpose(_))),
        1 + 3 * 2,
        "one after the points, three a block"
    );
    assert_eq!(count(|s| matches!(s, Step::LayerNorm(_))), 2 * 2);
    assert_eq!(
        count(|s| matches!(s, Step::SetRows(_))),
        2,
        "the learned token and the zero rows"
    );
    assert_eq!(
        count(|s| matches!(s, Step::Conv(c) if c.residual.is_some())),
        2 * 2
    );
    let out = program.buffers[program.output.0 as usize];
    assert_eq!(
        (out.rows, out.c),
        (1, 56),
        "52 scores padded to whole rows of eight"
    );
}

#[test]
fn what_the_matcher_does_not_know_is_refused_by_name() {
    let (manifest, ..) = tiny();
    let mut spec = manifest.clone();
    spec.class_names.pop();
    assert!(matches!(
        BlendshapeSpec::from_manifest(&spec),
        Err(SpecError::Spec(_))
    ));

    let mut json = manifest.spec.clone();
    let ops = json["ops"].as_array_mut().expect("ops");
    ops[20]["op"] = serde_json::json!("RESHAPE");
    let mut changed = manifest;
    changed.spec = json;
    assert!(matches!(
        BlendshapeSpec::from_manifest(&changed),
        Err(SpecError::NotBuilt(_))
    ));
}

#[test]
fn another_family_is_not_the_blendshape_model() {
    let manifest = Manifest::read(&fixture("tiny_facemesh")).expect("model.json");
    assert_eq!(
        BlendshapeSpec::from_manifest(&manifest).unwrap_err(),
        SpecError::UnknownArchitecture("facemesh_v2".to_owned())
    );
}

#[test]
fn the_landmarker_does_not_read_the_blendshape_manifest() {
    let manifest = Manifest::read(&fixture("tiny_blendshape")).expect("model.json");
    assert_eq!(
        FacemeshSpec::from_manifest(&manifest).unwrap_err(),
        SpecError::UnknownArchitecture("blendshape_v2".to_owned())
    );
}

#[test]
fn a_landmark_subset_other_than_mediapipes_is_refused() {
    use faces_rs::blendshape::points::LANDMARK_SUBSET;
    let (manifest, ..) = tiny();
    assert_eq!(
        manifest.spec["landmark_subset"],
        serde_json::json!(LANDMARK_SUBSET.to_vec())
    );
    let mut json = manifest.spec.clone();
    let subset = json["landmark_subset"].as_array_mut().expect("a list");
    subset.swap(0, 1);
    let mut swapped = manifest;
    swapped.spec = json;
    assert!(matches!(
        BlendshapeSpec::from_manifest(&swapped),
        Err(SpecError::Spec(_))
    ));
}
