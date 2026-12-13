//! The landmarker on the committed tiny model (`tests/fixtures/make_mesh_fixtures.py`: FaceMesh V2's
//! operators on 16 x 16 pixels, random weights): the reference equals LiteRT on the source graph, and the
//! lowered program run by the host runner equals the reference, with the pixel scale applied once and the
//! asymmetric `SAME` padding of the first layer carried by the turned crop.

mod common;

use common::{fixture, relative};
use faces_rs::SpecError;
use faces_rs::exec::HostSession;
use faces_rs::facemesh::{
    FacemeshSpec, LANDMARK_VALUES, Mesh, OUTPUT_CHANNELS, PRESENCE_CHANNEL, lower,
};
use faces_rs::manifest::Manifest;
use faces_rs::recipe::{Factor, Recipe};
use faces_rs::reference::tflite::{self, Tensor, Weights};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::fp16::{Fp16Program, Precision};
use gpu_nn::net::{ProgramInput, Step};

const SIDE: usize = 16;
const IMAGES: [&str; 3] = ["img0", "img1", "img2"];

fn tiny() -> (Manifest, FacemeshSpec, Checkpoint) {
    let dir = fixture("tiny_facemesh");
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let spec = FacemeshSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("the fixture's weights");
    (manifest, spec, ckpt)
}

fn golden() -> common::Golden {
    common::Golden::open(&fixture("tiny_facemesh"))
}

/// The reference's landmarks and presence logit for an NHWC image of values 0 to 255.
fn reference(spec: &FacemeshSpec, ckpt: &Checkpoint, image: &[f32]) -> (Vec<f32>, f32) {
    let weights: Weights = spec
        .shapes
        .iter()
        .map(|(n, shape)| {
            let values = ckpt.get(n).expect("a tensor");
            (n.clone(), Tensor::from_f32(shape.clone(), values))
        })
        .collect();
    let input = Tensor::from_f32(vec![1, SIDE, SIDE, 3], image);
    let env = tflite::run(&spec.graph, &weights, input).expect("the reference runs");
    let out = |i: usize| &env[&spec.graph.outputs[i].reference].data;
    (out(0).iter().map(|v| *v as f32).collect(), out(1)[0] as f32)
}

/// The planar `uint8` crop of an NHWC image, turned 180 degrees when `turned`.
fn planes(image: &[f32], turned: bool) -> Vec<u8> {
    let mut out = vec![0_u8; 3 * SIDE * SIDE];
    for c in 0..3 {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (sy, sx) = if turned {
                    (SIDE - 1 - y, SIDE - 1 - x)
                } else {
                    (y, x)
                };
                out[(c * SIDE + y) * SIDE + x] = image[(sy * SIDE + sx) * 3 + c] as u8;
            }
        }
    }
    out
}

fn run(session: &HostSession, image: &[f32], turned: bool) -> (Vec<f32>, f32) {
    let rows = session.run(1, &planes(image, turned)).expect("a run");
    let gaps = rows[LANDMARK_VALUES..PRESENCE_CHANNEL]
        .iter()
        .chain(&rows[PRESENCE_CHANNEL + 1..]);
    assert!(
        gaps.into_iter().all(|v| *v == 0.0),
        "the row's channels past each head are zeros"
    );
    let mesh = Mesh::split(&rows).expect("a row");
    (mesh.landmarks.to_vec(), mesh.presence_logit)
}

#[test]
fn the_spec_is_read_and_the_tensor_table_is_exact() {
    let (manifest, spec, ckpt) = tiny();
    assert_eq!(manifest.architecture, "facemesh_v2");
    assert_eq!(spec.side, SIDE);
    assert_eq!(spec.tensors().len(), manifest.tensors.len());
    assert!(ckpt.get("op000.filter").is_ok());
}

#[test]
fn the_reference_equals_litert_on_the_source_graph() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    for image in IMAGES {
        let input = g.f32(&format!("{image}/input"));
        let (landmarks, logit) = reference(&spec, &ckpt, &input);
        let want = g.f32(&format!("{image}/face_landmarks"));
        assert!(
            relative(&want, &landmarks) < 1e-5,
            "{image} {}",
            relative(&want, &landmarks)
        );
        let want = g.f32(&format!("{image}/presence_logit"));
        assert!((want[0] - logit).abs() < 1e-5, "{image}");
    }
}

fn session(spec: &FacemeshSpec, ckpt: &Checkpoint) -> HostSession {
    let lowered = lower(spec).expect("lowers");
    lowered.program.validate().expect("a valid program");
    HostSession::new(lowered, ckpt).expect("a session")
}

#[test]
fn the_program_on_the_turned_crop_equals_the_reference_and_litert() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    let session = session(&spec, &ckpt);
    for image in IMAGES {
        let input = g.f32(&format!("{image}/input"));
        let (landmarks, logit) = run(&session, &input, true);
        let (want, want_logit) = reference(&spec, &ckpt, &input);
        assert!(
            relative(&want, &landmarks) < 1e-5,
            "{image} {}",
            relative(&want, &landmarks)
        );
        assert!(
            (want_logit - logit).abs() < 1e-4 * want_logit.abs().max(1.0),
            "{image}"
        );
        let litert = g.f32(&format!("{image}/face_landmarks"));
        assert!(relative(&litert, &landmarks) < 1e-4, "{image}");
    }
}

#[test]
fn the_asymmetric_same_padding_is_the_turned_crop_and_only_that() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    let session = session(&spec, &ckpt);
    let input = g.f32("img0/input");
    let (want, _) = reference(&spec, &ckpt, &input);
    let (turned, _) = run(&session, &input, true);
    let (straight, _) = run(&session, &input, false);
    assert!(relative(&want, &turned) < 1e-5);
    assert!(
        relative(&want, &straight) > 1e-2,
        "the crop that is not turned must not match: {}",
        relative(&want, &straight)
    );
}

#[test]
fn the_pixel_scale_is_applied_once_and_the_check_sees_it_applied_twice() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    let input = g.f32("img1/input");
    let (want, _) = reference(&spec, &ckpt, &input);

    let lowered = lower(&spec).expect("lowers");
    let first = lowered
        .weights
        .iter()
        .position(|w| matches!(&w.recipe, Recipe::Ohwi(o) if o.ic == 3))
        .expect("the first filter");
    let Recipe::Ohwi(o) = &lowered.weights[first].recipe else {
        unreachable!("matched above")
    };
    assert_eq!(
        o.scale,
        Factor::new(255.0),
        "the file's 1/255 is undone: the kernel divides by 255"
    );
    let mut twice = lowered.clone();
    let Recipe::Ohwi(o) = &mut twice.weights[first].recipe else {
        unreachable!("matched above")
    };
    o.scale = Factor::ONE;
    let wrong = HostSession::new(twice, &ckpt).expect("a session");
    let (landmarks, _) = run(&wrong, &input, true);
    assert!(
        relative(&want, &landmarks) > 0.1,
        "a first layer that scales twice must not match: {}",
        relative(&want, &landmarks)
    );
    let right = HostSession::new(lowered, &ckpt).expect("a session");
    assert!(relative(&want, &run(&right, &input, true).0) < 1e-5);
}

#[test]
fn the_program_has_the_steps_the_blocks_ask_for() {
    let (_, spec, _) = tiny();
    let program = lower(&spec).expect("lowers").program;
    assert!(matches!(
        program.input,
        ProgramInput::Planes { hw: (SIDE, SIDE) }
    ));
    let count = |f: fn(&Step) -> bool| program.steps.iter().filter(|s| f(s)).count();
    assert_eq!(
        count(|s| matches!(s, Step::First(f) if !f.centred && f.stride == 2 && f.pad == 1)),
        1
    );
    assert_eq!(
        count(|s| matches!(s, Step::Window(_))),
        2,
        "one max pool per downsampling block"
    );
    assert_eq!(
        count(|s| matches!(s, Step::MapLinear(_))),
        2,
        "the landmark and presence heads"
    );
    let out = program.buffers[program.output.0 as usize];
    assert_eq!((out.rows, out.c), (1, OUTPUT_CHANNELS));
    assert_eq!(
        (LANDMARK_VALUES, PRESENCE_CHANNEL, OUTPUT_CHANNELS),
        (1434, 1436, 1440),
        "each head's part of the row starts on 16 bytes, the row is whole 16 bytes"
    );
}

#[test]
fn the_widening_block_is_two_convolutions_over_one_buffer() {
    let (_, spec, _) = tiny();
    let program = lower(&spec).expect("lowers").program;
    let split: Vec<_> = program
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Conv(c) if c.dst.c_off > 0 => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(split.len(), 1, "the second half of the widened channels");
    assert_eq!(
        (split[0].dst.c_off, split[0].dst.c, split[0].residual),
        (8, 8, None)
    );
}

#[test]
fn the_fp16_form_exists_and_agrees_with_fp32() {
    let (_, spec, ckpt) = tiny();
    let g = golden();
    let lowered = lower(&spec).expect("lowers");
    Fp16Program::new(&lowered.program).expect("an FP16 form");
    let session = HostSession::new(lowered, &ckpt).expect("a session");
    let input = g.f32("img0/input");
    let bytes = planes(&input, true);
    let fp32 = session.run(1, &bytes).expect("fp32");
    let fp16 = session.run_at(Precision::Fp16, 1, &bytes).expect("fp16");
    assert_eq!(fp16.precision, Precision::Fp16);
    assert!(relative(&fp32[..LANDMARK_VALUES], &fp16.rows[..LANDMARK_VALUES]) < 2e-2);
}

#[test]
fn what_the_lowering_does_not_build_is_refused_by_name() {
    let (manifest, ..) = tiny();
    let mut spec = FacemeshSpec::from_manifest(&manifest).expect("spec");
    spec.graph.ops[1].op = "RESHAPE".to_owned();
    assert!(matches!(lower(&spec), Err(SpecError::NotBuilt(m)) if m.contains("RESHAPE")));

    let mut spec = FacemeshSpec::from_manifest(&manifest).expect("spec");
    let conv = spec
        .graph
        .ops
        .iter_mut()
        .filter(|o| o.op == "CONV_2D")
        .nth(2)
        .expect("a conv");
    conv.options.activation = Some("RELU".to_owned());
    assert!(matches!(lower(&spec), Err(SpecError::NotBuilt(_))));

    let mut bad = manifest;
    bad.tensors.remove("op000.bias");
    assert!(matches!(
        FacemeshSpec::from_manifest(&bad),
        Err(SpecError::Spec(_))
    ));
}
