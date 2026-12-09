//! The face networks in FP16 on any machine: both programs have an FP16 form (channels padded to the
//! tensor-core rows, the stem pool and the `PReLU` as FP16 steps, the heads' output through casts), the
//! host FP16 runner stays near the FP32 one on the committed fixtures, an image alone is an image in a
//! batch to the bit, and a weight FP16 cannot hold is refused by its tensor name.

mod common;

use common::{Golden, fixture};
use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::exec::HostSession;
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use faces_rs::{Lowered, recipe};
use gpu_nn::net::Step;
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::fp16::{Format, Fp16Program};
use gpu_nn::net::half::{HalfError, for_program};

struct Net {
    session: HostSession,
    lowered: Lowered,
    input: Vec<u8>,
    ckpt: Checkpoint,
}

fn images(folder: &str) -> Vec<u8> {
    let g = Golden::open(&fixture(folder));
    ["img0", "img1", "img2"]
        .iter()
        .flat_map(|i| g.u8(&format!("{i}/input")))
        .collect()
}

fn detector() -> Net {
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    let lowered = scrfd::lower(&spec, (64, 64)).expect("lowers");
    Net {
        session: HostSession::new(lowered.clone(), &ckpt).expect("a session"),
        lowered,
        input: images("tiny_scrfd"),
        ckpt,
    }
}

fn recogniser() -> Net {
    let dir = fixture("tiny_arcface");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ArcfaceSpec::from_manifest(&manifest).expect("spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    let lowered = arcface::lower(&spec, (32, 32)).expect("lowers");
    Net {
        session: HostSession::new(lowered.clone(), &ckpt).expect("a session"),
        lowered,
        input: images("tiny_arcface"),
        ckpt,
    }
}

#[test]
fn both_networks_have_an_fp16_form_with_the_dense_weights_in_fp16() {
    for net in [detector(), recogniser()] {
        let fp = Fp16Program::new(&net.lowered.program).expect("an FP16 form");
        assert!(fp.weight_formats.contains(&Format::F16));
        // The first layer and every dense convolution read FP16 weights; nothing else does.
        for (step, _) in net.lowered.program.steps.iter().zip(0..) {
            match step {
                Step::First(f) => assert_eq!(fp.weight_formats[f.weight.0 as usize], Format::F16),
                Step::Conv(c) if c.kind == gpu_nn::net::ConvKind::Dense => {
                    assert_eq!(fp.weight_formats[c.weight.0 as usize], Format::F16);
                }
                Step::Conv(c) => assert_eq!(fp.weight_formats[c.weight.0 as usize], Format::F32),
                Step::Prelu(p) => assert_eq!(fp.weight_formats[p.slope.0 as usize], Format::F32),
                _ => {}
            }
        }
    }
}

/// The two runs of one image batch: how far FP16 is from FP32, relative to the largest FP32 value.
fn fp16_distance(net: &Net, batch: usize) -> f32 {
    let per = net.input.len() / 3;
    let input = &net.input[..batch * per];
    let fp32 = net.session.run(batch, input).expect("fp32");
    let run = net
        .session
        .run_at(Precision::Fp16, batch, input)
        .expect("fp16");
    assert!(!run.fell_back, "the fixture must not overflow FP16");
    assert_eq!(run.precision, Precision::Fp16);
    let scale = fp32.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    fp32.iter()
        .zip(&run.rows)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / scale
}

#[test]
fn the_host_fp16_run_stays_near_the_fp32_one() {
    for (name, net) in [("detector", detector()), ("recogniser", recogniser())] {
        let d = fp16_distance(&net, 3);
        assert!(d > 0.0, "{name}: FP16 is a different computation");
        assert!(d < 2e-2, "{name}: {d}");
    }
}

#[test]
fn an_image_alone_is_the_same_bits_as_in_a_batch_at_fp16() {
    for net in [detector(), recogniser()] {
        let per = net.input.len() / 3;
        let together = net
            .session
            .run_at(Precision::Fp16, 3, &net.input)
            .expect("batch");
        let rows = together.rows.len() / 3;
        for i in 0..3 {
            let alone = net
                .session
                .run_at(Precision::Fp16, 1, &net.input[i * per..(i + 1) * per])
                .expect("alone");
            assert_eq!(alone.rows, together.rows[i * rows..(i + 1) * rows]);
        }
    }
}

#[test]
fn a_weight_fp16_cannot_hold_is_refused_by_its_tensor_name() {
    let net = detector();
    let fp = Fp16Program::new(&net.lowered.program).expect("an FP16 form");
    let mut weights = recipe::build(&net.lowered.weights, &net.ckpt).expect("weights");
    let at = fp
        .weight_formats
        .iter()
        .position(|f| *f == Format::F16)
        .expect("a dense weight");
    weights[at][1] = 7.0e4;
    let names: Vec<String> = net
        .lowered
        .weights
        .iter()
        .map(|w| format!("{:?}", w.recipe))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    match for_program(&fp, &names, weights) {
        Err(HalfError::OutOfRange { name, index, .. }) => {
            assert_eq!((name.as_str(), index), (names[at], 1));
        }
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}
