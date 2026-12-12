//! Sibling convolutions fused into one launch (plan 12, F5): the lowering joins the `cv1`/`cv2` of a CSP
//! block and the first 3x3 convolutions of a head's two branches that read one input, and the fused
//! program answers the unfused one bit for bit (each output element sums the same products in the same
//! order, so nothing but the launch count changes).

mod common;

use common::{task_dir, task_model};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::host::run_with;
use gpu_nn::net::{ConvKind, Program, Step};
use yolors::arch::{ClassTower, Fusion, Module, Spec, lower_with};
use yolors::plan;
use yolors::weights;

const MODELS: [&str; 9] = [
    "tiny_detect",
    "tiny_detect11",
    "tiny_detect8",
    "tiny_detect5u",
    "tiny_detect_v5",
    "tiny_seg11",
    "tiny_pose11",
    "tiny_obb11",
    "tiny_cls11",
];

fn dense_convs(p: &Program) -> usize {
    p.steps
        .iter()
        .filter(|s| matches!(s, Step::Conv(c) if c.kind == ConvKind::Dense))
        .count()
}

/// The launches fusion removes from `spec`: one per CSP block with a bypass (`C3`, `C3k`) and one per
/// level of a head whose class tower is plain 3x3 convolutions.
fn expected_saving(spec: &Spec) -> usize {
    let mut saved = 0;
    for layer in &spec.layers {
        match &layer.module {
            Module::C3 { .. }
            | Module::C3k2 {
                c3k: true,
                attn: false,
                ..
            } => saved += 1,
            Module::Detect | Module::Obb { .. } | Module::Segment { .. } | Module::Pose { .. }
                if spec.class_tower == ClassTower::Plain =>
            {
                saved += layer.from.len();
            }
            _ => {}
        }
    }
    saved
}

fn planes(len: usize) -> Vec<u8> {
    let mut x = 0x2545_f491_u32;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

#[test]
fn fusion_removes_one_launch_per_sibling_pair() {
    for name in [
        "tiny_detect8",
        "tiny_detect5u",
        "tiny_detect11",
        "tiny_detect",
    ] {
        let (manifest, spec) = task_model(name);
        let hw = manifest.input_hw().expect("an input size");
        let off = lower_with(&spec, hw, Fusion::Off).expect("unfused");
        let on = lower_with(&spec, hw, Fusion::Siblings).expect("fused");
        let saved = expected_saving(&spec);
        assert_eq!(
            dense_convs(&off.program) - dense_convs(&on.program),
            saved,
            "{name}"
        );
        if name != "tiny_detect" {
            assert!(saved > 0, "{name} has siblings to fuse");
        }
    }
}

#[test]
fn the_fused_program_answers_the_unfused_one_bit_for_bit() {
    for name in MODELS {
        let (manifest, spec) = task_model(name);
        let hw = manifest.input_hw().expect("an input size");
        let batch = 2;
        let input = planes(batch * 3 * hw.0 * hw.1);
        let run = |fusion| {
            let lowered = lower_with(&spec, hw, fusion).expect("lowers");
            let loaded =
                weights::load(&task_dir(name), &manifest, &lowered.weights).expect("weights");
            let arena = plan::arena(&lowered.program, batch, Precision::Fp32).expect("a plan");
            run_with(&lowered.program, &loaded, &arena, batch, &input, &[]).expect("a run")
        };
        let (off, on) = (run(Fusion::Off), run(Fusion::Siblings));
        assert_eq!(off.len(), on.len(), "{name}");
        assert!(
            off.iter().zip(&on).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}: the fused program differs from the unfused one"
        );
    }
}
