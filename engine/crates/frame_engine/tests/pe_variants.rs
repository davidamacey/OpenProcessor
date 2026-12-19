//! The PE-Core variants the repository serves beside L14 (plan 14 TK6a): B16, S16 and T16 are PE models the
//! engine builds as they are, with no change to `vit_rs`. The specs are the ones `export/weights/pe.py` writes
//! from the live upstream classes (`fixtures/pe_variants/specs.json`); each is read, checked and lowered at every
//! bucket the recipes convert with, so a head or pooling-head width the attention kernel lacks, or a bucket that
//! is not a whole number of patches, fails here and not at a model load.

use std::path::{Path, PathBuf};

use frame_engine::models::pe::{PeError, PePlan};
use gpu_nn::net::fp16::Precision;
use vit_rs::SpecError;
use vit_rs::arch::{PeSpec, Stop, lower};
use vit_rs::manifest::Manifest;

fn crate_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn variants() -> serde_json::Value {
    let text = std::fs::read_to_string(crate_dir().join("tests/fixtures/pe_variants/specs.json"))
        .expect("the specs");
    serde_json::from_str::<serde_json::Value>(&text).expect("json")["variants"].clone()
}

/// The tiny PE manifest with `spec` as its spec: the manifest reader needs a whole `model.json`, the spec is
/// what is under test.
fn manifest_with(spec: &serde_json::Value) -> Manifest {
    let tiny = crate_dir().join("../vit_rs/tests/fixtures/tiny_pe/model.json");
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(tiny).expect("tiny_pe")).expect("json");
    json["spec"] = spec.clone();
    Manifest::parse(&json.to_string()).expect("a manifest")
}

fn spec_of(variant: &str) -> PeSpec {
    let all = variants();
    PeSpec::from_manifest(&manifest_with(&all[variant]))
        .unwrap_or_else(|e| panic!("{variant}: {e}"))
}

/// What each variant's recipe converts: the tower's shape and the buckets.
struct Tower {
    variant: &'static str,
    width: usize,
    layers: usize,
    heads: usize,
    output_dim: usize,
    buckets: &'static [usize],
}

const TOWERS: [Tower; 4] = [
    Tower {
        variant: "PE-Core-L14-336",
        width: 1024,
        layers: 24,
        heads: 16,
        output_dim: 1024,
        buckets: &[336, 224, 168, 112],
    },
    Tower {
        variant: "PE-Core-B16-224",
        width: 768,
        layers: 12,
        heads: 12,
        output_dim: 1024,
        buckets: &[224],
    },
    Tower {
        variant: "PE-Core-S16-384",
        width: 384,
        layers: 12,
        heads: 6,
        output_dim: 512,
        buckets: &[384, 256, 224],
    },
    Tower {
        variant: "PE-Core-T16-384",
        width: 192,
        layers: 12,
        heads: 3,
        output_dim: 512,
        buckets: &[384, 256, 224],
    },
];

#[test]
fn every_variant_is_a_pe_model_the_engine_builds_at_each_of_its_buckets() {
    for tower in TOWERS {
        let variant = tower.variant;
        let spec = spec_of(variant);
        assert_eq!(
            (spec.width, spec.layers, spec.heads, spec.output_dim),
            (tower.width, tower.layers, tower.heads, tower.output_dim),
            "{variant}"
        );
        assert_eq!(spec.head_dim(), 64, "{variant}: heads of 64 channels");
        let squares: Vec<_> = tower.buckets.iter().map(|&s| (s, s)).collect();
        assert_eq!(spec.buckets, squares, "{variant}");
        for &size in tower.buckets {
            let lowered = lower(&spec, (size, size), Stop::Embedding)
                .unwrap_or_else(|e| panic!("{variant} at {size}: {e}"));
            let grid = size / spec.patch_size;
            assert_eq!(
                lowered.bucket.tokens,
                grid * grid + 1,
                "{variant} at {size}"
            );
        }
    }
}

#[test]
fn l14_has_no_160_bucket_because_160_is_not_a_whole_number_of_14_patches() {
    let all = variants();
    let mut spec = all["PE-Core-L14-336"].clone();
    spec["buckets"] = serde_json::json!([336, 224, 160]);
    let refused = PeSpec::from_manifest(&manifest_with(&spec)).expect_err("160 is 11.4 patches");
    assert!(matches!(refused, SpecError::Spec(_)), "{refused}");
    let plain = spec_of("PE-Core-L14-336");
    assert!(matches!(
        lower(&plain, (160, 160), Stop::Embedding),
        Err(SpecError::UnsupportedBucket { hw: (160, 160), .. })
    ));
}

/// The B16 recipe's spec with the rectangles of the crop geometries listed beside its square 224
/// (the form a converter that was given them writes: a square as its side, a rectangle as
/// `[height, width]`).
fn b16_with_rectangles() -> PeSpec {
    let all = variants();
    let mut spec = all["PE-Core-B16-224"].clone();
    spec["buckets"] = serde_json::json!([224, [192, 256], [128, 384], [256, 128]]);
    PeSpec::from_manifest(&manifest_with(&spec)).expect("a spec")
}

#[test]
fn a_rectangular_bucket_is_planned_and_served_beside_the_square_one() {
    let spec = b16_with_rectangles();
    for (hw, tokens) in [
        ((224, 224), 14 * 14 + 1),
        ((192, 256), 12 * 16 + 1),
        ((128, 384), 8 * 24 + 1),
        ((256, 128), 16 * 8 + 1),
    ] {
        let lowered = lower(&spec, hw, Stop::Embedding).unwrap_or_else(|e| panic!("{hw:?}: {e}"));
        assert_eq!(lowered.bucket.tokens, tokens, "{hw:?}");
        let plan = PePlan::of(&spec, hw, Precision::Fp32).unwrap_or_else(|e| panic!("{hw:?}: {e}"));
        assert_eq!(plan.hw(), hw);
    }
}

#[test]
fn a_bucket_the_manifest_does_not_list_is_refused_by_the_plan() {
    let spec = b16_with_rectangles();
    for hw in [(256, 192), (192, 192), (224, 256)] {
        assert!(
            matches!(
                PePlan::of(&spec, hw, Precision::Fp32),
                Err(PeError::Spec(SpecError::UnsupportedBucket { .. }))
            ),
            "{hw:?}"
        );
    }
}
