//! Rectangular `(height, width)` shape buckets of the PE tower (plan 14, card TK8): the tables, the
//! reference forward and the lowered host program against `PyTorch`'s tensors at non-square inputs
//! (`tests/fixtures/make_rect_fixtures.py`), the manifest forms of a bucket, and the long and tall
//! buckets of the crop geometries (128 x 384 and 256 x 128) planned and lowered to launches.

mod common;

use common::{Golden, assert_close, assert_lowering_matches_host, fixture, tiny};
use vit_rs::SpecError;
use vit_rs::arch::{PeSpec, Stop, lower};
use vit_rs::exec::HostSession;
use vit_rs::manifest::Manifest;
use vit_rs::plan;
use vit_rs::reference::forward;
use vit_rs::weights::tables::{interpolate_grid, rope_tables_interleaved};

/// The sizes the fixture holds every stage of: a landscape (6 x 8 patches) and a portrait (8 x 6).
const FULL: [(usize, usize); 2] = [(24, 32), (32, 24)];
/// The long-sequence size, 48 x 64 patches (3073 tokens): pooled vector and embedding only.
const LONG: (usize, usize) = (192, 256);

fn rect_golden() -> Golden {
    Golden::open_file(&fixture("tiny_pe").join("golden_rect.safetensors"))
}

/// The tiny model with the rectangles of the fixture listed as buckets, as a converter that was
/// given them would list them.
fn tiny_rect() -> (PeSpec, vit_rs::weights::Checkpoint) {
    let (_, mut spec, ckpt) = tiny();
    spec.buckets.extend(FULL);
    spec.buckets.push(LONG);
    (spec, ckpt)
}

/// The tiny spec with `buckets` listed in the manifest's two forms.
fn spec_with_buckets(buckets: serde_json::Value) -> Result<PeSpec, SpecError> {
    let (mut manifest, _, _) = tiny();
    manifest.spec["buckets"] = buckets;
    PeSpec::from_manifest(&manifest)
}

#[test]
fn the_tables_of_a_rectangular_grid_match_pytorch() {
    let (spec, ckpt) = tiny_rect();
    let g = rect_golden();
    let w = spec.width;
    for (h, wd) in FULL {
        let bucket = spec.bucket((h, wd)).expect("a bucket");
        let grid = (bucket.grid_h, bucket.grid_w);
        let (cos, sin) = rope_tables_interleaved(spec.head_dim(), grid, spec.rope_theta);
        assert_close(
            &format!("{h}x{wd} rope cos"),
            &cos,
            &g.f32s(&format!("r{h}x{wd}/rope_cos")),
            1e-5,
        );
        assert_close(
            &format!("{h}x{wd} rope sin"),
            &sin,
            &g.f32s(&format!("r{h}x{wd}/rope_sin")),
            1e-5,
        );
        let pos = ckpt.get("positional_embedding").expect("positions");
        let patches = interpolate_grid(&pos[w..], 8, grid, w);
        let table: Vec<f32> = pos[..w].iter().chain(&patches).copied().collect();
        assert_close(
            &format!("{h}x{wd} position embedding"),
            &table,
            &g.f32s(&format!("r{h}x{wd}/posemb")),
            1e-6,
        );
    }
}

#[test]
fn the_reference_forward_matches_pytorch_at_every_stage_of_a_rectangle() {
    let (spec, ckpt) = tiny_rect();
    let g = rect_golden();
    for (h, w) in FULL {
        for k in 0..2 {
            let prefix = format!("r{h}x{w}/{k}");
            let stages =
                forward(&spec, &ckpt, (h, w), &g.u8s(&format!("{prefix}/image"))).expect("a pass");
            assert_close(
                &format!("{prefix} embedded"),
                &stages.embedded,
                &g.f32s(&format!("{prefix}/embedded")),
                1e-4,
            );
            for (i, block) in stages.blocks.iter().enumerate() {
                assert_close(
                    &format!("{prefix} block {i}"),
                    block,
                    &g.f32s(&format!("{prefix}/block.{i}")),
                    1e-4,
                );
            }
            assert_close(
                &format!("{prefix} normed"),
                &stages.normed,
                &g.f32s(&format!("{prefix}/normed")),
                1e-4,
            );
            assert_close(
                &format!("{prefix} pooled"),
                &stages.pooled,
                &g.f32s(&format!("{prefix}/pooled")),
                1e-4,
            );
            assert_close(
                &format!("{prefix} embedding"),
                &stages.embedding,
                &g.f32s(&format!("{prefix}/embedding")),
                1e-4,
            );
        }
    }
}

#[test]
fn the_reference_forward_matches_pytorch_at_192_by_256() {
    let (spec, ckpt) = tiny_rect();
    let g = rect_golden();
    let (h, w) = LONG;
    let prefix = format!("r{h}x{w}/0");
    let stages = forward(&spec, &ckpt, LONG, &g.u8s(&format!("{prefix}/image"))).expect("a pass");
    assert_eq!(stages.normed.len(), (48 * 64 + 1) * spec.width);
    assert_close(
        "192x256 pooled",
        &stages.pooled,
        &g.f32s(&format!("{prefix}/pooled")),
        1e-4,
    );
    assert_close(
        "192x256 embedding",
        &stages.embedding,
        &g.f32s(&format!("{prefix}/embedding")),
        1e-4,
    );
}

#[test]
fn the_lowered_program_matches_the_reference_at_a_rectangle() {
    let (spec, ckpt) = tiny_rect();
    let g = rect_golden();
    for (h, w) in FULL {
        let images: Vec<Vec<u8>> = (0..2)
            .map(|k| g.u8s(&format!("r{h}x{w}/{k}/image")))
            .collect();
        let got = HostSession::new(&spec, &ckpt, (h, w), Stop::Embedding)
            .expect("a session")
            .run(2, &images.concat())
            .expect("a run");
        let per = got.len() / 2;
        for k in 0..2 {
            assert_close(
                &format!("{h}x{w} image {k} embedding"),
                &got[k * per..(k + 1) * per],
                &g.f32s(&format!("r{h}x{w}/{k}/embedding")),
                2e-4,
            );
        }
    }
}

#[test]
fn the_long_and_the_tall_bucket_plan_and_lower() {
    let (_, mut spec, _) = tiny();
    let shapes = [(128, 384), (256, 128)];
    spec.buckets.extend(shapes);
    for hw in shapes {
        let bucket = spec.bucket(hw).expect("a bucket");
        assert_eq!(bucket.tokens, bucket.grid_h * bucket.grid_w + 1, "{hw:?}");
        let lowered = lower(&spec, hw, Stop::Embedding).expect("lowers");
        lowered.program.validate().expect("a valid program");
        let arena = plan::arena(&lowered.program, 2).expect("a plan");
        assert!(arena.total_bytes > 0, "{hw:?}");
        assert!(
            assert_lowering_matches_host(&lowered.program, 1) > 0,
            "{hw:?}"
        );
    }
    assert_eq!(
        spec.bucket((128, 384)).expect("a bucket").tokens,
        32 * 96 + 1
    );
    assert_eq!(
        spec.bucket((256, 128)).expect("a bucket").tokens,
        64 * 32 + 1
    );
}

#[test]
fn a_bucket_is_a_number_or_a_height_and_width_in_the_manifest() {
    let spec = spec_with_buckets(serde_json::json!([32, [24, 32], [32, 24]])).expect("a spec");
    assert_eq!(spec.buckets, vec![(32, 32), (24, 32), (32, 24)]);
    assert!(spec.bucket((24, 32)).is_ok());
    // A rectangle is its own bucket: (32, 24) is not the square 24 and not the landscape.
    let squares = spec_with_buckets(serde_json::json!([32, 24])).expect("a spec");
    assert!(matches!(
        squares.bucket((24, 32)),
        Err(SpecError::UnsupportedBucket { hw: (24, 32), .. })
    ));
}

/// The folder the converter's writer produced (`fixtures/make_rect_manifest.py`, which calls
/// `export/weights/pe.py::bucket_forms`): the spec reader takes the manifest as Python wrote it.
#[test]
fn a_manifest_the_converter_wrote_with_rectangular_buckets_is_read() {
    let manifest = Manifest::read(&fixture("tiny_pe_rect")).expect("the fixture's model.json");
    let spec = PeSpec::from_manifest(&manifest).expect("the fixture's spec");
    assert_eq!(spec.buckets, vec![(32, 32), (24, 32), (32, 24), (192, 256)]);
    let landscape = spec.bucket((24, 32)).expect("a bucket");
    assert_eq!((landscape.grid_h, landscape.grid_w), (6, 8));
    assert_eq!(landscape.tokens, 6 * 8 + 1);
    let long = spec.bucket((192, 256)).expect("a bucket");
    assert_eq!(
        (long.grid_h, long.grid_w, long.tokens),
        (48, 64, 48 * 64 + 1)
    );
    // The square 32 is the same bucket as in the square manifest.
    assert_eq!(spec.bucket((32, 32)).expect("a bucket").tokens, 8 * 8 + 1);
}

#[test]
fn a_malformed_or_unbuilt_bucket_is_refused() {
    for (what, buckets) in [
        (
            "a side that is not whole patches",
            serde_json::json!([[24, 30]]),
        ),
        ("a zero side", serde_json::json!([[0, 32]])),
        ("three numbers", serde_json::json!([[24, 32, 8]])),
        ("one number", serde_json::json!([[24]])),
        ("a string", serde_json::json!(["24x32"])),
        ("no buckets", serde_json::json!([])),
    ] {
        assert!(
            matches!(spec_with_buckets(buckets), Err(SpecError::Spec(_))),
            "{what}"
        );
    }
}

#[test]
fn a_rectangle_the_manifest_does_not_list_is_refused() {
    let (_, spec, ckpt) = tiny();
    assert!(matches!(
        lower(&spec, (24, 32), Stop::Embedding),
        Err(SpecError::UnsupportedBucket { hw: (24, 32), .. })
    ));
    assert!(matches!(
        forward(&spec, &ckpt, (24, 32), &[0; 3 * 24 * 32]),
        Err(vit_rs::reference::ReferenceError::Spec(
            SpecError::UnsupportedBucket { .. }
        ))
    ));
}
