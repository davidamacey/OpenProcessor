//! The linear-light resample's CPU twin (`derivatives::host_resample`) against the float64 Python
//! reference (`tests/golden/linear/renditions.json`, `scripts/codegen/frame_engine_pixel_goldens.py`),
//! and the table the kernel holds against the one the twin decodes with. No GPU: the kernel itself is
//! held to the same reference by `golden_linear_renditions.rs` at the wave.

use base64::Engine as _;
use frame_engine::branches::derivatives::host_resample;
use frame_engine::colour::curves::srgb_decode_table;
use frame_engine::geometry::fit_size;
use frame_engine::kernels::{Light, PREP_SOURCE};
use serde_json::Value;

#[path = "golden/linear/support.rs"]
mod support;

const RENDITIONS: &str = include_str!("golden/linear/renditions.json");
/// The bar of the card: no sample more than one level off, 0.25 level off on average.
const MAX_LEVELS: u8 = 1;
const MEAN_LEVELS: f64 = 0.25;

fn case_inputs(case: &Value) -> (String, (u32, u32), (u32, u32), Vec<u8>) {
    let n = |k: &str| u32::try_from(case[k].as_u64().expect("a size")).expect("fits");
    let name = case["pattern"].as_str().expect("a pattern").to_owned();
    let (size, out) = ((n("w"), n("h")), (n("out_w"), n("out_h")));
    let want = base64::engine::general_purpose::STANDARD
        .decode(case["linear_rgb_b64"].as_str().expect("pixels"))
        .expect("base64");
    (name, size, out, want)
}

/// The largest and the mean absolute difference in levels.
fn distance(got: &[u8], want: &[u8]) -> (u8, f64) {
    assert_eq!(got.len(), want.len());
    let worst = got.iter().zip(want).map(|(a, b)| a.abs_diff(*b)).max();
    let total: u64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    (worst.unwrap_or(0), total as f64 / got.len() as f64)
}

fn golden() -> Vec<Value> {
    let doc: Value = serde_json::from_str(RENDITIONS).expect("JSON");
    let cases = doc["cases"].as_array().expect("cases").clone();
    assert!(cases.len() >= 10);
    cases
}

#[test]
fn the_kernels_table_is_the_decode_the_twin_uses_to_the_bit() {
    let from = PREP_SOURCE
        .find("SRGB_TO_LINEAR[256] = {")
        .expect("the table");
    let body = &PREP_SOURCE[from..];
    let body = &body[body.find('{').expect("open") + 1..body.find("};").expect("close")];
    let in_source: Vec<f32> = body
        .split(',')
        .map(|v| {
            v.trim()
                .trim_end_matches('f')
                .parse::<f32>()
                .expect("a float literal")
        })
        .collect();
    let table = srgb_decode_table();
    assert_eq!(in_source.len(), 256);
    for (code, (a, b)) in in_source.iter().zip(table).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "code {code}");
    }
    assert_eq!(table[0], 0.0);
    assert_eq!(table[255], 1.0);
}

#[test]
fn the_twin_is_within_a_level_of_the_float64_reference() {
    for case in golden() {
        let (name, size, out, want) = case_inputs(&case);
        assert_eq!(
            fit_size(
                i64::from(size.0),
                i64::from(size.1),
                i64::from(out.0.max(out.1))
            ),
            (i64::from(out.0), i64::from(out.1)),
            "{name}: the golden's size is the engine's"
        );
        let src = support::make(&name, size.0 as usize, size.1 as usize);
        let got = host_resample(&src, size, out, Light::Linear).expect("resample");
        let (worst, mean) = distance(&got, &want);
        assert!(
            worst <= MAX_LEVELS,
            "{name} {size:?} -> {out:?}: {worst} levels off"
        );
        assert!(
            mean <= MEAN_LEVELS,
            "{name} {size:?} -> {out:?}: {mean} levels off on average"
        );
    }
}

#[test]
fn run_over_the_encoded_values_the_twin_fails_where_detail_is_fine_and_dark() {
    let mut failed = Vec::new();
    for case in golden() {
        let (name, size, out, want) = case_inputs(&case);
        let src = support::make(&name, size.0 as usize, size.1 as usize);
        let got = host_resample(&src, size, out, Light::Encoded).expect("resample");
        let (worst, _) = distance(&got, &want);
        if worst > MAX_LEVELS {
            failed.push((name, worst));
        }
    }
    for name in [
        "stripes",
        "checker",
        "dark_detail",
        "bright_detail",
        "line_on_black",
    ] {
        assert!(
            failed.iter().any(|(n, worst)| n == name && *worst > 20),
            "{name} should be far off when averaged in sRGB: {failed:?}"
        );
    }
}

#[test]
fn black_and_white_columns_average_to_the_light_halfway_not_the_code_halfway() {
    let src = support::make("stripes", 512, 384);
    let mid = |light| {
        let out = host_resample(&src, (512, 384), (64, 48), light).expect("resample");
        out[(24 * 64 + 32) * 3]
    };
    assert_eq!(mid(Light::Encoded), 128);
    assert_eq!(mid(Light::Linear), 188);
}

#[test]
fn a_flat_grey_picture_is_unchanged() {
    let src = support::make("flat_grey", 300, 200);
    for light in [Light::Encoded, Light::Linear] {
        let out = host_resample(&src, (300, 200), (48, 32), light).expect("resample");
        assert!(out.iter().all(|v| *v == 117), "{light:?}");
    }
}

/// The mean linear light of 8-bit samples.
fn mean_light(rgb: &[u8]) -> f64 {
    let table = srgb_decode_table();
    rgb.iter()
        .map(|v| f64::from(table[usize::from(*v)]))
        .sum::<f64>()
        / rgb.len() as f64
}

#[test]
fn a_one_pixel_white_line_on_grey_keeps_its_mean_brightness_within_one_percent() {
    let src = support::make("line_on_grey", 400, 300);
    let before = mean_light(&src);
    let linear = host_resample(&src, (400, 300), (40, 30), Light::Linear).expect("resample");
    let kept = mean_light(&linear) / before;
    assert!(
        (kept - 1.0).abs() <= 0.01,
        "linear light keeps {kept} of the brightness"
    );
}

/// Lanczos has negative lobes. On black they clamp to zero, so the clamped picture holds more light
/// than the line did: a property of the filter that the float64 reference shares and today's engine
/// shows in encoded values. The twin must hold the same light as the reference, not more.
#[test]
fn a_white_line_on_black_holds_the_references_light() {
    let case = golden()
        .into_iter()
        .find(|c| c["pattern"] == "line_on_black")
        .expect("the case");
    let (name, size, out, want) = case_inputs(&case);
    let src = support::make(&name, size.0 as usize, size.1 as usize);
    let got = host_resample(&src, size, out, Light::Linear).expect("resample");
    let (twin, reference) = (mean_light(&got), mean_light(&want));
    assert!(
        (twin / reference - 1.0).abs() <= 0.01,
        "{twin} against {reference}"
    );
    let encoded = host_resample(&src, size, out, Light::Encoded).expect("resample");
    assert!(
        mean_light(&encoded) < 0.5 * mean_light(&src),
        "the encoded average is far darker"
    );
}

#[test]
fn a_wrong_byte_count_or_an_empty_size_is_refused() {
    assert!(host_resample(&[0; 10], (2, 2), (1, 1), Light::Linear).is_err());
    assert!(host_resample(&[0; 12], (2, 2), (0, 1), Light::Linear).is_err());
}

#[test]
#[ignore = "owed to the wave: needs OP_LINEAR_PHOTO_REFS made by frame_engine_pixel_goldens.py --photos"]
fn the_twin_is_within_a_level_of_the_reference_on_public_photos() {
    let photos = support::photo_refs();
    assert!(photos.len() >= 20, "{} photos", photos.len());
    for photo in photos {
        for (side, want) in &photo.renditions {
            let (w, h) = photo.size;
            let (ow, oh) = fit_size(i64::from(w), i64::from(h), i64::from(*side));
            let out = (u32::try_from(ow).expect("w"), u32::try_from(oh).expect("h"));
            let got = host_resample(&photo.rgb, photo.size, out, Light::Linear).expect("resample");
            let (worst, mean) = distance(&got, want);
            assert!(
                worst <= MAX_LEVELS,
                "{} at {side}: {worst} levels off",
                photo.stem
            );
            assert!(
                mean <= MEAN_LEVELS,
                "{} at {side}: {mean} on average",
                photo.stem
            );
        }
    }
}
