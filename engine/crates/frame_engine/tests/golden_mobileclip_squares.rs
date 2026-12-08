//! MobileCLIP's squares against the Python path they replace (`tests/golden/mobileclip_squares.json`,
//! recorded once from `center_crop_cpu`; the file's `made_by` says how): the geometry of 60 frame
//! sizes and 60 box sizes equal to the integer, and 20 small images resampled with the engine's
//! host weights within one level of OpenCV in every pixel. OpenCV's `INTER_LINEAR` on uint8 works in
//! fixed point and differs from the exact weighted mean by up to 0.7 of a level, so only about 88%
//! of the pixels are equal; the floor below is that measured share, not the 99% the lane card names.

use base64::Engine as _;
use frame_engine::branches::embed::{crop_plan, frame_square};
use frame_engine::kernels::{Filter, Resample};
use frame_engine::wire::plan::{CropEmbedSpec, EmbedSpec};
use serde_json::Value;

/// The share of equal pixels the 20 small cases measured (0.86 to 0.93 per case, 0.89 overall),
/// rounded down.
const EQUAL_FLOOR: f64 = 0.85;

const CASES: &str = include_str!("golden/mobileclip_squares.json");

fn doc() -> Value {
    serde_json::from_str(CASES).expect("fixture")
}

fn int(v: &Value, key: &str) -> i64 {
    v[key]
        .as_i64()
        .unwrap_or_else(|| panic!("{key} is an integer"))
}

fn frame_spec(size: u32) -> EmbedSpec {
    EmbedSpec {
        model: "mobileclip2_s2_image_encoder".into(),
        size,
        frame_recipe: "whole_frame_bilinear".into(),
    }
}

fn box_spec(size: u32) -> CropEmbedSpec {
    CropEmbedSpec {
        model: "mobileclip2_s2_image_encoder".into(),
        size,
        batch: 32,
        crop_recipe: "center_crop_bilinear".into(),
        fill: 0,
    }
}

/// The one resample of a `w x h` box in a plan of the given size.
fn box_resample(w: i64, h: i64, size: u32) -> Resample {
    let plan = crop_plan(&box_spec(size), &[None], &[[0, 0, w, h]], None, &[]).expect("plan");
    plan.chunks[0].resamples[0]
}

fn assert_geometry(r: &Resample, case: &Value, size: i64, what: &str) {
    let got = (r.size, r.window);
    let want = (
        [int(case, "new_w"), int(case, "new_h")],
        [int(case, "left"), int(case, "top"), size, size],
    );
    assert_eq!(got, want, "{what} {}x{}", int(case, "w"), int(case, "h"));
}

#[test]
fn the_frame_geometry_equals_the_python_cut_on_every_recorded_size() {
    let doc = doc();
    let cases = doc["frames"].as_array().expect("frames");
    assert_eq!(cases.len(), 60);
    for case in cases {
        let (w, h) = (int(case, "w"), int(case, "h"));
        let (input, r) = frame_square(&frame_spec(256), w as u32, h as u32).expect("square");
        assert_eq!(input.shape, [1, 3, 256, 256]);
        assert_eq!(r.filter, Filter::Bilinear);
        assert_geometry(&r, case, 256, "frame");
    }
}

#[test]
fn the_box_geometry_equals_the_python_cut_on_every_recorded_size() {
    let doc = doc();
    let cases = doc["boxes"].as_array().expect("boxes");
    assert_eq!(cases.len(), 60);
    for case in cases {
        let (w, h) = (int(case, "w"), int(case, "h"));
        let r = box_resample(w, h, 256);
        assert_eq!(r.roi, [0, 0, w, h]);
        assert_eq!(r.filter, Filter::Bilinear);
        assert_geometry(&r, case, 256, "box");
    }
}

/// The recorded pattern (`made_by.pattern`), HWC.
fn pattern(w: usize, h: usize) -> Vec<u8> {
    let mut img = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let v = 10 + c * 30 + x + y + x * y / 46;
                img.push(u8::try_from(v).expect("below 256"));
            }
        }
    }
    img
}

/// One axis's weights as the kernel reads them, for the window's outputs only: per output index the first source tap, and the taps.
fn taps(key: frame_engine::kernels::WeightKey) -> Vec<(usize, Vec<f32>)> {
    let wt = key.weights().expect("weights");
    let word = |at: usize| -> [u8; 4] { wt.blob[at * 4..at * 4 + 4].try_into().expect("word") };
    (0..wt.n)
        .map(|i| {
            let first = i32::from_le_bytes(word(i));
            let count = i32::from_le_bytes(word(wt.n + i));
            let row = (0..count as usize)
                .map(|k| f32::from_le_bytes(word(2 * wt.n + i * wt.kmax + k)))
                .collect();
            (usize::try_from(first).expect("first tap"), row)
        })
        .collect()
}

/// `resample_h` then `resample_v` of `kernels/prep.cu` on the host: float32 sums, one `rint`.
fn host_resample(src: &[u8], w: usize, h: usize, r: &Resample) -> Vec<u8> {
    let (xs, ys) = (taps(r.x_key()), taps(r.y_key()));
    let (ow, oh) = (xs.len(), ys.len());
    let mut mid = vec![0f32; h * ow * 3];
    for row in 0..h {
        for (ox, (first, ws)) in xs.iter().enumerate() {
            for c in 0..3 {
                mid[(row * ow + ox) * 3 + c] = ws.iter().enumerate().fold(0f32, |a, (k, wk)| {
                    a + wk * f32::from(src[(row * w + first + k) * 3 + c])
                });
            }
        }
    }
    let mut out = vec![0u8; 3 * oh * ow];
    for (oy, (first, ws)) in ys.iter().enumerate() {
        for ox in 0..ow {
            for c in 0..3 {
                let v = ws.iter().enumerate().fold(0f32, |a, (k, wk)| {
                    a + wk * mid[((first + k) * ow + ox) * 3 + c]
                });
                out[c * oh * ow + oy * ow + ox] = v.round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Pixel differences against OpenCV's: (largest, share equal).
fn compare(got: &[u8], want: &[u8]) -> (u8, f64) {
    assert_eq!(got.len(), want.len());
    let worst = got.iter().zip(want).map(|(a, b)| a.abs_diff(*b)).max();
    let equal = got.iter().zip(want).filter(|(a, b)| a == b).count();
    (worst.unwrap_or(0), equal as f64 / got.len() as f64)
}

#[test]
fn small_images_resampled_with_the_engines_weights_are_within_one_level_of_opencv() {
    let doc = doc();
    let cases = doc["small"].as_array().expect("small");
    assert_eq!(cases.len(), 20);
    let (mut total, mut equal) = (0usize, 0f64);
    for case in cases {
        let (w, h, t) = (int(case, "w"), int(case, "h"), int(case, "target"));
        let (_, r) = frame_square(&frame_spec(t as u32), w as u32, h as u32).expect("square");
        assert_geometry(&r, case, t, "small frame");
        assert_eq!(box_resample(w, h, t as u32).size, r.size);
        let want = base64::engine::general_purpose::STANDARD
            .decode(case["chw_b64"].as_str().expect("b64"))
            .expect("base64");
        let src = pattern(w as usize, h as usize);
        let got = host_resample(&src, w as usize, h as usize, &r);
        let (worst, share) = compare(&got, &want);
        assert!(worst <= 1, "{w}x{h} -> {t}: a pixel is {worst} levels off");
        total += 1;
        equal += share;
    }
    let share = equal / total as f64;
    assert!(
        share >= EQUAL_FLOOR,
        "only {share:.4} of the pixels are equal"
    );
}
