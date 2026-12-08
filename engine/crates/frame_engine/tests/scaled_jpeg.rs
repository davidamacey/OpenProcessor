//! The reduced JPEG decode against Pillow (`docs/design/large_photo_decode_plan.md` section 13,
//! `scripts/codegen/frame_engine_scaled_goldens.py`). Three small JPEGs, each decoded at every
//! scale of the ladder: scales 1/2 and 1/4 against Pillow's `Image.draft` (libjpeg's own scaled
//! decode) and the others against Pillow's full decode shrunk by area, held to a PSNR floor.

use std::path::Path;

use frame_engine::host::decode;
use frame_engine::scale::Scale;
use serde_json::Value;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/scaled");

/// Peak signal to noise ratio of two 8-bit pictures, dB (infinite when equal).
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let squares: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(x.abs_diff(*y)).powi(2))
        .sum();
    if squares == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64.powi(2) / (squares / a.len() as f64)).log10()
}

fn document() -> Value {
    let text = std::fs::read_to_string(Path::new(DIR).join("cases.json")).expect("cases.json");
    serde_json::from_str(&text).expect("JSON")
}

#[test]
fn every_scale_of_every_file_is_what_pillow_gives() {
    let doc = document();
    let cases = doc["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 18);
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let data = std::fs::read(Path::new(DIR).join(case["file"].as_str().expect("file")))
            .expect("the input");
        let want = std::fs::read(Path::new(DIR).join(case["pixels"].as_str().expect("pixels")))
            .expect("the pixels");
        let n = |k: usize| u32::try_from(case["scale"][k].as_u64().expect("scale")).expect("fits");
        let frame = decode(
            &data,
            Scale {
                num: n(0),
                denom: n(1),
            },
        )
        .expect(name);
        let size = [u64::from(frame.width), u64::from(frame.height)];
        let want_size = [
            case["size"][0].as_u64().expect("w"),
            case["size"][1].as_u64().expect("h"),
        ];
        if size != want_size || frame.rgb.len() != want.len() {
            failures.push(format!("{name}: size {size:?}, Pillow {want_size:?}"));
            continue;
        }
        let db = psnr(&frame.rgb, &want);
        match case["rule"].as_str().expect("rule") {
            "exact" if frame.rgb != want => {
                failures.push(format!("{name}: not byte for byte ({db:.1} dB)"));
            }
            "psnr" if db < case["min_psnr_db"].as_f64().expect("floor") => {
                failures.push(format!("{name}: {db:.1} dB"));
            }
            _ => {}
        }
        println!("{name}: {db:.1} dB");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
