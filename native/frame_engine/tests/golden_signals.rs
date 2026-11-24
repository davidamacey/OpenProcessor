//! The CPU reference of the `signals` branch against numpy's integer sums
//! (`tests/golden/signals.json`, `scripts/codegen/frame_engine_signals_goldens.py`).

use frame_engine::branches::signals::{QUALITY_SUMS, host_sums};
use serde_json::Value;

const SIGNALS: &str = include_str!("golden/signals.json");

/// The generator's `pattern`, then its mode: a hash of `(x, y, channel)` in 32-bit arithmetic.
fn picture(w: usize, h: usize, mode: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h as u64 {
        for x in 0..w as u64 {
            for c in 0..3u64 {
                let v = (x * 73_856_093) ^ (y * 19_349_663) ^ (c * 83_492_791);
                let v = ((v & 0xFFFF_FFFF) * 2_654_435_761) & 0xFFFF_FFFF;
                let byte = (v >> 24) as u8;
                out.push(match mode {
                    "noise" => byte,
                    "dark" => byte >> 3,
                    "bright" => 255 - (byte >> 3),
                    other => panic!("unknown mode {other}"),
                });
            }
        }
    }
    out
}

fn n(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("a size")).expect("fits")
}

#[test]
fn host_sums_are_numpys_integer_sums() {
    let golden: Value = serde_json::from_str(SIGNALS).expect("signals goldens");
    assert_eq!(golden["exposure_low"], 5);
    assert_eq!(golden["exposure_high"], 250);
    let cases = golden["cases"].as_array().expect("cases");
    assert!(cases.len() >= 20);
    for case in cases {
        let (w, h) = (n(&case["w"]), n(&case["h"]));
        let mode = case["mode"].as_str().expect("a mode");
        let want: Vec<i64> = case["sums"]
            .as_array()
            .expect("sums")
            .iter()
            .map(|v| v.as_i64().expect("an integer"))
            .collect();
        assert_eq!(want.len(), QUALITY_SUMS, "{w} x {h} {mode}");
        let got = host_sums(&picture(w, h, mode), w, h).expect("sums");
        assert_eq!(got.to_vec(), want, "{w} x {h} {mode}");
    }
}

#[test]
fn a_picture_of_the_wrong_length_is_refused() {
    let err = host_sums(&[0; 11], 2, 2).expect_err("11 bytes are not 2 x 2 RGB");
    assert!(err.contains("12"), "{err}");
}
