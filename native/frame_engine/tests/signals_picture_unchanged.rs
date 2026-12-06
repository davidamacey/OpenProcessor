//! The `signals` picture does not move when the renditions resample in linear light: blur, exposure
//! and colours keep one scale in a library (chapter 9 INTERFACE fact 4). The picture the Rust
//! encoded-value path makes and its five sums are held, byte for byte, to a float32 emulation of
//! the old kernel loop (`tests/golden/linear/signals_picture.json`,
//! `scripts/codegen/frame_engine_pixel_goldens.py`); `golden_signals.rs` keeps holding `host_sums`
//! to numpy and is not changed.

use frame_engine::branches::derivatives::{self, host_resample};
use frame_engine::branches::signals::{self, host_sums};
use frame_engine::kernels::{Filter, Light, PREP_SOURCE, Resample};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[path = "golden/linear/support.rs"]
#[expect(dead_code, reason = "the photo rows are the other tests'")]
mod support;

const GOLDEN: &str = include_str!("golden/linear/signals_picture.json");

fn golden() -> (Value, (u32, u32), (u32, u32)) {
    let g: Value = serde_json::from_str(GOLDEN).expect("JSON");
    let n = |k: &str| u32::try_from(g[k].as_u64().expect("a size")).expect("fits");
    let (size, out) = ((n("w"), n("h")), (n("out_w"), n("out_h")));
    (g, size, out)
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn the_signals_picture_and_its_sums_are_the_encoded_value_ones_byte_for_byte() {
    let (g, size, out) = golden();
    let src = support::make("noise", size.0 as usize, size.1 as usize);
    let picture = host_resample(&src, size, out, Light::Encoded).expect("picture");
    assert_eq!(hex(&picture), g["picture_sha256"].as_str().expect("a hash"));
    let sums = host_sums(&picture, out.0 as usize, out.1 as usize).expect("sums");
    let want: Vec<i64> = g["sums"]
        .as_array()
        .expect("sums")
        .iter()
        .map(|v| v.as_i64().expect("an integer"))
        .collect();
    assert_eq!(sums.to_vec(), want);
}

#[test]
fn linear_light_would_move_the_picture_so_the_flag_is_what_keeps_it_still() {
    let (g, size, out) = golden();
    let src = support::make("noise", size.0 as usize, size.1 as usize);
    let linear = host_resample(&src, size, out, Light::Linear).expect("picture");
    assert_ne!(hex(&linear), g["picture_sha256"].as_str().expect("a hash"));
}

#[test]
fn the_signals_resample_is_the_plain_lanczos_one_and_the_encoded_kernels_run_it() {
    let (_, (w, h), out) = golden();
    let picture = signals::plan(w, h).expect("a plan");
    assert_eq!(picture.size, out);
    assert_eq!(
        picture.resample,
        Some(Resample {
            roi: [0, 0, i64::from(w), i64::from(h)],
            size: [i64::from(out.0), i64::from(out.1)],
            window: [0, 0, i64::from(out.0), i64::from(out.1)],
            dst_offset: 0,
            plane: i64::from(out.0) * i64::from(out.1),
            row_stride: i64::from(out.0),
            filter: Filter::Lanczos,
        })
    );
    // the same plan the renditions make: the flag is chosen by whoever renders, not by the plan
    let spec = frame_engine::wire::plan::RenditionSpec {
        name: "q".into(),
        side: signals::LONG_EDGE,
        quality: 0,
        format: "jpeg".into(),
    };
    let planned = derivatives::plan(w, h, &[spec], gpu_frame::Chroma::default())
        .expect("a plan")
        .pop()
        .expect("one");
    assert_eq!(planned.resample, picture.resample);
    assert_eq!(Light::Encoded.entry_points(), ("resample_h", "resample_v"));
    assert!(PREP_SOURCE.contains("void resample_h(RESAMPLE_H_PARAMS) { resample_h_body<false>("));
    assert!(PREP_SOURCE.contains("void resample_v(RESAMPLE_V_PARAMS) { resample_v_body<false>("));
}
