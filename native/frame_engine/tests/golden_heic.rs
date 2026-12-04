//! HEIC and HEIF photos on the host route (lane H1): the files of `tests/golden/heic`
//! (`make_corpus.py` generated every picture and the pixels pillow-heif 1.8.1 decodes from it) go
//! through `admit` and `decode_checked` as the engine's decode lane calls them.

use std::path::Path;

use frame_engine::colour::classify::{Kind, classify};
use frame_engine::host::{admit, decode_checked};
use serde_json::Value;
use sha2::{Digest, Sha256};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/heic");
/// The size gate the tests admit under (`OP_FRAME_ENGINE_MAX_MEGAPIXELS` is far above it).
const MAX_MEGAPIXELS: f64 = 100.0;

fn cases() -> Vec<Value> {
    let text = std::fs::read_to_string(Path::new(DIR).join("cases.json")).expect("cases.json");
    serde_json::from_str(&text).expect("cases.json is JSON")
}

fn file(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(DIR).join(name)).expect("a corpus file")
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The reference pixels come from libheif 1.23.6 (the engine image's version, which matches them
/// exactly); an older libheif on a development host (1.17.6 was measured) rounds the YCbCr to RGB
/// step one level apart, and the 10-bit to 8-bit step two.
const LEVELS: u8 = 1;
const TEN_BIT_LEVELS: u8 = 2;

/// The largest per-sample difference.
fn max_level_difference(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn every_corpus_file_decodes_to_the_pixels_pillow_heif_gives() {
    let mut failures = Vec::new();
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let data = file(case["file"].as_str().unwrap());
        let want_size = (
            u32::try_from(case["size"][0].as_u64().unwrap()).unwrap(),
            u32::try_from(case["size"][1].as_u64().unwrap()).unwrap(),
        );
        let admitted = match admit(&data, MAX_MEGAPIXELS) {
            Ok(a) => a,
            Err(status) => {
                failures.push(format!("{name}: admit answered {status}"));
                continue;
            }
        };
        if admitted.size != want_size {
            failures.push(format!(
                "{name}: upright size {:?}, want {want_size:?}",
                admitted.size
            ));
            continue;
        }
        let frame = match decode_checked(&data, admitted.size, admitted.scale) {
            Ok(f) => f,
            Err(status) => {
                failures.push(format!("{name}: decode answered {status}"));
                continue;
            }
        };
        let want = file(case["pixels"].as_str().unwrap());
        if frame.rgb.len() != want.len() {
            failures.push(format!(
                "{name}: {} bytes, want {}",
                frame.rgb.len(),
                want.len()
            ));
            continue;
        }
        let diff = max_level_difference(&frame.rgb, &want);
        let bound = if name == "ten_bit" {
            TEN_BIT_LEVELS
        } else {
            LEVELS
        };
        if diff > bound {
            failures.push(format!(
                "{name}: pixels differ by up to {diff} levels (bound {bound})"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_container_rotation_is_applied_once_and_the_exif_tag_is_not_applied_again() {
    // A phone writes both the `irot` box and the EXIF tag; libheif applies the box, and the
    // frame is upright with no further turn (`frame` 1: stored order).
    for (name, upright) in [
        ("orient_6_rotated.heic", (112, 160)),
        ("orient_5_transposed.heic", (112, 160)),
        ("orient_2_mirrored.heic", (160, 112)),
    ] {
        let data = file(name);
        let admitted = admit(&data, MAX_MEGAPIXELS).expect("admitted");
        assert_eq!(admitted.size, upright, "{name}");
        assert_eq!(admitted.frame, 1, "{name}");
        let frame = decode_checked(&data, admitted.size, admitted.scale).expect("decoded");
        assert_eq!((frame.width, frame.height), upright, "{name}");
    }
}

#[test]
fn the_embedded_profile_reaches_the_colour_step() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let admitted = admit(&file(case["file"].as_str().unwrap()), MAX_MEGAPIXELS).unwrap();
        match case["icc_sha256"].as_str() {
            None => assert!(
                admitted.icc.is_none(),
                "{name}: untagged photo has a profile"
            ),
            Some(digest) => {
                let icc = admitted
                    .icc
                    .unwrap_or_else(|| panic!("{name}: profile lost"));
                assert_eq!(hex(&icc), digest, "{name}");
                assert_eq!(
                    classify(&icc).0,
                    Kind::Convert,
                    "{name}: Display P3 is converted"
                );
            }
        }
    }
}

#[test]
fn a_damaged_file_fails_that_photo_with_the_decode_status() {
    let whole = file("rgb_420.heic");
    let mut damaged: Vec<(String, Vec<u8>)> = vec![
        ("empty".into(), Vec::new()),
        ("brand only".into(), whole[..24].to_vec()),
        (
            "not a picture".into(),
            [&whole[..12], &[0x5A; 400][..]].concat(),
        ),
    ];
    for cut in [whole.len() / 4, whole.len() / 2, whole.len() - 1] {
        damaged.push((format!("cut at {cut}"), whole[..cut].to_vec()));
    }
    for (what, data) in damaged {
        let answer = admit(&data, MAX_MEGAPIXELS)
            .and_then(|admitted| decode_checked(&data, admitted.size, admitted.scale).map(|_| ()));
        assert_eq!(answer, Err("decoder"), "{what}");
    }
}
