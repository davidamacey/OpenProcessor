//! The photo formats chapter 9 added (AVIF, JPEG XL, JPEG 2000, Photoshop, SVG, MPO, Insta360
//! `.insp`) through `admit` and `decode_checked` as the engine's decode lane calls them. The files
//! of `tests/golden/formats` and the pixels they must decode to were written by
//! `scripts/codegen/frame_engine_formats_corpus.py`: encoders and references that are not the
//! engine's decoders (Pillow 13's libavif and OpenJPEG, the libjxl test data's reference PNG).

use std::path::Path;

use frame_engine::host::{admit, decode_checked};
use serde_json::Value;
use sha2::{Digest, Sha256};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/formats");
/// The size gate the tests admit under.
const MAX_MEGAPIXELS: f64 = 100.0;

fn cases() -> Vec<Value> {
    let text = std::fs::read_to_string(Path::new(DIR).join("cases.json")).expect("cases.json");
    serde_json::from_str(&text).expect("cases.json is JSON")
}

fn file(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(DIR).join(name)).expect("a corpus file")
}

fn named(name: &str) -> Vec<u8> {
    let case = cases()
        .into_iter()
        .find(|c| c["name"] == name)
        .expect("a case");
    file(case["file"].as_str().expect("a file name"))
}

/// What the decode lane makes of a file: the admitted size and profile, then the upright frame.
/// A decoded frame: width, height, RGB pixels and the embedded profile.
type Decoded = (u32, u32, Vec<u8>, Option<Vec<u8>>);

fn decoded(data: &[u8]) -> Result<Decoded, &'static str> {
    let admitted = admit(data, MAX_MEGAPIXELS)?;
    let frame = decode_checked(data, admitted.size, admitted.scale)?;
    Ok((frame.width, frame.height, frame.rgb, admitted.icc))
}

fn max_level_difference(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn the_corpus_files_are_the_ones_the_script_wrote() {
    for case in cases() {
        let data = file(case["file"].as_str().unwrap());
        let sha: String = Sha256::digest(&data)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(sha, case["sha256"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn every_format_decodes_to_the_reference_pixels_within_its_tolerance() {
    let mut failures = Vec::new();
    for case in cases().iter().filter(|c| c["expect"] == "ok") {
        let name = case["name"].as_str().unwrap();
        let got = match decoded(&file(case["file"].as_str().unwrap())) {
            Ok(g) => g,
            Err(status) => {
                failures.push(format!("{name}: answered {status}"));
                continue;
            }
        };
        let want_size = (
            u32::try_from(case["size"][0].as_u64().unwrap()).unwrap(),
            u32::try_from(case["size"][1].as_u64().unwrap()).unwrap(),
        );
        if (got.0, got.1) != want_size {
            failures.push(format!(
                "{name}: size {:?}, want {want_size:?}",
                (got.0, got.1)
            ));
            continue;
        }
        let want = file(case["pixels"].as_str().unwrap());
        let levels = u8::try_from(case["levels"].as_u64().unwrap()).unwrap();
        let worst = if got.2.len() == want.len() {
            max_level_difference(&got.2, &want)
        } else {
            u8::MAX
        };
        if worst > levels {
            failures.push(format!(
                "{name}: {worst} levels from the reference, allowed {levels}"
            ));
        }
        if got.3.is_some() != case.get("icc").is_some_and(|v| v == true) {
            failures.push(format!(
                "{name}: embedded profile {:?}",
                got.3.as_ref().map(Vec::len)
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_truncated_or_unsupported_file_of_each_format_is_a_decoder_fault() {
    let mut failures = Vec::new();
    let mut seen = 0;
    for case in cases().iter().filter(|c| c["expect"] == "decoder") {
        seen += 1;
        let name = case["name"].as_str().unwrap();
        match decoded(&file(case["file"].as_str().unwrap())) {
            Err("decoder") => {}
            other => failures.push(format!("{name}: {:?}", other.map(|f| (f.0, f.1)))),
        }
    }
    assert!(seen >= 10, "{seen} cases");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The pixel at `(x, y)` of a decoded frame.
fn pixel(frame: &Decoded, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * frame.0 + x) * 3) as usize;
    [frame.2[at], frame.2[at + 1], frame.2[at + 2]]
}

#[test]
fn an_svg_is_drawn_at_the_largest_rendition_side_on_white() {
    let frame = decoded(&named("svg_flat")).expect("decodes");
    assert_eq!((frame.0, frame.1), (1600, 800));
    assert_eq!(pixel(&frame, 100, 100), [230, 20, 20]);
    assert_eq!(pixel(&frame, 1500, 100), [20, 40, 220]);
    assert_eq!(pixel(&frame, 1500, 700), [255, 255, 255]);
}

#[test]
fn an_svg_with_a_script_or_an_external_reference_is_drawn_without_them() {
    let frame = decoded(&named("svg_external_and_script")).expect("decodes");
    assert_eq!(
        pixel(&frame, 100, 100),
        [230, 20, 20],
        "the shapes are drawn"
    );
    // the three <image> elements name a local file, a loopback URL and a file: URL; none is read
    assert_eq!(pixel(&frame, 1200, 400), [255, 255, 255]);
    assert_eq!(pixel(&frame, 1500, 100), [255, 255, 255]);
}

#[test]
fn an_mpo_is_its_first_frame_and_an_insp_keeps_its_trailer_unread() {
    let mpo = named("mpo_rgb");
    let soi = mpo.windows(3).filter(|w| *w == [0xFF, 0xD8, 0xFF]).count();
    assert!(soi >= 2, "two pictures in the file, found {soi}");
    assert!(
        mpo.windows(4).any(|w| w == b"MPF\0"),
        "the multi-picture index"
    );
    let insp = named("insp_rgb");
    assert!(insp.ends_with(b"8db42d694ccc418790edff439fe026bf"));
}

#[test]
fn a_photoshop_file_beyond_8_bit_rgb_or_grey_is_refused_by_the_decoder_fault() {
    for name in ["psd_cmyk", "psd_rgb16", "psd_psb"] {
        assert_eq!(decoded(&named(name)).map(|f| f.0), Err("decoder"), "{name}");
    }
}

#[test]
fn a_jpeg_xl_file_cut_anywhere_after_its_header_is_a_decoder_fault_not_a_picture() {
    let whole = named("jxl_traffic");
    assert!(decoded(&whole).is_ok());
    let mut wrongly_decoded = Vec::new();
    for tenths in 1..=9usize {
        for back in [0usize, 1, 7] {
            let at = (whole.len() * tenths / 10).saturating_sub(back);
            if at < 64 || at >= whole.len() {
                continue;
            }
            if let Ok(frame) = decoded(&whole[..at]) {
                wrongly_decoded.push(format!("{at} of {}: {}x{}", whole.len(), frame.0, frame.1));
            }
        }
    }
    assert!(wrongly_decoded.is_empty(), "{}", wrongly_decoded.join("\n"));
}

/// A file the decode lane admits or refuses from its header alone: the answer of `admit`.
fn admitted(data: &[u8]) -> Result<(u32, u32), &'static str> {
    admit(data, MAX_MEGAPIXELS).map(|a| a.size)
}

/// Bits of a JPEG XL header, least significant bit of each byte first.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    used: usize,
}

impl Bits {
    fn put(&mut self, value: u32, count: usize) {
        for i in 0..count {
            if self.used.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let bit = u8::from((value >> i) & 1 == 1) << (self.used % 8);
            *self.bytes.last_mut().expect("a byte was just pushed") |= bit;
            self.used += 1;
        }
    }
}

/// A bare JPEG XL codestream that claims `side` by `side` (side at most 262,144) and holds nothing
/// else: the size header, then default image metadata.
fn jxl_header_only(side: u32) -> Vec<u8> {
    let mut bits = Bits::default();
    bits.put(0, 1); // not small
    bits.put(2, 2); // height: the 18-bit form
    bits.put(side - 1, 18);
    bits.put(0, 3); // no fixed ratio
    bits.put(2, 2); // width: the 18-bit form
    bits.put(side - 1, 18);
    bits.put(1, 1); // image metadata all default
    bits.put(1, 1); // and its default opsin matrix and upsampling weights
    [vec![0xFF, 0x0A], bits.bytes].concat()
}

/// A bare JPEG 2000 codestream whose SIZ marker claims `side` by `side`.
fn j2k_header_only(side: u32) -> Vec<u8> {
    let mut v = vec![0xFF, 0x4F, 0xFF, 0x51, 0, 41, 0, 0];
    v.extend_from_slice(&side.to_be_bytes());
    v.extend_from_slice(&side.to_be_bytes());
    v.extend_from_slice(&[0; 8]);
    v
}

/// A Photoshop header that claims `side` by `side`, 8-bit RGB, and holds nothing else.
fn psd_header_only(side: u32) -> Vec<u8> {
    let mut v = b"8BPS".to_vec();
    v.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, 0, 0, 3]);
    v.extend_from_slice(&side.to_be_bytes());
    v.extend_from_slice(&side.to_be_bytes());
    v.extend_from_slice(&[0, 8, 0, 3]);
    v
}

/// The real AVIF with the size its `ispe` box states changed to `side` by `side`.
fn avif_claiming(side: u32) -> Vec<u8> {
    let mut v = named("avif_rgb");
    let at = v
        .windows(4)
        .position(|w| w == b"ispe")
        .expect("an ispe box")
        + 8;
    v[at..at + 4].copy_from_slice(&side.to_be_bytes());
    v[at + 4..at + 8].copy_from_slice(&side.to_be_bytes());
    v
}

#[test]
fn a_header_that_claims_too_many_pixels_is_huge_before_any_decoder_allocates() {
    let mut failures = Vec::new();
    for (name, file) in [
        ("jp2 SIZ", j2k_header_only(40_000)),
        ("psd", psd_header_only(40_000)),
        ("jxl", jxl_header_only(262_144)),
    ] {
        match admitted(&file) {
            Err("huge") => {}
            other => failures.push(format!("{name}: {other:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_avif_claiming_more_than_the_ceiling_is_refused_before_any_pixel_is_decoded() {
    // libheif 1.17 refuses a side over 32768 when it opens the container (`decoder`). From 1.18
    // libheif enforces its pixel limit (2^30, the engine's ceiling too) only when it decodes
    // (`ImageItem::decode_image`), so opening succeeds and the engine's own gate answers `huge`
    // first; the engine image ships libheif 1.23.6 (`heif-info` on this file there opens it and
    // reports 40000x40000). Either way no decoder runs.
    let [major, minor, _] = libheif_rs::LibHeif::new().version();
    let expected = if (major, minor) < (1, 18) {
        "decoder"
    } else {
        "huge"
    };
    assert_eq!(admitted(&avif_claiming(40_000)).err(), Some(expected));
}

#[test]
fn the_crafted_photoshop_slices_file_decodes_without_reading_the_slices() {
    // 1 by 1 RGB with a version 7 slices resource whose descriptor claims 0xFFFFFFFF items: the
    // composite reader skips every resource but the profile, so nothing is sized from the count
    let mut body = 7i32.to_be_bytes().to_vec();
    body.extend_from_slice(&[0; 20]);
    body.extend_from_slice(&16i32.to_be_bytes());
    body.extend_from_slice(&[0; 8]);
    body.extend_from_slice(&u32::MAX.to_be_bytes());
    let mut resource = b"8BIM".to_vec();
    resource.extend_from_slice(&1050u16.to_be_bytes());
    resource.extend_from_slice(&[0, 0]);
    resource.extend_from_slice(&u32::try_from(body.len()).unwrap().to_be_bytes());
    resource.extend_from_slice(&body);
    let mut file = b"8BPS".to_vec();
    file.extend_from_slice(&[
        0, 1, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 8, 0, 3,
    ]);
    file.extend_from_slice(&0u32.to_be_bytes());
    file.extend_from_slice(&u32::try_from(resource.len()).unwrap().to_be_bytes());
    file.extend_from_slice(&resource);
    file.extend_from_slice(&0u32.to_be_bytes());
    file.extend_from_slice(&[0, 0, 10, 20, 30]);
    assert!(file.len() < 200 + body.len());
    assert_eq!(decoded(&file).map(|f| f.2), Ok(vec![10, 20, 30]));
}

#[test]
fn an_svg_whose_embedded_picture_claims_a_huge_size_is_drawn_without_it() {
    use base64::Engine;
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
    png.extend_from_slice(&20_000u32.to_be_bytes());
    png.extend_from_slice(&20_000u32.to_be_bytes());
    png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    let uri = base64::engine::general_purpose::STANDARD.encode(&png);
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" \
         width=\"40\" height=\"20\"><rect width=\"40\" height=\"20\" fill=\"#f00\"/>\
         <image width=\"40\" height=\"20\" xlink:href=\"data:image/png;base64,{uri}\"/></svg>"
    );
    let frame = decoded(svg.as_bytes()).expect("decodes");
    assert_eq!(pixel(&frame, 100, 100), [255, 0, 0]);
}
