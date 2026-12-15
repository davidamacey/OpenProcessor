//! Camera RAW on the host route (plan 08 section 4.11): the frames LibRaw develops from the tiny DNG
//! files of `tests/golden/raw/` equal, byte for byte, the pixels of an independent run of the same
//! LibRaw version (`scripts/codegen/frame_engine_raw_corpus.py`: LibRaw's own `dcraw_emul` with the
//! parameters of plan 08 section 3.2). The orientation cases cover all eight EXIF tags: the engine
//! orients through `orient_host` with the tag it read, the reference through LibRaw's own rotation.
//! A file cut short, or with a strip offset past its end, is refused and never becomes a frame.

use frame_engine::host::{admit, decode_checked};
use frame_engine::scale::Scale;
use serde_json::Value;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/raw");
/// The cap of the plain cases: far above any fixture, so the scale is one.
const CAP_MP: f64 = 100.0;

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{DIR}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn cases() -> Value {
    serde_json::from_slice(&read("cases.json")).expect("cases.json")
}

fn pair(v: &Value) -> (u32, u32) {
    let side = |i: usize| u32::try_from(v[i].as_u64().expect("a side")).expect("fits");
    (side(0), side(1))
}

#[test]
fn every_case_decodes_to_the_pixels_of_the_independent_libraw_run() {
    let cases = cases();
    let list = cases["cases"].as_array().expect("cases");
    assert!(
        list.len() >= 10,
        "the corpus is the eight orientations and more"
    );
    for case in list {
        let file = case["file"].as_str().expect("file");
        let data = read(file);
        let scale = pair(&case["scale"]);
        let (w, h) = (
            u32::try_from(case["width"].as_u64().expect("w")).expect("fits"),
            u32::try_from(case["height"].as_u64().expect("h")).expect("fits"),
        );
        // a cap that lets the half-size case reduce by exactly 1/2 and every other case stay whole
        let cap = if scale == (1, 2) {
            f64::from(w * h) / 1e6
        } else {
            CAP_MP
        };
        let admitted = admit(&data, cap).unwrap_or_else(|s| panic!("{file}: refused {s}"));
        assert_eq!(admitted.container, "raw", "{file}");
        assert_eq!(
            (admitted.scale.num, admitted.scale.denom),
            scale,
            "{file}: the scale the cap chose"
        );
        assert_eq!(
            admitted.size,
            (w, h),
            "{file}: the upright size from the header"
        );
        let frame = decode_checked(&data, admitted.size, admitted.scale)
            .unwrap_or_else(|s| panic!("{file}: decode refused {s}"));
        assert_eq!(
            (frame.width, frame.height),
            admitted.size,
            "{file}: the probe's size is the decoded size"
        );
        let reference = read(case["reference"].as_str().expect("reference"));
        assert_eq!(
            reference.len(),
            (w * h * 3) as usize,
            "{file}: reference size"
        );
        assert!(
            frame.rgb == reference,
            "{file}: the frame differs from the LibRaw reference"
        );
    }
}

#[test]
fn the_frame_reports_the_orientation_it_applied() {
    for tag in 1..=8u32 {
        let data = read(&format!("rggb_o{tag}.dng"));
        let admitted = admit(&data, CAP_MP).expect("admitted");
        assert_eq!(admitted.frame, tag, "orientation {tag}");
        // 32 x 24 stored: the tags that turn the picture by a quarter give 24 x 32
        let turned = matches!(tag, 5..=8);
        assert_eq!(
            admitted.size,
            if turned { (24, 32) } else { (32, 24) },
            "orientation {tag}"
        );
        assert_eq!(admitted.stored, (32, 24), "orientation {tag}");
    }
}

#[test]
fn a_raw_is_not_given_a_profile() {
    // sRGB comes out of LibRaw, so the colour step has nothing to convert
    let admitted = admit(&read("rggb_o1.dng"), CAP_MP).expect("admitted");
    assert!(admitted.icc.is_none());
}

#[test]
fn a_file_cut_short_or_with_a_bad_offset_is_refused_and_never_a_frame() {
    let cases = cases();
    for entry in cases["refused"].as_array().expect("refused") {
        let file = entry["file"].as_str().expect("file");
        let allowed: Vec<&str> = entry["statuses"]
            .as_array()
            .expect("statuses")
            .iter()
            .map(|s| s.as_str().expect("status"))
            .collect();
        let data = read(file);
        let status = match admit(&data, CAP_MP) {
            Err(status) => status,
            Ok(a) => decode_checked(&data, a.size, a.scale)
                .err()
                .unwrap_or_else(|| panic!("{file}: a frame was made from a damaged file")),
        };
        assert!(
            allowed.contains(&status),
            "{file}: answered {status}, want one of {allowed:?}"
        );
    }
}

#[test]
fn a_frame_of_another_size_than_the_admitted_one_is_refused() {
    let data = read("rggb_o1.dng");
    assert_eq!(
        decode_checked(&data, (31, 24), Scale::ONE).err(),
        Some("decoder")
    );
}

/// A seeded generator: the same mutations on every run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % n as u64).expect("fits")
    }
}

/// One mutation of a DNG: a bit flip, a cut, or the swap of two 4-byte words inside the first IFD
/// (an offset or a count lands in the wrong entry).
fn mutated(file: &[u8], rng: &mut Lcg) -> Vec<u8> {
    let mut out = file.to_vec();
    match rng.below(3) {
        0 => {
            let at = rng.below(out.len());
            out[at] ^= 1 << rng.below(8);
        }
        1 => out.truncate(rng.below(out.len())),
        _ => {
            // the IFD of the corpus starts at byte 8 and is 20 entries of 12 bytes at most
            let words = 20 * 12 / 4;
            let (a, b) = (2 + rng.below(words), 2 + rng.below(words));
            if a.max(b) * 4 + 4 <= out.len() {
                for i in 0..4 {
                    out.swap(a * 4 + i, b * 4 + i);
                }
            }
        }
    }
    out
}

#[test]
fn two_thousand_mutated_dngs_each_get_an_answer_or_a_refusal_and_never_an_abort() {
    let seeds: Vec<Vec<u8>> = [
        "rggb_o1.dng",
        "rggb_o6.dng",
        "bggr_o1.dng",
        "linear4_o1.dng",
    ]
    .iter()
    .map(|n| read(n))
    .collect();
    let mut rng = Lcg(0x5EED_0001);
    let (mut frames, mut refused) = (0, 0);
    for round in 0..2000 {
        let file = mutated(&seeds[round % seeds.len()], &mut rng);
        match admit(&file, CAP_MP) {
            Err(status) => {
                assert!(["decoder", "corrupt", "huge"].contains(&status), "{status}");
                refused += 1;
            }
            Ok(a) => match decode_checked(&file, a.size, a.scale) {
                Ok(frame) => {
                    assert_eq!((frame.width, frame.height), a.size);
                    frames += 1;
                }
                Err(status) => {
                    assert!(["decoder", "corrupt", "huge"].contains(&status), "{status}");
                    refused += 1;
                }
            },
        }
    }
    assert_eq!(frames + refused, 2000);
    assert!(
        refused > 0 && frames > 0,
        "frames {frames}, refused {refused}"
    );
}
