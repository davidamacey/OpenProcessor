//! `op_media::raw_size::developed_size`: the upright size a full decode of a camera RAW yields, read
//! from the headers. A 40 x 24 RGGB DNG is built in memory (LibRaw refuses a frame under 22 px on a
//! side; a non-square one tells a flip that swaps the sides from one that does not).

use std::fs;

use op_media::raw_size::{RawSizeError, developed_size};

#[path = "../../libraw_sys/tests/common/dng.rs"]
mod dng;

const WIDTH: usize = 40;
const HEIGHT: usize = 24;

fn size_of_file(name: &str, bytes: &[u8]) -> Result<(u32, u32), RawSizeError> {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let path = dir.path().join(name);
    fs::write(&path, bytes).expect("the test file is written");
    developed_size(&path)
}

#[test]
fn an_upright_dng_develops_to_its_own_width_and_height() {
    let bytes = dng::dng_of(WIDTH, HEIGHT, 1);
    assert_eq!(size_of_file("a.dng", &bytes), Ok((40, 24)));
}

#[test]
fn a_quarter_turn_orientation_swaps_the_sides_a_half_turn_does_not() {
    for (orientation, expected) in [
        (6u16, (24, 40)),
        (8, (24, 40)),
        (3, (40, 24)),
        (2, (40, 24)),
    ] {
        let bytes = dng::dng_of(WIDTH, HEIGHT, orientation);
        assert_eq!(
            size_of_file("a.dng", &bytes),
            Ok(expected),
            "orientation {orientation}"
        );
    }
}

#[test]
fn a_file_that_is_no_raw_is_refused_and_a_missing_file_is_unreadable() {
    let text: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
    assert_eq!(size_of_file("a.txt", &text), Err(RawSizeError::NotRaw));
    let dir = tempfile::tempdir().expect("a temporary folder");
    assert!(matches!(
        developed_size(&dir.path().join("missing.dng")),
        Err(RawSizeError::Unreadable(_))
    ));
}
