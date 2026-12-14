//! A JPEG whose restart interval carries bytes after its last block (`Corrupt JPEG data: N extraneous
//! bytes before marker 0xdN`, libjpeg's `JWRN_EXTRANEOUS_DATA`) is decoded on the host: the blocks
//! are all there, the extra bytes are skipped, and the pixels equal the clean file's. Samsung's phone
//! DNGs carry a full-size preview with this encoder fault (the S23 Ultra and S23+ samples of
//! raw.pixls.us). Any other libjpeg warning on its own still refuses the photo. The fixtures are
//! Pillow 13.0.0 files with a restart marker per MCU row (`restart_marker_rows=1`); the second has
//! six bytes (`00 00 00 00 ff 00`) before its first restart marker, the third has two bytes of its
//! last interval replaced by a marker (libjpeg: `premature end of data segment`).
//! libjpeg-turbo documents the warning and `TJPARAM_STOPONWARNING` in
//! <https://libjpeg-turbo.org/Documentation/Documentation> (TurboJPEG C API).

use frame_engine::host::{admit, decode_checked};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/host_restart");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{DIR}/{name}")).expect("fixture")
}

fn decoded(data: &[u8]) -> Result<(u32, u32, Vec<u8>), &'static str> {
    let admitted = admit(data, 100.0)?;
    let frame = decode_checked(data, admitted.size, admitted.scale)?;
    Ok((frame.width, frame.height, frame.rgb))
}

#[test]
fn extra_bytes_before_a_restart_marker_are_skipped_and_the_pixels_are_the_clean_files() {
    let clean = decoded(&fixture("jpeg_restart_clean.jpg")).expect("the clean file decodes");
    let extra = decoded(&fixture("jpeg_restart_extraneous_bytes.jpg"))
        .expect("the extra bytes do not refuse the photo");
    assert_eq!((clean.0, clean.1), (64, 48));
    assert_eq!(extra, clean);
}

/// The full-size preview of a Samsung DNG (`exiftool -b -PreviewImage`), a 49.9 MP file with this
/// fault in one interval: `OP_TEST_SAMSUNG_PREVIEW=<file> cargo test -p frame_engine --test
/// host_jpeg_extraneous -- --ignored`.
#[test]
#[ignore = "needs a Samsung DNG preview named by OP_TEST_SAMSUNG_PREVIEW"]
fn a_real_samsung_preview_decodes_on_the_host() {
    let path = gpu_parity::inputs::required(
        "OP_TEST_SAMSUNG_PREVIEW",
        "a Samsung preview JPEG with extraneous bytes",
    );
    let data = std::fs::read(path).expect("the preview");
    // The size the photo declares upright (the admission reads it from the file's own header, EXIF turn
    // included), not a literal: the wired preview is portrait and another sample may be landscape.
    let declared = admit(&data, 100.0).expect("admitted").photo_size;
    let (w, h, rgb) = decoded(&data).expect("decodes");
    assert_eq!(rgb.len(), w as usize * h as usize * 3);
    assert_eq!(
        (w, h),
        declared,
        "the decoded frame is the size the file declares"
    );
    assert!(w.min(h) > 0, "a frame with pixels");
}

#[test]
fn any_other_libjpeg_warning_still_refuses_the_photo() {
    assert_eq!(
        decoded(&fixture("jpeg_restart_damaged.jpg")),
        Err("decoder")
    );
}
