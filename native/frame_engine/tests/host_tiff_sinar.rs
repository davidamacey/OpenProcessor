//! A Sinar back's `.sti` is a big-endian TIFF whose first image is an uncompressed 8-bit RGB preview,
//! but its `BitsPerSample` values are written little-endian (`08 00` where a big-endian file has
//! `00 08`), so a reader that follows the file's byte order reads 2048 bits per sample
//! (ExifTool prints `2048 2048 2048` for the file in the metadata test set). These tests build that
//! structure from scratch and hold what the host route does with it, so the parity row's verdict
//! on such a file (decoded, or refused with a reason) rests on the decoder and not on a guess.

use frame_engine::host::{admit, decode_checked};

const SHORT: u16 = 3;
const LONG: u16 = 4;

/// A big-endian TIFF of `width x 2` RGB pixels (one strip, no compression) whose
/// `BitsPerSample` are the six bytes `bits`.
fn tiff(width: u16, bits: [u8; 6]) -> Vec<u8> {
    let (entries, ifd) = (9u32, 8u32);
    let bits_at = ifd + 2 + entries * 12 + 4;
    let strip_at = bits_at + 6;
    let strip_len = u32::from(width) * 2 * 3;
    let mut out = vec![b'M', b'M', 0, 42];
    out.extend(ifd.to_be_bytes());
    out.extend((entries as u16).to_be_bytes());
    let mut entry = |tag: u16, kind: u16, count: u32, value: u32| {
        out.extend(tag.to_be_bytes());
        out.extend(kind.to_be_bytes());
        out.extend(count.to_be_bytes());
        if kind == SHORT && count == 1 {
            out.extend((value as u16).to_be_bytes());
            out.extend([0, 0]);
        } else {
            out.extend(value.to_be_bytes());
        }
    };
    entry(256, SHORT, 1, u32::from(width));
    entry(257, SHORT, 1, 2);
    entry(258, SHORT, 3, bits_at);
    entry(259, SHORT, 1, 1);
    entry(262, SHORT, 1, 2);
    entry(273, LONG, 1, strip_at);
    entry(277, SHORT, 1, 3);
    entry(278, SHORT, 1, 2);
    entry(279, LONG, 1, strip_len);
    out.extend([0, 0, 0, 0]);
    out.extend(bits);
    out.extend((0..strip_len).map(|i| (i * 7 % 251) as u8));
    out
}

fn decoded(data: &[u8]) -> Result<(u32, u32), &'static str> {
    let admitted = admit(data, 100.0)?;
    let frame = decode_checked(data, admitted.size, admitted.scale)?;
    Ok((frame.width, frame.height))
}

#[test]
fn a_well_formed_big_endian_rgb_tiff_decodes() {
    let data = tiff(4, [0, 8, 0, 8, 0, 8]);
    assert_eq!(decoded(&data), Ok((4, 2)));
}

#[test]
fn a_tiff_with_little_endian_bits_per_sample_in_a_big_endian_file_is_refused_as_decoder() {
    let data = tiff(4, [8, 0, 8, 0, 8, 0]);
    assert_eq!(decoded(&data), Err("decoder"));
}
