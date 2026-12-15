//! A little-endian RGGB DNG of 24 x 24 uncompressed 12-bit samples built in memory, shared by the tests of
//! `libraw_sys` and `op_media` (`#[path]` includes it). LibRaw refuses a frame under 22 px on a side.

const BYTE: u16 = 1;
const ASCII: u16 = 2;
const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const SRATIONAL: u16 = 10;
const WHITE_LEVEL: u16 = 4095;

/// One IFD entry: tag, TIFF type, value count and the value's bytes.
struct Entry(u16, u16, u32, Vec<u8>);

fn shorts(tag: u16, values: &[u16]) -> Entry {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Entry(tag, SHORT, values.len() as u32, bytes)
}

fn long(tag: u16, value: u32) -> Entry {
    Entry(tag, LONG, 1, value.to_le_bytes().to_vec())
}

fn ascii(tag: u16, text: &str) -> Entry {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    Entry(tag, ASCII, bytes.len() as u32, bytes)
}

fn fractions(tag: u16, kind: u16, pairs: &[(i32, i32)]) -> Entry {
    let bytes = pairs
        .iter()
        .flat_map(|(n, d)| [n.to_le_bytes(), d.to_le_bytes()].concat())
        .collect();
    Entry(tag, kind, pairs.len() as u32, bytes)
}

/// A little-endian DNG of `width x height` uncompressed 12-bit samples in an RGGB mosaic (each side at least
/// 22 px), with the EXIF orientation `orientation`: header, strip, IFD, then the values that do not fit an entry.
pub fn dng_of(width: usize, height: usize, orientation: u16) -> Vec<u8> {
    let strip_at = 8u32;
    let strip: Vec<u8> = (0..width * height)
        .flat_map(|i| {
            (((i % width) as u16 * 241 + (i / width) as u16 * 97) % WHITE_LEVEL).to_le_bytes()
        })
        .collect();
    let identity = [
        (1, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 1),
    ];
    let mut entries = vec![
        long(254, 0),
        shorts(256, &[width as u16]),
        shorts(257, &[height as u16]),
        shorts(258, &[16]),
        shorts(259, &[1]),
        shorts(262, &[32803]),
        ascii(271, "OpenProcessor"),
        ascii(272, "Test RGGB"),
        long(273, strip_at),
        shorts(274, &[orientation]),
        shorts(277, &[1]),
        shorts(278, &[height as u16]),
        long(279, strip.len() as u32),
        shorts(33421, &[2, 2]),
        Entry(33422, BYTE, 4, vec![0, 1, 1, 2]),
        Entry(50706, BYTE, 4, vec![1, 4, 0, 0]),
        Entry(50707, BYTE, 4, vec![1, 1, 0, 0]),
        ascii(50708, "OpenProcessor Test RGGB"),
        long(50717, u32::from(WHITE_LEVEL)),
        fractions(50721, SRATIONAL, &identity),
        fractions(50728, RATIONAL, &[(1, 1), (1, 1), (1, 1)]),
        shorts(50778, &[21]),
    ];
    entries.sort_by_key(|e| e.0);

    let ifd_at = strip_at + strip.len() as u32;
    let mut extra_at = ifd_at + 2 + entries.len() as u32 * 12 + 4;
    let mut ifd = (entries.len() as u16).to_le_bytes().to_vec();
    let mut extra: Vec<u8> = Vec::new();
    for Entry(tag, kind, count, bytes) in &entries {
        ifd.extend(tag.to_le_bytes());
        ifd.extend(kind.to_le_bytes());
        ifd.extend(count.to_le_bytes());
        if bytes.len() <= 4 {
            ifd.extend(bytes);
            ifd.extend(std::iter::repeat_n(0, 4 - bytes.len()));
        } else {
            ifd.extend(extra_at.to_le_bytes());
            extra.extend(bytes);
            extra_at += bytes.len() as u32;
        }
    }
    ifd.extend([0; 4]);

    let mut out = b"II*\0".to_vec();
    out.extend(ifd_at.to_le_bytes());
    out.extend(strip);
    debug_assert_eq!(out.len() as u32, ifd_at);
    out.extend(ifd);
    out.extend(extra);
    out
}
