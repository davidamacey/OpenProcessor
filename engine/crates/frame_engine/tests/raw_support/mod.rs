//! A DNG written at test time, for the tests that need a camera RAW of a size no fixture can have (the
//! host need of a 12 MP file, `host_need.rs`). The writer is this file's own, little-endian and
//! uncompressed: an RGGB mosaic of 16-bit samples, or `planes` linear planes (a four-colour linear
//! raw). The committed 32 x 24 goldens come from the independent writer of
//! `scripts/codegen/frame_engine_raw_corpus.py`.

const BYTE: u16 = 1;
const ASCII: u16 = 2;
const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const SRATIONAL: u16 = 10;
const WHITE_LEVEL: u32 = 4095;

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

fn pairs(tag: u16, kind: u16, values: &[i32]) -> Entry {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Entry(tag, kind, (values.len() / 2) as u32, bytes)
}

/// The samples: a smooth gradient with seeded noise, 12 bit.
fn samples(width: usize, height: usize, planes: usize) -> Vec<u8> {
    let mut state = 0x2545_F491_u32;
    let mut out = Vec::with_capacity(width * height * planes * 2);
    for y in 0..height {
        for x in 0..width {
            for plane in 0..planes {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7FFF_FFFF;
                let noise = (state >> 16) % 160;
                let base = 600 + (x * 83 + y * 131 + plane * 410) % 2600;
                let value = u16::try_from((base as u32 + noise).min(WHITE_LEVEL)).expect("12 bit");
                out.extend(value.to_le_bytes());
            }
        }
    }
    out
}

/// A `width x height` DNG: an RGGB mosaic when `planes` is 1, else `planes` linear colour planes.
pub fn dng(width: u16, height: u16, planes: u16) -> Vec<u8> {
    let mosaic = planes == 1;
    let colours = if mosaic { 3 } else { usize::from(planes) };
    let strip = samples(usize::from(width), usize::from(height), usize::from(planes));
    let matrix: Vec<i32> = (0..colours)
        .flat_map(|row| (0..3).flat_map(move |col| [i32::from(row == col), 1]))
        .collect();
    let mut entries = vec![
        long(254, 0),
        shorts(256, &[width]),
        shorts(257, &[height]),
        shorts(258, &vec![16; usize::from(planes)]),
        shorts(259, &[1]),
        shorts(262, &[if mosaic { 32803 } else { 34892 }]),
        ascii(271, "OpenProcessor"),
        ascii(272, "Test DNG"),
        shorts(274, &[1]),
        shorts(277, &[planes]),
        shorts(278, &[height]),
        long(279, strip.len() as u32),
        Entry(50706, BYTE, 4, vec![1, 4, 0, 0]),
        Entry(50707, BYTE, 4, vec![1, 1, 0, 0]),
        ascii(50708, "OpenProcessor Test DNG"),
        long(50717, WHITE_LEVEL),
        pairs(50721, SRATIONAL, &matrix),
        pairs(50728, RATIONAL, &[1, 1].repeat(colours)),
        shorts(50778, &[21]),
    ];
    if mosaic {
        entries.push(shorts(33421, &[2, 2]));
        entries.push(Entry(33422, BYTE, 4, vec![0, 1, 1, 2]));
    }
    // the strip's position depends on the size of the values beside the IFD, so it is written last
    entries.push(long(273, 0));
    entries.sort_by_key(|e| e.0);
    let count = entries.len();
    let ifd_len = 2 + count * 12 + 4;
    let extra_at = 8 + ifd_len;
    let extra_len: usize = entries.iter().map(|e| e.3.len()).filter(|n| *n > 4).sum();
    let strip_at = u32::try_from(extra_at + extra_len).expect("a 32-bit offset");
    let mut ifd = u16::try_from(count)
        .expect("few entries")
        .to_le_bytes()
        .to_vec();
    let mut extra: Vec<u8> = Vec::new();
    for Entry(tag, kind, n, bytes) in &entries {
        let bytes = if *tag == 273 {
            strip_at.to_le_bytes().to_vec()
        } else {
            bytes.clone()
        };
        ifd.extend(tag.to_le_bytes());
        ifd.extend(kind.to_le_bytes());
        ifd.extend(n.to_le_bytes());
        if bytes.len() <= 4 {
            ifd.extend(&bytes);
            ifd.extend(std::iter::repeat_n(0, 4 - bytes.len()));
        } else {
            ifd.extend(
                u32::try_from(extra_at + extra.len())
                    .expect("offset")
                    .to_le_bytes(),
            );
            extra.extend(bytes);
        }
    }
    ifd.extend([0; 4]);
    let mut out = b"II*\0".to_vec();
    out.extend(8u32.to_le_bytes());
    out.extend(ifd);
    out.extend(extra);
    debug_assert_eq!(out.len() as u32, strip_at);
    out.extend(strip);
    out
}
