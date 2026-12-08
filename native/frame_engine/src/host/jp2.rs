//! JPEG 2000 photos on the host route, through `jpeg2k` 0.11.0 over `openjp2` 0.7.2, a pure-Rust
//! port of OpenJPEG (both MIT or Apache-2.0 and BSD-2-Clause; <https://docs.rs/jpeg2k/0.11.0/jpeg2k/>).
//!
//! The file may be the JP2 container (`.jp2`) or the raw codestream (`.j2k`). The size is read
//! from the codestream's SIZ marker alone (ITU-T T.800, A.5.1), so the pixel gate runs before the
//! decoder allocates anything; the decode is strict (`DecodeParameters::strict`: a truncated or
//! malformed codestream is refused, not decoded as far as it goes) and the decoder's own memory
//! cap is set. The pixels are read as 8-bit grey or RGB (16-bit samples keep their high byte, the
//! alpha channel is dropped); sYCC, e-sYCC and CMYK images are refused by `get_pixels`, and the
//! embedded colour profile is not read (the crate does not give it), so the picture is taken as
//! sRGB.
//!
//! A photo that is reduced is decoded by openjp2 at `2^-r` of its size (`DecodeParameters::reduce`,
//! "reduce the decoded image by a factor of 2^reduce", <https://docs.rs/jpeg2k/0.11.0/jpeg2k/>),
//! `r` the largest that is not smaller than the scale and that the codestream's decomposition
//! levels (the COD marker) allow; the caller shrinks the remainder to the exact target.
//!
//! The format is found by content: the JP2 signature box or the codestream's `FF 4F FF 51`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use jpeg2k::{DecodeLimits, DecodeParameters, Image, ImagePixelData};

use super::{Pixels, need};
use crate::scale::Scale;

/// The JP2 signature box: length 12, `jP  `, `0D 0A 87 0A`.
const SIGNATURE_BOX: [u8; 12] = [
    0, 0, 0, 0x0C, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];
/// A codestream starts with SOC and SIZ.
const CODESTREAM: [u8; 4] = [0xFF, 0x4F, 0xFF, 0x51];

/// Whether the file is JPEG 2000 by its signature.
pub fn is_jp2(data: &[u8]) -> bool {
    data.starts_with(&SIGNATURE_BOX) || data.starts_with(&CODESTREAM)
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

/// The codestream inside the file: the whole file for a bare codestream, the payload of the
/// `jp2c` box for a container.
fn codestream(data: &[u8]) -> Result<&[u8], String> {
    if data.starts_with(&CODESTREAM) {
        return Ok(data);
    }
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let length = be32(data, at).ok_or("short box")? as usize;
        let kind = data.get(at + 4..at + 8).ok_or("short box")?;
        let (header, size) = match length {
            0 => (8, data.len() - at),
            1 => {
                let big = data.get(at + 8..at + 16).ok_or("short box")?;
                let size = u64::from_be_bytes(big.try_into().map_err(|_| "short box")?);
                (16, usize::try_from(size).map_err(|_| "box too large")?)
            }
            n => (8, n),
        };
        if size < header {
            return Err("malformed JP2 box".into());
        }
        if kind == b"jp2c" {
            let end = at.saturating_add(size).min(data.len());
            return data
                .get(at + header..end)
                .ok_or_else(|| "short box".to_owned());
        }
        at = at.checked_add(size).ok_or("box too large")?;
    }
    Err("no codestream box in the JP2 file".into())
}

/// The size of the image area from the SIZ marker: `Xsiz - XOsiz` by `Ysiz - YOsiz`.
fn size_of(stream: &[u8]) -> Result<(u32, u32), String> {
    let siz = stream.get(..4).filter(|s| *s == CODESTREAM);
    let bad = || "truncated JPEG 2000 SIZ marker".to_owned();
    siz.ok_or_else(bad)?;
    // SOC(2) SIZ(2) Lsiz(2) Rsiz(2) Xsiz(4) Ysiz(4) XOsiz(4) YOsiz(4)
    let (x, y) = (
        be32(stream, 8).ok_or_else(bad)?,
        be32(stream, 12).ok_or_else(bad)?,
    );
    let (xo, yo) = (
        be32(stream, 16).ok_or_else(bad)?,
        be32(stream, 20).ok_or_else(bad)?,
    );
    match (x.checked_sub(xo), y.checked_sub(yo)) {
        (Some(w), Some(h)) if w > 0 && h > 0 => Ok((w, h)),
        _ => Err("JPEG 2000 image area is empty".into()),
    }
}

/// The stored size from the header alone, and orientation 1 (the format has none).
pub fn probe(data: &[u8]) -> Result<(u32, u32, u32), String> {
    let (w, h) = size_of(codestream(data)?)?;
    Ok((w, h, 1))
}

/// The decomposition levels of the codestream's COD marker (T.800, A.6.1), 0 when there is none
/// before the first tile.
fn levels(stream: &[u8]) -> u32 {
    // markers after SOC: SIZ, then COD and the rest of the main header until SOT
    let mut at = 2;
    while let (Some(&0xFF), Some(&marker)) = (stream.get(at), stream.get(at + 1)) {
        if marker == 0x90 {
            break;
        }
        let Some(length) = stream
            .get(at + 2..at + 4)
            .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
        else {
            break;
        };
        if marker == 0x52 {
            // Lcod, Scod, SGcod (progression, layers, mct), then SPcod's decomposition levels
            return stream.get(at + 9).map_or(0, |l| u32::from(*l));
        }
        at += 2 + length;
    }
    0
}

/// The reduction `r`: the largest with `2^-r` at least `scale`, within the codestream's levels.
fn reduction(data: &[u8], scale: Scale) -> u32 {
    let levels = codestream(data).map_or(0, levels);
    (1..=levels)
        .take_while(|r| u64::from(scale.denom) >= u64::from(scale.num) << r)
        .last()
        .unwrap_or(0)
}

/// The size openjp2 decodes to at reduction `r`: `ceil(side / 2^r)`.
fn reduced_side(side: u32, r: u32) -> u32 {
    u32::try_from(u64::from(side).div_ceil(1 << r)).unwrap_or(u32::MAX)
}

/// The decode path's peak beyond the RGB frame: openjp2's `i32` samples of every component and the
/// narrower pixel buffer made of them, at the reduced size, and the RGB at that size when the
/// frame is smaller still (the caller shrinks it).
pub fn peak(data: &[u8], (w, h): (u32, u32), scale: Scale) -> Result<u64, String> {
    let stream = codestream(data)?;
    let components = stream
        .get(40..42)
        .map(|b| u64::from(u16::from_be_bytes([b[0], b[1]])))
        .ok_or("truncated JPEG 2000 SIZ marker")?;
    let r = reduction(data, scale);
    let reduced = (reduced_side(w, r), reduced_side(h, r));
    let rgb = if reduced == scale.size(w, h) { 0 } else { 3 };
    Ok(need::pixels(reduced, components * (4 + 2) + rgb))
}

/// The picture as 8-bit RGB at `scale` or a little above it, the decoder allowed `memory` bytes.
pub fn decode(data: &[u8], scale: Scale, memory: u64) -> Result<Pixels, String> {
    let params = DecodeParameters::new()
        .strict(true)
        .reduce(reduction(data, scale))
        .limits(DecodeLimits::default().max_mem_alloc(memory));
    let pixels = catch_unwind(AssertUnwindSafe(|| {
        Image::from_bytes_with(data, params)
            .and_then(|image| image.get_pixels(None))
            .map_err(|e| e.to_string())
    }))
    .map_err(|_| "the JPEG 2000 decoder panicked".to_owned())??;
    let (width, height) = (pixels.width, pixels.height);
    let wanted = width as usize * height as usize;
    let rgb = match pixels.data {
        ImagePixelData::L8(v) => v.iter().flat_map(|g| [*g; 3]).collect(),
        ImagePixelData::La8(v) => v
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|p| [p[0]; 3])
            .collect(),
        ImagePixelData::Rgb8(v) => v,
        ImagePixelData::Rgba8(v) => v
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        ImagePixelData::L16(v) => v.iter().flat_map(|g| [(*g >> 8) as u8; 3]).collect(),
        ImagePixelData::La16(v) => v
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|p| [(p[0] >> 8) as u8; 3])
            .collect(),
        ImagePixelData::Rgb16(v) => v.iter().map(|s| (*s >> 8) as u8).collect(),
        ImagePixelData::Rgba16(v) => v
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [(p[0] >> 8) as u8, (p[1] >> 8) as u8, (p[2] >> 8) as u8])
            .collect(),
    };
    if rgb.len() != wanted * 3 {
        return Err("JPEG 2000 pixel count differs from the header".into());
    }
    Ok(Pixels { rgb, width, height })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn siz(x: u32, y: u32, xo: u32, yo: u32) -> Vec<u8> {
        let mut v = vec![0xFF, 0x4F, 0xFF, 0x51, 0, 41, 0, 0];
        for n in [x, y, xo, yo] {
            v.extend_from_slice(&n.to_be_bytes());
        }
        v
    }

    #[test]
    fn the_signature_decides_not_the_name() {
        assert!(is_jp2(&siz(1, 1, 0, 0)));
        assert!(is_jp2(&[SIGNATURE_BOX.as_slice(), &[0; 4]].concat()));
        assert!(!is_jp2(b"\xFF\xD8\xFF\xE0 a JPEG"));
    }

    #[test]
    fn the_size_is_the_image_area_of_the_siz_marker() {
        assert_eq!(probe(&siz(100, 60, 4, 10)), Ok((96, 50, 1)));
        assert!(probe(&siz(10, 10, 10, 0)).is_err());
        assert!(probe(&siz(10, 10, 0, 0)[..10]).is_err());
    }

    #[test]
    fn a_container_is_walked_to_its_codestream_box() {
        let stream = siz(30, 20, 0, 0);
        let mut file = SIGNATURE_BOX.to_vec();
        file.extend_from_slice(&[0, 0, 0, 12, b'f', b't', b'y', b'p', b'j', b'p', b'2', b' ']);
        file.extend_from_slice(&u32::try_from(8 + stream.len()).unwrap_or(0).to_be_bytes());
        file.extend_from_slice(b"jp2c");
        file.extend_from_slice(&stream);
        assert_eq!(probe(&file), Ok((30, 20, 1)));
        assert!(probe(&SIGNATURE_BOX).is_err());
    }

    /// The main header of a codestream: SOC, a SIZ of one component, and a COD with `levels`
    /// decomposition levels.
    fn header_with_levels(levels: u8) -> Vec<u8> {
        let mut v = siz(1000, 800, 0, 0);
        // Lsiz 41 covers one component: tile size, tile offset, Csiz and its three bytes
        v.extend_from_slice(&[0; 16]);
        v.extend_from_slice(&[0, 1, 7, 1, 1]);
        v.extend_from_slice(&[0xFF, 0x52, 0, 12, 0, 0, 0, 1, 0, levels, 4, 4, 0, 0]);
        v
    }

    #[test]
    fn the_reduction_is_the_largest_power_of_two_not_below_the_scale_within_the_levels() {
        let at = |levels, num, denom| reduction(&header_with_levels(levels), Scale { num, denom });
        assert_eq!(at(5, 1, 1), 0);
        assert_eq!(at(5, 7, 8), 0);
        assert_eq!(at(5, 1, 2), 1);
        assert_eq!(at(5, 3, 8), 1);
        assert_eq!(at(5, 1, 4), 2);
        assert_eq!(at(5, 1, 8), 3);
        // a codestream of one level cannot be reduced past it
        assert_eq!(at(1, 1, 8), 1);
        assert_eq!(at(0, 1, 8), 0);
    }

    #[test]
    fn a_reduced_side_rounds_up_as_openjp2_does() {
        assert_eq!(reduced_side(1000, 3), 125);
        assert_eq!(reduced_side(1001, 3), 126);
        assert_eq!(reduced_side(7, 0), 7);
    }
}
