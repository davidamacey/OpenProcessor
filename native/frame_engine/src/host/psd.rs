//! Photoshop (PSD) photos on the host route: the merged composite image only, through the `psd`
//! crate 0.3.5 (MIT; <https://docs.rs/psd/0.3.5/psd/>).
//!
//! The format keeps the composite in its last section; a file saved without "maximize
//! compatibility" has none for any reader (Adobe's file format specification, image data section),
//! and the layers are never drawn here. The crate copies the file's channel bytes into RGBA with
//! no colour conversion for any mode (read at source, RN9b), so the route takes exactly what it
//! is right for and refuses the rest by name, from the 26-byte file header and before the crate
//! parses anything:
//! - 8-bit RGB and 8-bit grey are decoded; 16-bit, 32-bit and 1-bit depths, and the CMYK, Lab,
//!   indexed, duotone, bitmap and multichannel modes, are refused;
//! - version 2 (PSB, the large format) is refused;
//! - the embedded ICC profile (image resource 1039) is handed to the colour step.
//!
//! The crate indexes slices without a guard on a damaged file, so each call runs under
//! `catch_unwind` and a panic is a `decoder` fault of that photo.
//!
//! The format is found by content: `8BPS`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use psd::Psd;

use super::Pixels;

const SIGNATURE: &[u8; 4] = b"8BPS";
/// The fixed header: signature, version, six reserved bytes, channels, height, width, depth, mode.
const HEADER_LEN: usize = 26;
/// The ICC profile's image resource ID (Adobe's specification, "Image resource IDs").
const ICC_RESOURCE: u16 = 1039;

/// The colour modes of the file header (Adobe's specification, "Color Mode").
const GRAYSCALE: u16 = 1;
const RGB: u16 = 3;

/// What the header says.
struct Header {
    width: u32,
    height: u32,
    mode: u16,
}

/// Whether the file is a Photoshop document by its signature.
pub fn is_psd(data: &[u8]) -> bool {
    data.starts_with(SIGNATURE)
}

fn be16(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(data.get(at..at + 2)?.try_into().ok()?))
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn mode_name(mode: u16) -> &'static str {
    match mode {
        0 => "bitmap",
        1 => "grey",
        2 => "indexed",
        3 => "RGB",
        4 => "CMYK",
        7 => "multichannel",
        8 => "duotone",
        9 => "Lab",
        _ => "unknown",
    }
}

/// The header, with every mode and depth the route does not decode refused by name.
fn header(data: &[u8]) -> Result<Header, String> {
    let short = || "truncated PSD header".to_owned();
    if data.len() < HEADER_LEN || !is_psd(data) {
        return Err(short());
    }
    match be16(data, 4).ok_or_else(short)? {
        1 => {}
        2 => return Err("PSB (version 2, the large document format) is not supported".into()),
        v => return Err(format!("unknown PSD version {v}")),
    }
    let height = be32(data, 14).ok_or_else(short)?;
    let width = be32(data, 18).ok_or_else(short)?;
    let depth = be16(data, 22).ok_or_else(short)?;
    let mode = be16(data, 24).ok_or_else(short)?;
    if depth != 8 {
        return Err(format!("{depth}-bit PSD is not supported (8-bit only)"));
    }
    if mode != RGB && mode != GRAYSCALE {
        return Err(format!(
            "{} PSD is not supported (RGB and grey only)",
            mode_name(mode)
        ));
    }
    if width == 0 || height == 0 {
        return Err("PSD with no pixels".into());
    }
    Ok(Header {
        width,
        height,
        mode,
    })
}

/// The stored size from the header alone, and orientation 1 (a PSD has none).
pub fn probe(data: &[u8]) -> Result<(u32, u32, u32), String> {
    let h = header(data)?;
    Ok((h.width, h.height, 1))
}

/// The offset of the image data section: past the colour mode data, the image resources and the
/// layer and mask information, each a length and its bytes.
fn image_data_at(data: &[u8]) -> Option<usize> {
    let mut at = HEADER_LEN;
    for _ in 0..3 {
        let len = be32(data, at)? as usize;
        at = at.checked_add(4)?.checked_add(len)?;
    }
    Some(at)
}

/// Whether the composite is all there: the crate copies what it finds and fills the rest, so a
/// truncated file would decode as a picture with a missing end. Raw data must hold every sample;
/// RLE data must hold exactly the rows its byte-count table lists (PackBits, Adobe's
/// specification, "Image data section").
fn composite_complete(data: &[u8], header: &Header) -> Option<bool> {
    let at = image_data_at(data)?;
    let compression = be16(data, at)?;
    let channels = usize::from(be16(data, 12)?);
    let rows = channels.checked_mul(header.height as usize)?;
    let body = data.get(at + 2..)?;
    match compression {
        0 => Some(body.len() >= rows.checked_mul(header.width as usize)?),
        1 => {
            let table = rows.checked_mul(2)?;
            let counts = body.get(..table)?;
            let total: usize = counts
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| usize::from(u16::from_be_bytes([c[0], c[1]])))
                .sum();
            Some(body.len() >= table.checked_add(total)?)
        }
        _ => Some(false),
    }
}

/// The bytes of image resource 1039, if the file has it: after the header come the colour mode
/// data section and the image resources section, each a length and its bytes; a resource is
/// `8BIM`, an ID, a name padded to even length, a length padded to even.
fn icc_resource(data: &[u8]) -> Option<Vec<u8>> {
    let mode_data = be32(data, HEADER_LEN)? as usize;
    let resources_at = HEADER_LEN.checked_add(4)?.checked_add(mode_data)?;
    let resources_len = be32(data, resources_at)? as usize;
    let end = resources_at.checked_add(4)?.checked_add(resources_len)?;
    let mut at = resources_at + 4;
    while at.checked_add(12)? <= end.min(data.len()) {
        if data.get(at..at + 4)? != b"8BIM" {
            return None;
        }
        let id = be16(data, at + 4)?;
        let name = usize::from(*data.get(at + 6)?);
        let size_at = at + 6 + (1 + name).next_multiple_of(2);
        let size = be32(data, size_at)? as usize;
        let body = size_at.checked_add(4)?;
        if id == ICC_RESOURCE {
            return Some(data.get(body..body.checked_add(size)?)?.to_vec());
        }
        at = body.checked_add(size.next_multiple_of(2))?;
    }
    None
}

/// The embedded profile of an RGB file, for the colour step.
pub fn profile(data: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let h = header(data)?;
    Ok(if h.mode == RGB {
        icc_resource(data)
    } else {
        None
    })
}

/// The composite image as 8-bit RGB (the alpha channel dropped, as `convert('RGB')` does).
pub fn decode(data: &[u8]) -> Result<Pixels, String> {
    let h = header(data)?;
    if composite_complete(data, &h) != Some(true) {
        return Err("the PSD composite image is missing or truncated".into());
    }
    let rgba = catch_unwind(AssertUnwindSafe(|| {
        Psd::from_bytes(data).map(|psd| psd.rgba())
    }))
    .map_err(|_| "the PSD decoder panicked".to_owned())?
    .map_err(|e| e.to_string())?;
    let pixels = h.width as usize * h.height as usize;
    if rgba.len() != pixels * 4 {
        return Err(
            "the PSD composite has no pixels of its own (saved without compatibility)".into(),
        );
    }
    let mut rgb = Vec::with_capacity(pixels * 3);
    for p in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&p[..3]);
    }
    Ok(Pixels {
        rgb,
        width: h.width,
        height: h.height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(version: u16, depth: u16, mode: u16) -> Vec<u8> {
        let mut v = b"8BPS".to_vec();
        v.extend_from_slice(&version.to_be_bytes());
        v.extend_from_slice(&[0; 6]);
        v.extend_from_slice(&3u16.to_be_bytes());
        v.extend_from_slice(&5u32.to_be_bytes());
        v.extend_from_slice(&7u32.to_be_bytes());
        v.extend_from_slice(&depth.to_be_bytes());
        v.extend_from_slice(&mode.to_be_bytes());
        v
    }

    #[test]
    fn eight_bit_rgb_and_grey_are_taken_with_the_stored_size() {
        assert_eq!(probe(&head(1, 8, 3)), Ok((7, 5, 1)));
        assert_eq!(probe(&head(1, 8, 1)), Ok((7, 5, 1)));
    }

    #[test]
    fn every_other_mode_depth_and_version_is_refused_by_name() {
        for (bytes, word) in [
            (head(1, 8, 4), "CMYK"),
            (head(1, 8, 9), "Lab"),
            (head(1, 8, 2), "indexed"),
            (head(1, 16, 3), "16-bit"),
            (head(1, 32, 3), "32-bit"),
            (head(2, 8, 3), "PSB"),
        ] {
            let message = probe(&bytes).unwrap_err();
            assert!(message.contains(word), "{word}: {message}");
        }
        assert!(probe(b"8BPS").is_err());
    }
}
