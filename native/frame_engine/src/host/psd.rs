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
//! - the embedded ICC profile (image resource 1039) is handed to the colour step;
//! - a file with a slices resource (1050) is refused, because the crate always parses it and sizes
//!   two collections from a raw 32-bit count in the file: a failed allocation aborts the process
//!   and `catch_unwind` cannot catch that (B2 of the stage-3 audit); a resource that claims more
//!   bytes than its section holds is refused for the same reason (the composite needs neither);
//! - a PackBits composite is refused unless every row expands to exactly one row of samples, which
//!   a walk without allocation proves before the crate's `rle_decompress` (it has no output cap)
//!   sees the bytes.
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
/// The slices resource ID: the crate parses it whatever the caller wants.
const SLICES_RESOURCE: u16 = 1050;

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
    for resource in Resources::of(data) {
        if resource?.0 == SLICES_RESOURCE {
            return Err("a PSD with a slices resource (1050) is not supported".into());
        }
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
/// RLE data must hold exactly the rows its byte-count table lists, each of which must expand to
/// one row of `width` samples (PackBits, Adobe's specification, "Image data section").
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
            let mut rest = body.get(table..)?;
            for c in counts.as_chunks::<2>().0 {
                let (row, tail) = rest.split_at_checked(usize::from(u16::from_be_bytes(*c)))?;
                if packbits_len(row) != Some(header.width as usize) {
                    return Some(false);
                }
                rest = tail;
            }
            Some(true)
        }
        _ => Some(false),
    }
}

/// How many bytes a PackBits row expands to, or `None` when a run is cut off by the row's end.
/// Control byte `n` of 0 to 127 copies the next `n + 1` bytes, -127 to -1 repeats the next byte
/// `1 - n` times, -128 does nothing.
fn packbits_len(row: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    let mut out = 0usize;
    while let Some(&control) = row.get(at) {
        let n = i8::from_be_bytes([control]);
        at += 1;
        match n {
            0.. => {
                let run = usize::from(control) + 1;
                at = at.checked_add(run).filter(|end| *end <= row.len())?;
                out += run;
            }
            -127..=-1 => {
                row.get(at)?;
                at += 1;
                out += 1 + usize::from(n.unsigned_abs());
            }
            -128 => {}
        }
    }
    Some(out)
}

/// The image resources of the file, each its ID and bytes: after the header come the colour mode
/// data section and the image resources section, each a length and its bytes; a resource is
/// `8BIM`, an ID, a name padded to even length, a length padded to even. A walk of a file without
/// the section yields nothing; a resource that is not `8BIM` or claims more bytes than the
/// section holds is an error, and the walk ends there.
struct Resources<'a> {
    data: &'a [u8],
    at: usize,
    end: usize,
}

impl<'a> Resources<'a> {
    fn of(data: &'a [u8]) -> Self {
        let bounds = (|| {
            let mode_data = be32(data, HEADER_LEN)? as usize;
            let section = HEADER_LEN.checked_add(4)?.checked_add(mode_data)?;
            let len = be32(data, section)? as usize;
            let start = section.checked_add(4)?;
            Some((start, start.checked_add(len)?.min(data.len())))
        })();
        let (at, end) = bounds.unwrap_or((0, 0));
        Self { data, at, end }
    }
}

/// One resource read: its ID, its bytes and the offset of the next resource.
type Step<'a> = Result<(u16, &'a [u8], usize), String>;

impl<'a> Resources<'a> {
    /// The resource at `self.at`: its ID, bytes and the offset of the next one; `None` when fewer
    /// than the 12 bytes of the smallest resource remain.
    fn step(&self) -> Option<Step<'a>> {
        let at = self.at;
        if at.checked_add(12)? > self.end {
            return None;
        }
        if self.data.get(at..at + 4) != Some(b"8BIM") {
            return Some(Err("malformed PSD image resource: no 8BIM signature".into()));
        }
        let id = be16(self.data, at + 4)?;
        let name = usize::from(*self.data.get(at + 6)?);
        let size_at = at + 6 + (1 + name).next_multiple_of(2);
        let size = be32(self.data, size_at)? as usize;
        let body = size_at + 4;
        let bytes = body
            .checked_add(size)
            .filter(|stop| *stop <= self.end)
            .and_then(|stop| self.data.get(body..stop));
        Some(match bytes {
            Some(bytes) => Ok((id, bytes, body + size.next_multiple_of(2))),
            None => Err("malformed PSD image resource: its length passes its section".into()),
        })
    }
}

impl<'a> Iterator for Resources<'a> {
    type Item = Result<(u16, &'a [u8]), String>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.step()? {
            Ok((id, bytes, next)) => {
                self.at = next;
                Some(Ok((id, bytes)))
            }
            Err(e) => {
                self.at = self.end;
                Some(Err(e))
            }
        }
    }
}

/// The bytes of image resource 1039, if the file has it.
fn icc_resource(data: &[u8]) -> Option<Vec<u8>> {
    Resources::of(data)
        .map_while(Result::ok)
        .find(|(id, _)| *id == ICC_RESOURCE)
        .map(|(_, bytes)| bytes.to_vec())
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

    /// An 8-bit RGB file of `width` by 1 pixels with no colour mode data and no layers; `resources`
    /// is the whole image resources section body and `image_data` the composite with its
    /// compression word.
    fn file(width: u32, resources: &[u8], image_data: &[u8]) -> Vec<u8> {
        let mut v = b"8BPS".to_vec();
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&[0; 6]);
        v.extend_from_slice(&3u16.to_be_bytes());
        v.extend_from_slice(&1u32.to_be_bytes());
        v.extend_from_slice(&width.to_be_bytes());
        v.extend_from_slice(&8u16.to_be_bytes());
        v.extend_from_slice(&3u16.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&u32::try_from(resources.len()).unwrap().to_be_bytes());
        v.extend_from_slice(resources);
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(image_data);
        v
    }

    /// A 1x1 file with a raw composite of three samples.
    fn raw_file(resources: &[u8]) -> Vec<u8> {
        file(1, resources, &[0, 0, 10, 20, 30])
    }

    /// A `width` by 1 file with a PackBits composite: one byte count and one row per channel.
    fn packbits_file(width: u32, row: &[u8]) -> Vec<u8> {
        let count = u16::try_from(row.len()).unwrap().to_be_bytes();
        let mut data = vec![0, 1];
        for _ in 0..3 {
            data.extend_from_slice(&count);
        }
        for _ in 0..3 {
            data.extend_from_slice(row);
        }
        file(width, &[], &data)
    }

    /// One `8BIM` resource with an empty name.
    fn resource(id: u16, body: &[u8]) -> Vec<u8> {
        let mut v = b"8BIM".to_vec();
        v.extend_from_slice(&id.to_be_bytes());
        v.extend_from_slice(&[0, 0]);
        v.extend_from_slice(&u32::try_from(body.len()).unwrap().to_be_bytes());
        v.extend_from_slice(body);
        if body.len() % 2 == 1 {
            v.push(0);
        }
        v
    }

    #[test]
    fn a_plain_file_decodes() {
        let frame = decode(&raw_file(&[])).expect("decodes");
        assert_eq!(frame.rgb, [10, 20, 30]);
    }

    #[test]
    fn a_slices_resource_is_refused_before_the_crate_sizes_a_collection_from_it() {
        // Under 100 bytes: a version 7 slices block whose descriptor claims 0xFFFFFFFF items. The
        // crate would ask for hundreds of GB and abort the process on the failed allocation.
        let mut body = 7i32.to_be_bytes().to_vec();
        body.extend_from_slice(&[0; 20]);
        body.extend_from_slice(&16i32.to_be_bytes());
        body.extend_from_slice(&[0; 8]);
        body.extend_from_slice(&u32::MAX.to_be_bytes());
        let crafted = raw_file(&resource(SLICES_RESOURCE, &body));
        assert!(crafted.len() < 200);
        for err in [probe(&crafted).unwrap_err(), decode(&crafted).unwrap_err()] {
            assert!(err.contains("slices"), "{err}");
        }
    }

    #[test]
    fn a_resource_longer_than_its_section_is_refused() {
        let mut crafted = raw_file(&resource(ICC_RESOURCE, &[1, 2, 3, 4]));
        // the resource's own length field follows its 4 + 2 + 2 header bytes, after the 26-byte
        // header, the colour mode length and the section length
        let at = HEADER_LEN + 4 + 4 + 8;
        crafted[at..at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(probe(&crafted).unwrap_err().contains("resource"));
        assert!(decode(&crafted).is_err());
    }

    #[test]
    fn the_icc_profile_is_still_found_among_other_resources() {
        let crafted =
            raw_file(&[resource(1005, &[0; 3]), resource(ICC_RESOURCE, b"icc!")].concat());
        assert_eq!(profile(&crafted), Ok(Some(b"icc!".to_vec())));
    }

    #[test]
    fn a_packbits_row_must_expand_to_exactly_one_row() {
        // 3 pixels wide: a literal run of three bytes is a row
        assert!(decode(&packbits_file(3, &[2, 1, 2, 3])).is_ok());
        // one repeat run of 128 bytes (control -127 gives 128) is no 3-pixel row; without the
        // check the crate would expand to the run's size, at up to 64 times the stored bytes
        let long = packbits_file(3, &[0x81, 7]);
        assert!(decode(&long).unwrap_err().contains("truncated"));
        // too short, and a run cut off by the row's end
        assert!(decode(&packbits_file(3, &[1, 1, 2])).is_err());
        assert!(decode(&packbits_file(3, &[4, 1, 2])).is_err());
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
