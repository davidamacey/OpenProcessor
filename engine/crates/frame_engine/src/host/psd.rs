//! Photoshop (PSD) photos on the host route: the merged composite image only, read from the image
//! data section by this module (Adobe's Photoshop file format specification, "File header
//! section" and "Image data section").
//!
//! The format keeps the composite in its last section, planar, raw (compression 0) or one PackBits
//! run list per row (compression 1, with a table of each row's byte count before the rows). A file
//! saved without "maximize compatibility" has no composite for any reader, and the layers are
//! never drawn here: the colour mode data, image resource and layer and mask sections are skipped
//! by their lengths, so a layer stored with ZIP compression (ImageMagick writes them for a PNG
//! source) is never read. No crate is used: `psd` 0.3.5 (the last release, 4 Jan 2024) parses every
//! layer to reach the composite and panics on ZIP layer data ("Zip compression currently
//! unsupported"), and `zune-psd` 0.5.1 reads only `width * height / channels` samples of each raw
//! 8-bit plane (`decoder.rs`, its uncompressed 8-bit branch), so a raw composite decodes wrong with
//! no error. Every read here is bounds-checked; a damaged file is an `Err`, never a panic.
//!
//! What is decoded and what is refused by name, from the 26-byte file header:
//! - 8-bit RGB and 8-bit grey are decoded; 16-bit, 32-bit and 1-bit depths, and the CMYK, Lab,
//!   indexed, duotone, bitmap and multichannel modes, are refused;
//! - version 2 (PSB, the large format) is refused;
//! - the colour planes come first; extra channels (alpha, spot colours) are dropped, as
//!   `convert('RGB')` drops alpha, and a file with fewer channels than its mode has is refused;
//! - the embedded ICC profile (image resource 1039) is handed to the colour step; a resource that
//!   claims more bytes than its section holds is refused;
//! - every row of a PackBits composite must expand to exactly one row of samples, which a walk
//!   without allocation proves before any pixel is written (a run list can claim 64 times its
//!   stored size).
//!
//! The format is found by content: `8BPS`.

use super::{Pixels, need};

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
    for resource in Resources::of(data) {
        resource?;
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

/// The decode path's peak beyond the RGB frame: the colour planes.
pub fn peak(data: &[u8], source: (u32, u32)) -> Result<u64, String> {
    let colours = if header(data)?.mode == RGB { 3 } else { 1 };
    Ok(need::pixels(source, colours))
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

/// Whether the composite is all there, every channel of it, so a truncated file is refused rather
/// than decoded as a picture with a missing end. Raw data must hold every sample;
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

/// The colour planes of the composite, planar: `colours` planes of `width * height` samples.
/// `None` when the section is missing, truncated or holds fewer channels than `colours`.
fn colour_planes(data: &[u8], header: &Header, colours: usize) -> Option<Vec<u8>> {
    if composite_complete(data, header) != Some(true) {
        return None;
    }
    let at = image_data_at(data)?;
    let channels = usize::from(be16(data, 12)?);
    if channels < colours {
        return None;
    }
    let width = header.width as usize;
    let height = header.height as usize;
    let samples = colours.checked_mul(width)?.checked_mul(height)?;
    let body = data.get(at + 2..)?;
    match be16(data, at)? {
        0 => Some(body.get(..samples)?.to_vec()),
        1 => {
            let table = channels.checked_mul(height)?.checked_mul(2)?;
            let counts = body.get(..colours.checked_mul(height)?.checked_mul(2)?)?;
            let mut rest = body.get(table..)?;
            let mut planes = Vec::with_capacity(samples);
            for c in counts.as_chunks::<2>().0 {
                let (row, tail) = rest.split_at_checked(usize::from(u16::from_be_bytes(*c)))?;
                unpack_row(row, &mut planes)?;
                rest = tail;
            }
            (planes.len() == samples).then_some(planes)
        }
        _ => None,
    }
}

/// One PackBits row appended to `out` (the walk of `packbits_len`, which has already proved the
/// row; `None` only for a row it would refuse).
fn unpack_row(row: &[u8], out: &mut Vec<u8>) -> Option<()> {
    let mut at = 0usize;
    while let Some(&control) = row.get(at) {
        let n = i8::from_be_bytes([control]);
        at += 1;
        match n {
            0.. => {
                let end = at.checked_add(usize::from(control) + 1)?;
                out.extend_from_slice(row.get(at..end)?);
                at = end;
            }
            -127..=-1 => {
                let value = *row.get(at)?;
                at += 1;
                out.extend(std::iter::repeat_n(
                    value,
                    1 + usize::from(n.unsigned_abs()),
                ));
            }
            -128 => {}
        }
    }
    Some(())
}

/// The composite image as 8-bit RGB (grey repeated into the three channels).
pub fn decode(data: &[u8]) -> Result<Pixels, String> {
    let h = header(data)?;
    let colours = if h.mode == RGB { 3 } else { 1 };
    let planes = colour_planes(data, &h, colours)
        .ok_or_else(|| "the PSD composite image is missing or truncated".to_owned())?;
    let plane = h.width as usize * h.height as usize;
    let mut rgb = Vec::with_capacity(plane * 3);
    if colours == 3 {
        let (r, rest) = planes.split_at(plane);
        let (g, b) = rest.split_at(plane);
        for ((r, g), b) in r.iter().zip(g).zip(b) {
            rgb.extend_from_slice(&[*r, *g, *b]);
        }
    } else {
        for v in &planes {
            rgb.extend_from_slice(&[*v, *v, *v]);
        }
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
    fn a_slices_resource_is_skipped_like_every_resource_but_the_profile() {
        // Photoshop writes a slices resource (1050) into its files; this one claims 0xFFFFFFFF
        // items, which a reader that parsed it would try to allocate
        let mut body = 7i32.to_be_bytes().to_vec();
        body.extend_from_slice(&[0; 20]);
        body.extend_from_slice(&16i32.to_be_bytes());
        body.extend_from_slice(&[0; 8]);
        body.extend_from_slice(&u32::MAX.to_be_bytes());
        let crafted = raw_file(&resource(1050, &body));
        assert_eq!(probe(&crafted), Ok((1, 1, 1)));
        assert_eq!(decode(&crafted).expect("decodes").rgb, [10, 20, 30]);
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
        // check the row would expand to the run's size, at up to 64 times the stored bytes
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

    /// A `width` by 1 RGB file with `channels` channels, the layer and mask section `layers`
    /// (its body) and the composite `image_data` with its compression word.
    fn layered_file(channels: u16, width: u32, layers: &[u8], image_data: &[u8]) -> Vec<u8> {
        let mut v = b"8BPS".to_vec();
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&[0; 6]);
        v.extend_from_slice(&channels.to_be_bytes());
        v.extend_from_slice(&1u32.to_be_bytes());
        v.extend_from_slice(&width.to_be_bytes());
        v.extend_from_slice(&8u16.to_be_bytes());
        v.extend_from_slice(&3u16.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&u32::try_from(layers.len()).unwrap().to_be_bytes());
        v.extend_from_slice(layers);
        v.extend_from_slice(image_data);
        v
    }

    /// The layer and mask section of one `width` by 1 layer whose three channels are stored with
    /// compression 2 (ZIP), as ImageMagick writes a layer made from a PNG; `zipped` is each
    /// channel's stored bytes.
    fn zip_layer_section(width: u32, zipped: &[u8]) -> Vec<u8> {
        let channel_len = u32::try_from(2 + zipped.len()).unwrap();
        let mut info = 1i16.to_be_bytes().to_vec();
        for edge in [0i32, 0, 1, i32::try_from(width).unwrap()] {
            info.extend_from_slice(&edge.to_be_bytes());
        }
        info.extend_from_slice(&3u16.to_be_bytes());
        for id in 0i16..3 {
            info.extend_from_slice(&id.to_be_bytes());
            info.extend_from_slice(&channel_len.to_be_bytes());
        }
        info.extend_from_slice(b"8BIMnorm");
        info.extend_from_slice(&[255, 0, 0, 0]);
        // extra data: no mask, no blending ranges, an empty name padded to 4 bytes
        info.extend_from_slice(&12u32.to_be_bytes());
        info.extend_from_slice(&[0; 8]);
        info.extend_from_slice(&[0; 4]);
        for _ in 0..3 {
            info.extend_from_slice(&2u16.to_be_bytes());
            info.extend_from_slice(zipped);
        }
        let mut section = u32::try_from(info.len()).unwrap().to_be_bytes().to_vec();
        section.extend_from_slice(&info);
        section.extend_from_slice(&0u32.to_be_bytes());
        section
    }

    #[test]
    fn a_zip_compressed_layer_is_never_read_for_the_composite() {
        // the layout of an ImageMagick file made from a PNG (the chapter 9 public sample): ZIP
        // layer channels, then a PackBits composite; the layers are not this route's to draw
        let rle = [
            0u8, 1, 0, 4, 0, 4, 0, 2, 2, 10, 11, 12, 2, 20, 21, 22, 0xfe, 30,
        ];
        let crafted = layered_file(3, 3, &zip_layer_section(3, &[0x78, 0x9c, 0xde, 0xad]), &rle);
        let frame = decode(&crafted).expect("the composite decodes");
        assert_eq!(frame.rgb, [10, 20, 30, 11, 21, 30, 12, 22, 30]);
    }

    #[test]
    fn extra_channels_are_dropped_and_a_missing_colour_channel_is_refused() {
        // RGB plus an alpha plane, raw: the three colour planes are the picture
        let rgba = layered_file(4, 1, &[], &[0, 0, 10, 20, 30, 99]);
        assert_eq!(decode(&rgba).expect("decodes").rgb, [10, 20, 30]);
        let two = layered_file(2, 1, &[], &[0, 0, 10, 20]);
        assert!(decode(&two).is_err());
    }

    #[test]
    fn no_cut_or_flipped_byte_of_a_file_panics() {
        // Every prefix and every byte replaced by 0xFF of a layered PackBits file answers Ok or
        // Err; a panic fails the test, since the decoder runs under no catch_unwind
        let rle = [
            0u8, 1, 0, 4, 0, 4, 0, 2, 2, 10, 11, 12, 2, 20, 21, 22, 0xfe, 30,
        ];
        let good = layered_file(3, 3, &zip_layer_section(3, &[0x78, 0x9c]), &rle);
        for cut in 0..good.len() {
            let _ = probe(&good[..cut]);
            let _ = decode(&good[..cut]);
        }
        for at in 0..good.len() {
            let mut bad = good.clone();
            bad[at] = 0xff;
            let _ = probe(&bad);
            let _ = decode(&bad);
        }
    }
}
