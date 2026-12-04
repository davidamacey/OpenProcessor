//! The host route's formats other than JPEG and PNG, through the `image` crate 0.25.10, then Pillow's
//! mode conversion (`modes`) and orientation rule (`orientation`).
//!
//! Pillow identifies a file by its content, not its name, and so does
//! `ImageReader::with_guessed_format` (<https://docs.rs/image/0.25.10/image/struct.ImageReader.html>).
//! Only the formats in [`ACCEPTED`] are decoded: each one equals Pillow 13.0.0's pixels on the
//! corpus (`tests/golden_host.rs`). The decode is allowed the photo's reserve (`image::Limits`
//! `max_alloc`, `tiff::decoder::Limits` buffer sizes); the header reads keep the crates' defaults.

use std::io::Cursor;

use image::{DynamicImage, ExtendedColorType, ImageDecoder, ImageFormat, ImageReader, Limits};

use super::orientation::{BadExif, orientation};
use super::{Pixels, modes, need};

/// The formats decoded here (others answer `decoder`; the corpus test lists which and why).
pub const ACCEPTED: [ImageFormat; 4] = [
    ImageFormat::Gif,
    ImageFormat::Bmp,
    ImageFormat::Tiff,
    ImageFormat::WebP,
];

type Reader<'a> = ImageReader<Cursor<&'a [u8]>>;

fn reader(data: &[u8]) -> Result<(Reader<'_>, ImageFormat), String> {
    let reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    match reader.format() {
        Some(f) if ACCEPTED.contains(&f) => Ok((reader, f)),
        _ => Err("cannot identify image file".into()),
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The orientation Pillow's `getexif()` gives: a TIFF's own directory, else the container's
/// EXIF block and XMP packet.
fn tag(decoder: &mut dyn ImageDecoder, format: ImageFormat) -> Result<u32, String> {
    if format == ImageFormat::Tiff {
        return Ok(decoder.orientation().map_err(err)?.to_exif().into());
    }
    let exif = decoder.exif_metadata().map_err(err)?;
    let xmp = decoder.xmp_metadata().map_err(err)?;
    orientation(exif.as_deref(), xmp.as_deref()).map_err(|BadExif| "bad EXIF block".to_owned())
}

/// The stored size from the header alone and the orientation.
pub fn probe(data: &[u8]) -> Result<(u32, u32, u32), String> {
    let (reader, format) = reader(data)?;
    let mut decoder = reader.into_decoder().map_err(err)?;
    let tag = tag(&mut decoder, format)?;
    let (w, h) = decoder.dimensions();
    Ok((w, h, tag))
}

/// Whether Pillow opens the image as `RGB` or `RGBA` (the modes whose profile it converts).
fn truecolour(original: ExtendedColorType) -> bool {
    matches!(
        original,
        ExtendedColorType::Rgb8
            | ExtendedColorType::Rgba8
            | ExtendedColorType::Rgb16
            | ExtendedColorType::Rgba16
    )
}

/// The profile of an `RGB` or `RGBA` image, from the header.
pub fn profile(data: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let (reader, _) = reader(data)?;
    let mut decoder = reader.into_decoder().map_err(err)?;
    if truecolour(decoder.original_color_type()) {
        decoder.icc_profile().map_err(err)
    } else {
        Ok(None)
    }
}

/// The decode path's peak beyond the RGB frame: the decoder's samples (`total_bytes`), none for a
/// 24-bit BMP, which is read into the frame's own buffer; a WebP decodes through RGBA whatever its
/// header says; a CMYK TIFF also holds the 8-bit inks mapped from its samples.
pub fn peak(data: &[u8], source: (u32, u32)) -> Result<u64, String> {
    let (reader, format) = reader(data)?;
    let decoder = reader.into_decoder().map_err(err)?;
    let colour = decoder.original_color_type();
    let samples = decoder.total_bytes();
    Ok(match format {
        ImageFormat::Bmp if colour == ExtendedColorType::Rgb8 => 0,
        ImageFormat::WebP => samples.max(need::pixels(source, 4)),
        _ if is_cmyk(colour) => samples + need::pixels(source, 4),
        _ => samples,
    })
}

fn is_cmyk(colour: ExtendedColorType) -> bool {
    matches!(colour, ExtendedColorType::Cmyk8 | ExtendedColorType::Cmyk16)
}

/// The frame, the decoders allowed `memory` bytes.
pub fn decode(data: &[u8], memory: u64) -> Result<Pixels, String> {
    let (mut reader, _) = reader(data)?;
    let mut limits = Limits::no_limits();
    limits.max_alloc = Some(memory);
    reader.limits(limits);
    let decoder = reader.into_decoder().map_err(err)?;
    if is_cmyk(decoder.original_color_type()) {
        return tiff_cmyk(data, memory);
    }
    let image = DynamicImage::from_decoder(decoder).map_err(err)?;
    let (width, height) = (image.width(), image.height());
    Ok(Pixels {
        rgb: to_rgb(image)?,
        width,
        height,
    })
}

/// A CMYK TIFF: the `image` crate converts CMYK by its own rounding, so the ink samples are read
/// through the `tiff` crate it wraps (<https://docs.rs/tiff/0.11.3>) and converted as Pillow does
/// (16-bit samples by their high byte, raw mode `CMYK;16B`).
fn tiff_cmyk(data: &[u8], memory: u64) -> Result<Pixels, String> {
    use tiff::decoder::{Decoder, DecodingResult};
    let bytes = usize::try_from(memory).unwrap_or(usize::MAX);
    // the struct is non-exhaustive: the defaults keep the 1 MiB cap on an IFD value
    let mut limits = tiff::decoder::Limits::default();
    limits.decoding_buffer_size = bytes;
    limits.intermediate_buffer_size = bytes;
    let mut decoder = Decoder::new(Cursor::new(data))
        .map_err(err)?
        .with_limits(limits);
    let (width, height) = decoder.dimensions().map_err(err)?;
    let cmyk: Vec<u8> = match decoder.read_image().map_err(err)? {
        DecodingResult::U8(v) => v,
        DecodingResult::U16(v) => v.iter().map(|s| s.to_be_bytes()[0]).collect(),
        _ => return Err("unsupported CMYK sample type".into()),
    };
    Ok(Pixels {
        rgb: modes::cmyk_to_rgb(&cmyk),
        width,
        height,
    })
}

/// `Image.convert('RGB')` of what the decoder gave.
fn to_rgb(image: DynamicImage) -> Result<Vec<u8>, String> {
    Ok(match image {
        DynamicImage::ImageLuma8(b) => modes::grey_to_rgb(b.as_raw(), 1),
        DynamicImage::ImageLumaA8(b) => modes::grey_to_rgb(b.as_raw(), 2),
        DynamicImage::ImageRgb8(b) => b.into_raw(),
        DynamicImage::ImageRgba8(b) => modes::colour_to_rgb(b.as_raw(), 4),
        DynamicImage::ImageLuma16(b) => modes::grey16_to_rgb(b.as_raw()),
        DynamicImage::ImageLumaA16(b) => modes::high_bytes_to_rgb(b.as_raw(), 2, true),
        DynamicImage::ImageRgb16(b) => modes::high_bytes_to_rgb(b.as_raw(), 3, false),
        DynamicImage::ImageRgba16(b) => modes::high_bytes_to_rgb(b.as_raw(), 4, false),
        other => return Err(format!("unsupported sample type {:?}", other.color())),
    })
}
