//! The submitted image: base64 text to RGB pixels.

use std::io::Cursor;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD_PAD_INDIFFERENT;
use image::{ImageReader, Limits};

use crate::error::SegmentError;

/// The longest side accepted: sam3rs's own bound (`sam3rs::MAX_IMAGE_SIDE`).
pub const MAX_SIDE: u32 = sam3rs::MAX_IMAGE_SIDE as u32;
/// The decoder's allocation bound, which stops a small file that claims a huge picture.
const MAX_DECODE_BYTES: u64 = 1 << 30;

/// An 8-bit RGB image, rows of `width * 3` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height * 3` interleaved bytes.
    pub rgb: Vec<u8>,
}

/// Decode a base64 JPEG or PNG (the `data:...;base64,` prefix is tolerated) into RGB. EXIF orientation
/// is not applied, as Python's `Image.open(...).convert('RGB')` did not.
///
/// # Errors
///
/// [`SegmentError::BadImage`] when the text is not base64, the bytes are not a JPEG or PNG within
/// [`MAX_SIDE`], or decoding fails.
pub fn decode_image(encoded: &str) -> Result<DecodedImage, SegmentError> {
    let body = match encoded.strip_prefix("data:") {
        Some(rest) => {
            rest.split_once(',')
                .ok_or_else(|| SegmentError::BadImage("a data: URL without a comma".into()))?
                .1
        }
        None => encoded,
    };
    let compact: String = body.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = STANDARD_PAD_INDIFFERENT
        .decode(compact)
        .map_err(|e| SegmentError::BadImage(format!("not base64: {e}")))?;
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| SegmentError::BadImage(e.to_string()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    reader.limits(limits);
    let pixels = reader
        .decode()
        .map_err(|e| SegmentError::BadImage(e.to_string()))?
        .to_rgb8();
    Ok(DecodedImage {
        width: pixels.width() as usize,
        height: pixels.height() as usize,
        rgb: pixels.into_raw(),
    })
}
