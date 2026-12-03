//! The ThumbHash placeholder of a photo, decoded to pixels.
//!
//! The server's `thumbhash` field is the base64 (standard alphabet, padded) of a ThumbHash
//! (<https://evanw.github.io/thumbhash/>), made with the `thumbhash` crate at the same pin that
//! decodes it here, so encoder and decoder are one implementation
//! (<https://docs.rs/thumbhash/0.1.0/thumbhash/fn.thumb_hash_to_rgba.html>). Decoding once in the
//! core serves both apps.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

/// The longest side of a decoded placeholder, in pixels.
const MAX_SIDE: usize = 32;

/// A decoded placeholder: RGBA8 pixels, not premultiplied, at most 32 pixels a side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placeholder {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes: red, green, blue, alpha per pixel, row by row.
    pub rgba: Vec<u8>,
}

/// Why a placeholder could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlaceholderError {
    /// The text is not base64 (standard alphabet, padded).
    #[error("the placeholder is not base64")]
    NotBase64,
    /// The bytes are not a ThumbHash (too short).
    #[error("the placeholder is not a ThumbHash")]
    NotThumbHash,
}

/// Decode a photo's `thumbhash` text.
///
/// # Errors
///
/// [`PlaceholderError`] for text that is not base64 or bytes that are not a ThumbHash.
pub fn decode(thumbhash: &str) -> Result<Placeholder, PlaceholderError> {
    let bytes = STANDARD
        .decode(thumbhash)
        .map_err(|_| PlaceholderError::NotBase64)?;
    let (width, height, rgba) =
        thumbhash::thumb_hash_to_rgba(&bytes).map_err(|()| PlaceholderError::NotThumbHash)?;
    // A header whose aspect ratio is zero or infinite decodes to an empty picture: not a placeholder.
    if !(1..=MAX_SIDE).contains(&width) || !(1..=MAX_SIDE).contains(&height) {
        return Err(PlaceholderError::NotThumbHash);
    }
    Ok(Placeholder {
        width: u32::try_from(width).map_err(|_| PlaceholderError::NotThumbHash)?,
        height: u32::try_from(height).map_err(|_| PlaceholderError::NotThumbHash)?,
        rgba,
    })
}
