//! JPEG XL photos on the host route, through `jxl-oxide` 0.12.6 (pure Rust, MIT OR Apache-2.0;
//! <https://docs.rs/jxl-oxide/0.12.6/jxl_oxide/>).
//!
//! What the route takes from a JPEG XL file:
//! - the first frame of a bare codestream or of an ISO BMFF container (an animation shows its first
//!   frame, as a still does); a file cut anywhere in its frames is refused, because the
//!   crate would render the part it has;
//! - the orientation of the image header, which `jxl-oxide` applies while it writes the samples
//!   (`JxlImage::width` and `height` are documented "with orientation applied"), so the frame
//!   arrives upright and the tag reported here is always 1, as for HEIF;
//! - 8-bit RGB: a grey image is spread over three channels, the alpha channel is dropped, and a
//!   CMYK image is refused by name (the route has no ink conversion for it);
//! - the colour description of the rendered image as an ICC profile for the colour step, left out
//!   when it is sRGB (CICP 1/13/0/1) and for a grey image.
//!
//! The crate's own policy page treats a panic on a crafted file as out of scope and asks users to
//! guard the decoder, so every call runs under `catch_unwind` and a panic is a `decoder` fault of
//! that photo, never of the engine (`panic = "unwind"` in the release profile). The pixel gate runs
//! first in [`super::admit`], from the header alone, and the decoder's own allocation tracker is
//! capped at the photo's reserve as a second bound.
//!
//! The format is found by content: the bare codestream's `FF 0A` or the container's signature box.

use std::panic::{AssertUnwindSafe, catch_unwind};

use jxl_oxide::{AllocTracker, InitializeResult, JxlImage, PixelFormat};

use super::{Pixels, need};

/// A bare codestream starts with this marker.
const CODESTREAM: [u8; 2] = [0xFF, 0x0A];
/// The container's signature box: length 12, `JXL `, `0D 0A 87 0A`.
const CONTAINER: [u8; 12] = [
    0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];
/// The tracker limit of a header read: the profile and size come from the header alone.
const HEADER_LIMIT: u64 = 64 << 20;
/// CICP of sRGB: primaries 1, transfer 13, matrix 0, full range.
const SRGB_CICP: [u8; 4] = [1, 13, 0, 1];

/// Whether the file is a JPEG XL by its signature.
pub fn is_jxl(data: &[u8]) -> bool {
    data.starts_with(&CODESTREAM) || data.starts_with(&CONTAINER)
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Run `f` so that a panic of the decoder is an error of this photo.
fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("the JPEG XL decoder panicked".into()))
}

/// The image with its header read (no frame decoded), the decoder allowed `limit` bytes.
fn open(data: &[u8], limit: u64) -> Result<JxlImage, String> {
    let limit = usize::try_from(limit).unwrap_or(usize::MAX);
    let mut uninit = JxlImage::builder()
        .alloc_tracker(AllocTracker::with_limit(limit))
        .build_uninit();
    uninit.feed_bytes(data).map_err(err)?;
    match uninit.try_init().map_err(err)? {
        InitializeResult::Initialized(image) => Ok(image),
        InitializeResult::NeedMoreData(_) => Err("truncated JPEG XL header".into()),
    }
}

/// The upright size from the header alone, and orientation 1.
pub fn probe(data: &[u8]) -> Result<(u32, u32, u32), String> {
    guarded(|| {
        let image = open(data, HEADER_LIMIT)?;
        Ok((image.width(), image.height(), 1))
    })
}

/// The colour description of the rendered image, for an RGB image that is not sRGB.
pub fn profile(data: &[u8]) -> Result<Option<Vec<u8>>, String> {
    guarded(|| {
        let image = open(data, HEADER_LIMIT)?;
        let rgb = matches!(image.pixel_format(), PixelFormat::Rgb | PixelFormat::Rgba);
        if !rgb || image.rendered_cicp() == Some(SRGB_CICP) {
            return Ok(None);
        }
        Ok(Some(image.rendered_icc()))
    })
}

/// The samples per pixel the renderer writes: three colour channels or one grey, and an alpha
/// channel it renders too.
fn samples(format: PixelFormat) -> Result<u64, String> {
    match format {
        PixelFormat::Rgb => Ok(3),
        PixelFormat::Rgba => Ok(4),
        PixelFormat::Gray => Ok(1),
        PixelFormat::Graya => Ok(2),
        other => Err(format!("unsupported JPEG XL pixel format {other:?}")),
    }
}

/// The decode path's peak beyond the RGB frame: the renderer's `f32` samples and the 8-bit
/// samples written from them.
pub fn peak(data: &[u8], source: (u32, u32)) -> Result<u64, String> {
    guarded(|| {
        let samples = samples(open(data, HEADER_LIMIT)?.pixel_format())?;
        Ok(need::pixels(source, samples * (4 + 1)))
    })
}

/// The first frame as 8-bit RGB, upright, the decoder allowed `memory` bytes.
pub fn decode(data: &[u8], memory: u64) -> Result<Pixels, String> {
    guarded(|| {
        // `open` fed every byte already; feeding them again would make a cut file read its own
        // start as the missing end and decode as a picture
        let mut image = open(data, memory)?;
        image.finalize().map_err(err)?;
        // the crate renders a frame it has only partly read; `is_loading_done` is its word for
        // "no missing animation keyframe and no partly loaded frame"
        if !image.is_loading_done() {
            return Err("truncated JPEG XL file".into());
        }
        let channels = match image.pixel_format() {
            PixelFormat::Rgb | PixelFormat::Rgba => 3,
            PixelFormat::Gray | PixelFormat::Graya => 1,
            other => return Err(format!("unsupported JPEG XL pixel format {other:?}")),
        };
        let (width, height) = (image.width(), image.height());
        let render = image.render_frame(0).map_err(err)?;
        let mut stream = render.stream_no_alpha();
        let wanted = width as usize * height as usize * channels;
        let mut samples = vec![0u8; wanted];
        if stream.write_to_buffer(&mut samples) != wanted {
            return Err("short JPEG XL frame".into());
        }
        let rgb = if channels == 1 {
            samples.iter().flat_map(|g| [*g; 3]).collect()
        } else {
            samples
        };
        Ok(Pixels { rgb, width, height })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_signature_decides_not_the_name() {
        assert!(is_jxl(&[0xFF, 0x0A, 1, 2]));
        assert!(is_jxl(&[
            0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A, 9
        ]));
        assert!(!is_jxl(b"\xFF\xD8\xFF\xE0 a JPEG"));
        assert!(!is_jxl(&[0xFF]));
    }

    #[test]
    fn a_truncated_header_is_a_fault_not_a_panic() {
        assert!(probe(&[0xFF, 0x0A]).is_err());
        assert!(decode(&[0xFF, 0x0A, 0x00], 1 << 20).is_err());
    }
}
