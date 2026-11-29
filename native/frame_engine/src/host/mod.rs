//! The host route (plan 17 N1a): a photo nvJPEG does not take (`cpu_<reason>` of
//! `jpeg_header::route`) is decoded on the CPU of its decode lane and uploaded, then follows the
//! same branches. A port of `frame_engine/host_decode.py` over `src/utils/image_decode.py`:
//!
//! 1. [`admit`], before any budget is reserved (`FrameEngine._source`): the size from the header
//!    alone (`host_decode.probe`); past twice Pillow's `MAX_IMAGE_PIXELS` it is `huge` (Pillow's
//!    `DecompressionBombError`), a file no decoder here opens is `decoder`, and past
//!    `OP_FRAME_ENGINE_MAX_MEGAPIXELS` it is `huge`. The frame's need is
//!    `photo::budget::host_need_bytes`: the frame arrives upright, so no oriented copy is held
//!    next to it.
//! 2. [`decode_checked`], on the decode lane (`FrameEngine._decode_host`): the upright frame;
//!    a failed decode, or a pixel count other than the header's, is `decoder`.
//!
//! JPEG goes through libjpeg-turbo (`jpeg`), HEIF and AVIF through libheif (`heic`), JPEG XL
//! (`jxl`), JPEG 2000 (`jp2`), Photoshop (`psd`) and SVG (`svg`) through their own decoders, and the
//! rest through the `image` crate (`formats`); all apply Pillow's mode conversions (`modes`) and its orientation rule
//! (`orientation`), the pixels moved by [`orient_host`], the host twin of `orient.cu`. The
//! profile of an `RGB` or `RGBA` image is read with the size, from the header as Pillow's
//! `Image.open` reads `info["icc_profile"]`, so the colour step's table is ready before the decode
//! job; the lane gathers the upright frame through it after the upload, the one colour path of
//! both routes (plan 17 section 3, "Colour").

mod formats;
mod heic;
mod jp2;
mod jpeg;
mod jxl;
pub mod modes;
pub mod orientation;
mod png;
mod psd;
mod svg;

use crate::jpeg_header::{Kind, header_segments, jpeg_end, jpeg_header};
use crate::kernels::{orient_host, oriented_dims, reorients};

/// Pillow's `Image.MAX_IMAGE_PIXELS`; `Image.open` raises past twice this.
pub const MAX_IMAGE_PIXELS: u64 = 89_478_485;

const EXIF_TAG: &[u8] = b"Exif\0\0";
const XMP_TAG: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// A decoded frame before orientation: interleaved RGB.
#[derive(Debug)]
struct Pixels {
    rgb: Vec<u8>,
    width: u32,
    height: u32,
}

/// An upright frame decoded on the host.
#[derive(Debug)]
pub struct HostFrame {
    /// Interleaved RGB, `width * height * 3` bytes.
    pub rgb: Vec<u8>,
    /// Columns of the upright frame.
    pub width: u32,
    /// Rows of the upright frame.
    pub height: u32,
    /// The EXIF orientation 1 to 8 applied to make it (1: stored order).
    pub frame: u32,
}

/// A photo the host route admitted: its pixel count by the header and the bytes it reserves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admitted {
    /// `(width, height)` of the upright frame.
    pub size: (u32, u32),
    /// The EXIF orientation 1 to 8 the decode will apply (1: stored order).
    pub frame: u32,
    /// `(width, height)` as stored, what `prep_budget.host_need_bytes` measures.
    pub stored: (u32, u32),
    /// The embedded profile of an `RGB` or `RGBA` image, for the colour step.
    pub icc: Option<Vec<u8>>,
}

/// Pillow's JPEG plugin takes a file that starts `FF D8 FF`.
fn is_jpeg(data: &[u8]) -> bool {
    data.starts_with(&[0xFF, 0xD8, 0xFF])
}

/// What Pillow's JPEG plugin keeps of the header segments: the `Exif` APP1 payloads joined (the
/// first with its tag), the last XMP packet.
fn jpeg_metadata(data: &[u8]) -> (Option<Vec<u8>>, Option<&[u8]>) {
    let mut exif: Option<Vec<u8>> = None;
    let mut xmp = None;
    for (marker, payload) in header_segments(data) {
        if marker != 0xE1 {
            continue;
        }
        if payload.starts_with(EXIF_TAG) {
            match &mut exif {
                Some(e) => e.extend_from_slice(&payload[EXIF_TAG.len()..]),
                None => exif = Some(payload.to_vec()),
            }
        } else if let Some(packet) = payload.strip_prefix(XMP_TAG) {
            xmp = Some(packet);
        }
    }
    (exif, xmp)
}

/// The container a photo is in, found by its content: the first bytes, never the name.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Container {
    /// JPEG, MPO and Insta360 `.insp` (the first picture; bytes after its end are never read).
    Jpeg,
    /// HEIC, HEIF and AVIF.
    Heif,
    Png,
    Jxl,
    Jp2,
    Psd,
    Svg,
    /// Everything the `image` crate reads (GIF, BMP, TIFF, WebP).
    Image,
}

impl Container {
    /// The `decoder` names of the table of accepted formats this container is read by: the `image`
    /// crate reads GIF, BMP and WebP (`image`) and TIFF (`tiff`).
    fn decoders(self) -> &'static [&'static str] {
        match self {
            Self::Jpeg => &["jpeg"],
            Self::Heif => &["heif"],
            Self::Png => &["png"],
            Self::Jxl => &["jxl-oxide"],
            Self::Jp2 => &["jpeg2k"],
            Self::Psd => &["psd"],
            Self::Svg => &["resvg"],
            Self::Image => &["image", "tiff"],
        }
    }
}

/// Whether the content of `data` is read by one of the `allowed` decoders (the `decoder` names of
/// the table of accepted formats, [`op_config::formats::decoders_of`]). The engine finds the
/// decoder by content, so a file named for one type but holding another is judged by what it is.
#[must_use]
pub fn decoder_allowed(data: &[u8], allowed: &[String]) -> bool {
    container(data)
        .decoders()
        .iter()
        .any(|d| allowed.iter().any(|a| a == d))
}

fn container(data: &[u8]) -> Container {
    if is_jpeg(data) {
        Container::Jpeg
    } else if heic::is_heif(data) {
        Container::Heif
    } else if png::is_png(data) {
        Container::Png
    } else if jxl::is_jxl(data) {
        Container::Jxl
    } else if jp2::is_jp2(data) {
        Container::Jp2
    } else if psd::is_psd(data) {
        Container::Psd
    } else if svg::is_svg(data) {
        Container::Svg
    } else {
        Container::Image
    }
}

/// The stored size and the orientation the decode will apply. `host_decode.probe` reads the size
/// alone (the pixel count is what Python uses); the native flow cuts the round-1 inputs before
/// the decode, so it needs the upright size too, read by the same rule as [`decode`].
fn probe(data: &[u8]) -> Result<(u32, u32, u32), String> {
    let bad = |_| "bad EXIF block".to_owned();
    match container(data) {
        Container::Jpeg => {
            let h = jpeg_header(data);
            if h.kind != Kind::Jpeg {
                return Err("no frame header".into());
            }
            let (exif, xmp) = jpeg_metadata(data);
            let tag = orientation::orientation(exif.as_deref(), xmp).map_err(bad)?;
            Ok((h.width, h.height, tag))
        }
        Container::Heif => heic::probe(data),
        Container::Png => {
            let m = png::chunks(data)?;
            let tag = orientation::orientation(m.exif.as_deref(), m.xmp).map_err(bad)?;
            Ok((m.width, m.height, tag))
        }
        Container::Jxl => jxl::probe(data),
        Container::Jp2 => jp2::probe(data),
        Container::Psd => psd::probe(data),
        Container::Svg => svg::probe(data),
        Container::Image => formats::probe(data),
    }
}

/// The embedded profile of an `RGB` or `RGBA` image (`image_decode._decode` reads it from
/// `Image.open`'s header, for those modes only; a JPEG's for three components). The native flow
/// builds the colour table before the decode job, so it is read here, from the header too.
fn profile(data: &[u8]) -> Result<Option<Vec<u8>>, String> {
    match container(data) {
        Container::Jpeg => {
            let h = jpeg_header(data);
            Ok(if h.components == 3 { h.icc } else { None })
        }
        Container::Heif => heic::profile(data),
        Container::Png => png::profile(data),
        Container::Jxl => jxl::profile(data),
        Container::Psd => psd::profile(data),
        // no profile is read: JPEG 2000 files are taken as sRGB, an SVG is sRGB by definition
        Container::Jp2 | Container::Svg => Ok(None),
        Container::Image => formats::profile(data),
    }
}

/// Step 1: the upright size, need and profile of an admitted photo (the profile after the size
/// gates, so a photo past them is `huge` whatever its profile).
///
/// # Errors
///
/// The photo's status: `decoder` when no decoder here opens it, `huge` past the gates.
pub fn admit(data: &[u8], max_megapixels: f64) -> Result<Admitted, &'static str> {
    let failed = |e: String| {
        tracing::debug!("host probe failed: {e}");
        "decoder"
    };
    let (w, h, tag) = probe(data).map_err(failed)?;
    let pixels = u64::from(w) * u64::from(h);
    if pixels > 2 * MAX_IMAGE_PIXELS {
        return Err("huge");
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "the Python gate divides a float"
    )]
    if pixels as f64 / 1e6 > max_megapixels {
        return Err("huge");
    }
    Ok(Admitted {
        size: oriented_dims(w, h, tag),
        frame: orientation::frame(tag),
        stored: (w, h),
        icc: profile(data).map_err(failed)?,
    })
}

/// `host_decode.decode`: the upright frame.
///
/// # Errors
///
/// Why there is none: the decoder's message (a damaged file, an unsupported format or mode).
pub fn decode(data: &[u8]) -> Result<HostFrame, String> {
    let (_, _, tag) = probe(data)?;
    let p = match container(data) {
        Container::Jpeg => {
            let h = jpeg_header(data);
            let d = jpeg::decode(data, h.components, jpeg_end(data).is_some())?;
            Pixels {
                rgb: d.pixels,
                width: d.width,
                height: d.height,
            }
        }
        Container::Heif => heic::decode(data)?,
        Container::Png => png::decode(data)?,
        Container::Jxl => jxl::decode(data)?,
        Container::Jp2 => jp2::decode(data)?,
        Container::Psd => psd::decode(data)?,
        Container::Svg => svg::decode(data)?,
        Container::Image => formats::decode(data)?,
    };
    let (rgb, width, height) = if reorients(tag) {
        orient_host(&p.rgb, p.width, p.height, tag)
    } else {
        (p.rgb, p.width, p.height)
    };
    Ok(HostFrame {
        rgb,
        width,
        height,
        frame: orientation::frame(tag),
    })
}

/// Step 2: the frame decoded on the lane.
///
/// # Errors
///
/// `decoder` when it does not decode or its size disagrees with the probe's.
pub fn decode_checked(data: &[u8], size: (u32, u32)) -> Result<HostFrame, &'static str> {
    let frame = decode(data).map_err(|e| {
        tracing::debug!("host decode failed: {e}");
        "decoder"
    })?;
    if (frame.width, frame.height) != size {
        return Err("decoder");
    }
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Container; 8] = [
        Container::Jpeg,
        Container::Heif,
        Container::Png,
        Container::Jxl,
        Container::Jp2,
        Container::Psd,
        Container::Svg,
        Container::Image,
    ];

    #[test]
    fn every_decoder_of_the_table_is_read_by_a_container_and_no_other_is_named() {
        let named: std::collections::BTreeSet<&str> = ALL
            .iter()
            .flat_map(|c| c.decoders().iter().copied())
            .collect();
        let table: std::collections::BTreeSet<&str> = op_config::formats::rows()
            .iter()
            .filter(|r| r.kind == op_config::formats::Kind::Photo)
            .map(|r| r.decoder.as_str())
            .collect();
        assert_eq!(named, table);
    }

    #[test]
    fn content_of_a_decoder_that_is_switched_off_is_refused_whatever_the_name() {
        let only_jpeg_and_png = op_config::formats::decoders_of_setting(Some(".jpg,.png")).unwrap();
        let svg = b"<svg xmlns=\"http://www.w3.org/2000/svg\"/>";
        let psd = b"8BPS\0\x01";
        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0];
        assert!(!decoder_allowed(svg, &only_jpeg_and_png));
        assert!(!decoder_allowed(psd, &only_jpeg_and_png));
        assert!(decoder_allowed(&jpeg, &only_jpeg_and_png));
        let everything = op_config::formats::decoders_of_setting(None).unwrap();
        assert!(decoder_allowed(svg, &everything) && decoder_allowed(psd, &everything));
    }
}
