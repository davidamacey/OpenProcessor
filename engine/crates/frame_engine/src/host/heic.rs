//! HEIC, HEIF and AVIF photos on the host route (lane H1; AVIF in chapter 9), through libheif.
//!
//! The decoder is the shared library libheif (LGPL-3.0, run R6 measured 1.23.6 at about 41 ms per
//! megapixel, `docs/research/colour_heic_eval.md`) through the `libheif-rs` 3.0.0 binding
//! (<https://docs.rs/libheif-rs/3.0.0/libheif_rs/>), linked dynamically so a user can replace the
//! library (`ATTRIBUTION.md`).
//!
//! What the route takes from a HEIF file, as Pillow with pillow-heif does:
//! - the primary image only (a burst, a depth map or an embedded thumbnail is never read);
//! - the container's own geometry: libheif applies `irot`, `imir` and `clap` while it decodes, so
//!   the frame arrives upright and the EXIF orientation tag, which phones write beside `irot`, is
//!   not applied a second time (the tag reported here is always 1, stored order);
//! - 8-bit RGB: libheif converts YCbCr, a grey image and a 10-bit or 12-bit image to 8 bits, and
//!   the alpha channel of an `RGBA` image is dropped, as `Image.convert('RGB')` does;
//! - the embedded ICC profile of the image, for the colour step (an `nclx` colour description
//!   moves no primaries here, as in pillow-heif).
//!
//! libheif's own security limits stay at their defaults (2^30 pixels, the engine's ceiling too).
//! From libheif 1.18 the pixel limit is enforced when the image is decoded, so a larger claim is
//! answered `huge` by the engine's gate before any decode (libheif 1.17 refuses it as `decoder`
//! when it opens the file):
//! `SecurityLimits` per context, and `max_total_memory`, need `libheif-rs`'s `v1_19` and `v1_20`
//! features, which a development host with libheif 1.17 cannot link. The photo's reserve is
//! therefore not libheif's limit; the host budget bounds it by the estimate of [`peak`].
//!
//! The format is found by content: the `ftyp` box's major brand.

use std::sync::LazyLock;

use libheif_rs::{ColorSpace, HeifContext, ImageHandle, LibHeif, RgbChroma};

use super::{Pixels, need};

/// The brands of a HEIF still image or sequence (ISO/IEC 23008-12): HEVC pictures, AV1 pictures
/// (`avif` and `avis`, AVIF), and the generic ones every HEIF writer lists. An AV1 picture is
/// decoded by libheif's AV1 plugin (`libheif-plugin-dav1d` in the engine image); a host with no
/// AV1 plugin refuses the file as `decoder`.
const BRANDS: [&[u8; 4]; 12] = [
    b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs", b"avif", b"avis",
    b"mif1", b"msf1",
];

/// libheif's global state: started once, with its decoder plugins, and never stopped.
static LIBHEIF: LazyLock<LibHeif> = LazyLock::new(|| match LibHeif::new_checked() {
    Ok(lib) => lib,
    Err(e) => {
        tracing::error!("libheif did not load all its plugins: {e}");
        LibHeif::new()
    }
});

/// Whether the file is a HEIF container by its `ftyp` box (size, `ftyp`, major brand).
pub fn is_heif(data: &[u8]) -> bool {
    data.get(4..12)
        .is_some_and(|head| &head[..4] == b"ftyp" && BRANDS.iter().any(|b| &head[4..] == *b))
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn open(data: &[u8]) -> Result<HeifContext<'_>, String> {
    LazyLock::force(&LIBHEIF);
    HeifContext::read_from_bytes(data).map_err(err)
}

fn primary(context: &HeifContext<'_>) -> Result<ImageHandle, String> {
    context.primary_image_handle().map_err(err)
}

/// The size of the upright frame, from the container alone (libheif reports it after the
/// transformations), and orientation 1: the pixels arrive upright.
pub fn probe(data: &[u8]) -> Result<(u32, u32, u32), String> {
    let handle = primary(&open(data)?)?;
    Ok((handle.width(), handle.height(), 1))
}

/// The decode path's peak beyond the RGB frame, 6 bytes per source pixel: the YCbCr planes (up to
/// 3 B at 10 bit) and libheif's interleaved RGB (3), of which the engine makes its copy.
pub fn peak(source: (u32, u32)) -> u64 {
    need::pixels(source, 6)
}

/// The embedded ICC profile (`prof` or `rICC`) of the primary image, if it has one: libheif's raw
/// profile call answers nothing for an `nclx` description.
pub fn profile(data: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let handle = primary(&open(data)?)?;
    Ok(handle.color_profile_raw().map(|p| p.data))
}

/// The upright frame as 8-bit RGB.
pub fn decode(data: &[u8]) -> Result<Pixels, String> {
    let handle = primary(&open(data)?)?;
    let image = LIBHEIF
        .decode(&handle, ColorSpace::Rgb(RgbChroma::Rgb), None)
        .map_err(err)?;
    let plane = image
        .planes()
        .interleaved
        .ok_or_else(|| "no interleaved RGB plane".to_owned())?;
    if plane.storage_bits_per_pixel != 24 {
        return Err(format!(
            "unsupported sample layout: {} bits per pixel",
            plane.storage_bits_per_pixel
        ));
    }
    let row = plane.width as usize * 3;
    let mut rgb = Vec::with_capacity(row * plane.height as usize);
    for line in plane.data.chunks(plane.stride).take(plane.height as usize) {
        rgb.extend_from_slice(line.get(..row).ok_or("short row")?);
    }
    if rgb.len() != row * plane.height as usize {
        return Err("short plane".into());
    }
    Ok(Pixels {
        rgb,
        width: plane.width,
        height: plane.height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(brand: [u8; 4]) -> Vec<u8> {
        [&[0, 0, 0, 24][..], b"ftyp", &brand, &[0; 12]].concat()
    }

    #[test]
    fn the_major_brand_decides_not_the_name() {
        for brand in BRANDS {
            assert!(is_heif(&head(*brand)), "{brand:?}");
        }
        assert!(!is_heif(&head(*b"qt  ")));
        assert!(!is_heif(&[0, 0, 0, 24]));
        assert!(!is_heif(b"\xFF\xD8\xFF\xE0 not heif at all"));
    }
}
