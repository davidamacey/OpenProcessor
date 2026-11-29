//! SVG pictures on the host route, rasterised once through `resvg` 0.50.0 over `usvg` 0.50.0
//! (Apache-2.0 OR MIT; <https://docs.rs/resvg/0.50.0/resvg/>, <https://docs.rs/usvg/0.50.0/usvg/>).
//!
//! An SVG has no pixels of its own, so the frame is the picture drawn at the largest rendition
//! side ([`RASTER_SIDE`], `preview_1600` of `photo::derived_files::RENDITIONS`) on a white
//! background, aspect kept; every smaller rendition is cut from it. What the route refuses or
//! leaves out, as a stated limit:
//! - no script runs: resvg has no scripting, no events and no animation (its `unsupported.md`);
//! - no external reference is read: the `ImageHrefResolver`'s string resolver always answers none
//!   and `resources_dir` stays unset, so a file path or URL in `<image href>` draws nothing; an
//!   embedded `data:` image is still drawn;
//! - no font is loaded: the font database stays empty, so text is not drawn;
//! - the input is bounded before parsing ([`MAX_BYTES`]), as `usvg` documents no size limit, and
//!   the raster is bounded by [`RASTER_SIDE`] whatever size the document claims.
//!
//! The format is found by content: after a byte-order mark and white space, an `<svg` element or
//! an XML prologue or doctype followed by one within the first [`SNIFF`] bytes.

use resvg::tiny_skia;
use resvg::usvg::{ImageHrefResolver, Options, Tree};

use super::Pixels;

/// The long side the picture is drawn at, in pixels: the largest rendition.
pub const RASTER_SIDE: u32 = 1600;
/// The largest document parsed.
const MAX_BYTES: usize = 16 << 20;
/// How far into the file the root element is looked for.
const SNIFF: usize = 4096;

/// Whether the file is an SVG document by its first bytes.
pub fn is_svg(data: &[u8]) -> bool {
    let text = data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data);
    let text = text.trim_ascii_start();
    if text.starts_with(b"<svg") {
        return true;
    }
    let head = &text[..text.len().min(SNIFF)];
    (text.starts_with(b"<?xml") || text.starts_with(b"<!"))
        && memchr::memmem::find(head, b"<svg").is_some()
}

fn options() -> Options<'static> {
    Options {
        image_href_resolver: ImageHrefResolver {
            resolve_string: Box::new(|_, _| None),
            ..ImageHrefResolver::default()
        },
        ..Options::default()
    }
}

fn parse(data: &[u8]) -> Result<Tree, String> {
    if data.len() > MAX_BYTES {
        return Err(format!("SVG over {MAX_BYTES} bytes"));
    }
    Tree::from_data(data, &options()).map_err(|e| e.to_string())
}

/// The raster size: the document's aspect with the long side at [`RASTER_SIDE`].
fn raster_size(tree: &Tree) -> Result<(u32, u32), String> {
    let size = tree.size();
    let (w, h) = (size.width(), size.height());
    if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
        return Err("SVG with no size".into());
    }
    let scale = RASTER_SIDE as f32 / w.max(h);
    let side = |v: f32| ((v * scale).round() as u32).clamp(1, RASTER_SIDE);
    Ok((side(w), side(h)))
}

/// The raster size from the parsed document, and orientation 1.
pub fn probe(data: &[u8]) -> Result<(u32, u32, u32), String> {
    let (w, h) = raster_size(&parse(data)?)?;
    Ok((w, h, 1))
}

/// The picture as 8-bit RGB on white.
pub fn decode(data: &[u8]) -> Result<Pixels, String> {
    let tree = parse(data)?;
    let (width, height) = raster_size(&tree)?;
    let mut pixmap = tiny_skia::Pixmap::new(width, height).ok_or("SVG raster has no pixels")?;
    pixmap.fill(tiny_skia::Color::WHITE);
    let size = tree.size();
    let transform = tiny_skia::Transform::from_scale(
        width as f32 / size.width(),
        height as f32 / size.height(),
    );
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    // The background is opaque, so the premultiplied samples are the colours.
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for p in pixmap.data().as_chunks::<4>().0 {
        rgb.extend_from_slice(&p[..3]);
    }
    Ok(Pixels { rgb, width, height })
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDE: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="40" height="20" fill="#f00"/></svg>"##;

    #[test]
    fn the_root_element_decides_not_the_name() {
        assert!(is_svg(WIDE));
        assert!(is_svg(
            b"\xEF\xBB\xBF  \n<?xml version=\"1.0\"?>\n<!-- c --><svg/>"
        ));
        assert!(!is_svg(b"<html><body/></html>"));
        assert!(!is_svg(b"\xFF\xD8\xFF\xE0"));
    }

    #[test]
    fn the_long_side_is_the_largest_rendition_and_the_aspect_is_kept() {
        assert_eq!(probe(WIDE), Ok((RASTER_SIDE, RASTER_SIDE / 2, 1)));
    }

    #[test]
    fn the_picture_is_drawn_on_white_as_rgb() {
        let frame = decode(WIDE).expect("decodes");
        assert_eq!(frame.rgb.len(), (frame.width * frame.height * 3) as usize);
        assert_eq!(&frame.rgb[..3], &[255, 0, 0]);
    }

    #[test]
    fn an_oversized_input_is_refused_before_parsing() {
        let big = vec![b' '; MAX_BYTES + 1];
        assert!(probe(&big).is_err());
    }
}
