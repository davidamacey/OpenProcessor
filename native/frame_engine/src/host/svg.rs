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
//! - an embedded `data:` raster is sized from its header before the renderer decodes it
//!   (`ImageHrefResolver::resolve_data`, <https://docs.rs/usvg/0.50.0/usvg/struct.ImageHrefResolver.html>;
//!   the default resolver only sorts by type and resvg decodes at the picture's own size): one
//!   picture over [`MAX_EMBEDDED_PIXELS`], all pictures of a document over [`MAX_EMBEDDED_TOTAL`],
//!   or a raster whose size cannot be read, is left out; so is every picture of a document with more
//!   than [`MAX_ELEMENTS`] tags (a `<use>` that expands into itself is not caught by the tag count
//!   and is bounded by the engine's decode time limit);
//! - no font is loaded: the font database stays empty, so text is not drawn;
//! - the input is bounded before parsing ([`MAX_BYTES`]), as `usvg` documents no size limit, and
//!   the raster is bounded by [`RASTER_SIDE`] whatever size the document claims.
//!
//! The format is found by content: after a byte-order mark and white space, an `<svg` element or
//! an XML prologue or doctype followed by one within the first [`SNIFF`] bytes.

use std::sync::atomic::{AtomicU64, Ordering};

use resvg::tiny_skia;
use resvg::usvg::{ImageHrefDataResolverFn, ImageHrefResolver, Options, Tree};

use super::Pixels;

/// The long side the picture is drawn at, in pixels: the largest rendition.
pub const RASTER_SIDE: u32 = 1600;
/// The largest document parsed.
const MAX_BYTES: usize = 16 << 20;
/// How far into the file the root element is looked for.
const SNIFF: usize = 4096;
/// The most pixels one embedded raster may have: 16 MP, about 64 MiB of RGBA once decoded.
const MAX_EMBEDDED_PIXELS: u64 = 16_000_000;
/// The most pixels all the embedded rasters of one document may have together.
const MAX_EMBEDDED_TOTAL: u64 = 64_000_000;
/// The most tags a document may hold before it is parsed.
const MAX_ELEMENTS: usize = 200_000;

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

/// The default `data:` resolver behind the size limits above. A nested SVG document is resolved
/// through the same closure (`Tree::from_data_nested` forwards to it), so one budget covers it.
fn data_resolver() -> ImageHrefDataResolverFn<'static> {
    let default = ImageHrefResolver::default_data_resolver();
    let spent = AtomicU64::new(0);
    Box::new(move |mime, data, options| {
        let raster = matches!(
            mime,
            "image/jpg" | "image/jpeg" | "image/png" | "image/gif" | "image/webp"
        );
        let drawn = match imagesize::blob_size(&data) {
            Ok(size) => within_budget(&spent, size.width as u64 * size.height as u64),
            // not a raster the header reader knows: only a document may follow, never a raster
            Err(_) => !raster && (mime == "image/svg+xml" || is_svg(&data)),
        };
        if drawn {
            default(mime, data, options)
        } else {
            None
        }
    })
}

/// Take `pixels` from the document's budget; false (and nothing taken) when the picture or the
/// total is over its limit.
fn within_budget(spent: &AtomicU64, pixels: u64) -> bool {
    pixels <= MAX_EMBEDDED_PIXELS
        && spent
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |sum| {
                sum.checked_add(pixels).filter(|t| *t <= MAX_EMBEDDED_TOTAL)
            })
            .is_ok()
}

fn options() -> Options<'static> {
    Options {
        image_href_resolver: ImageHrefResolver {
            resolve_data: data_resolver(),
            resolve_string: Box::new(|_, _| None),
        },
        ..Options::default()
    }
}

fn parse(data: &[u8]) -> Result<Tree, String> {
    if data.len() > MAX_BYTES {
        return Err(format!("SVG over {MAX_BYTES} bytes"));
    }
    if memchr::memchr_iter(b'<', data).count() > MAX_ELEMENTS {
        return Err(format!("SVG with more than {MAX_ELEMENTS} tags"));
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

/// The decode path's peak beyond the RGB frame: the premultiplied RGBA pixmap, 4 bytes per pixel,
/// and the renderer's own state (measured under 0.3 B/px beyond it).
pub fn peak(source: (u32, u32)) -> u64 {
    super::need::pixels(source, 5)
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

    /// The 8-byte signature and an IHDR that claims `side` by `side`, no pixels behind it.
    fn png_header(side: u32) -> Vec<u8> {
        let mut v = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
        v.extend_from_slice(&side.to_be_bytes());
        v.extend_from_slice(&side.to_be_bytes());
        v.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        v
    }

    fn resolves(resolve: &ImageHrefDataResolverFn<'_>, mime: &str, data: Vec<u8>) -> bool {
        resolve(mime, std::sync::Arc::new(data), &Options::default()).is_some()
    }

    #[test]
    fn an_embedded_raster_over_the_pixel_limit_is_not_handed_to_the_decoder() {
        let resolve = data_resolver();
        assert!(!resolves(&resolve, "image/png", png_header(20_000)));
        assert!(!resolves(&resolve, "text/plain", png_header(20_000)));
        assert!(resolves(&resolve, "image/png", png_header(3_000)));
    }

    #[test]
    fn the_embedded_rasters_of_one_document_share_a_budget() {
        let resolve = data_resolver();
        let each = png_header(3_000);
        let taken = (0..10)
            .filter(|_| resolves(&resolve, "image/png", each.clone()))
            .count();
        assert_eq!(taken as u64, MAX_EMBEDDED_TOTAL / 9_000_000);
    }

    #[test]
    fn a_raster_whose_size_cannot_be_read_is_left_out() {
        let resolve = data_resolver();
        assert!(!resolves(&resolve, "image/png", b"\x89PNG junk".to_vec()));
        assert!(resolves(&resolve, "image/svg+xml", WIDE.to_vec()));
    }

    #[test]
    fn a_document_with_too_many_tags_is_refused_before_parsing() {
        let many = "<g/>".repeat(MAX_ELEMENTS);
        let doc = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"4\">{many}</svg>"
        );
        assert!(probe(doc.as_bytes()).unwrap_err().contains("tags"));
    }
}
