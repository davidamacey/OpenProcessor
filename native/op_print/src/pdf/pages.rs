//! krilla pages: the boxes, opaque shapes, crop JPEGs and text of each page of the document.
//!
//! Coordinates are the document's: millimetres from the top-left of the media box, which is krilla's own
//! orientation (it writes the PDF's bottom-left boxes). Every fill is set explicitly: krilla's default fill is a
//! grey ICC colour and `no_device_cs` forbids the device ones.

use krilla::color::rgb;
use krilla::configure::{ConfigurationBuilder, PdfVersion};
use krilla::geom::{PathBuilder, Point, Rect, Size, Transform};
use krilla::metadata::{DateTime, Metadata};
use krilla::num::NormalizedF32;
use krilla::page::PageSettings;
use krilla::paint::{Fill, FillRule, Stroke};
use krilla::surface::Surface;
use krilla::text::TextDirection;
use krilla::{Document, SerializeSettings};

use super::images::ImageStore;
use super::text::{Typeface, Typefaces, fit};
use crate::document::{
    Align, Font, ImageItem, Item, Page, RenderDocument, Rgb, Shape, TextItem, Timestamp,
};
use crate::report::{
    ErrorCode, ImageReport, PdfReport, PrintError, TextCut, TextShrunk, TextUnprintable,
};

const PT_PER_MM: f64 = 72.0 / 25.4;
const MM_PER_INCH: f64 = 25.4;

/// Who wrote the file, for Info `Creator` and `Producer` and the XMP packet.
pub const CREATOR: &str = "OpenProcessor";

/// The producer string: the program and its version.
#[must_use]
pub fn producer() -> String {
    format!("op-print {}", env!("CARGO_PKG_VERSION"))
}

fn points(mm: f64) -> f32 {
    (mm * PT_PER_MM) as f32
}

fn rect(boxed: &[f64; 4]) -> Result<Rect, PrintError> {
    Rect::from_ltrb(
        points(boxed[0]),
        points(boxed[1]),
        points(boxed[2]),
        points(boxed[3]),
    )
    .ok_or_else(|| {
        PrintError::new(
            ErrorCode::BadGeometry,
            format!("box {boxed:?} is not a rectangle"),
        )
    })
}

fn fill(colour: &str) -> Result<Fill, PrintError> {
    let Rgb { r, g, b } = Rgb::parse(colour)?;
    Ok(Fill {
        paint: rgb::Color::new(r, g, b).into(),
        opacity: NormalizedF32::ONE,
        rule: FillRule::default(),
    })
}

fn stroke(colour: &str, width_pt: f64) -> Result<Stroke, PrintError> {
    let Rgb { r, g, b } = Rgb::parse(colour)?;
    Ok(Stroke {
        paint: rgb::Color::new(r, g, b).into(),
        width: width_pt as f32,
        ..Stroke::default()
    })
}

fn krilla_date(stamp: Timestamp) -> DateTime {
    DateTime::new(stamp.year)
        .month(stamp.month)
        .day(stamp.day)
        .hour(stamp.hour)
        .minute(stamp.minute)
        .second(stamp.second)
        .utc_offset_hour(0)
}

/// What the page loop reads and fills.
pub struct Resources<'a, 'f> {
    /// The crop JPEGs.
    pub images: &'a mut ImageStore,
    /// The three fonts.
    pub fonts: &'a Typefaces<'f>,
}

/// Writes the pages with krilla and returns the PDF bytes (no output intent, no XMP yet) and the report.
///
/// `document_id` is krilla's stable document id: it fixes the first half of the trailer `ID`.
///
/// # Errors
/// Any refusal of an item (image, geometry), or `pdf_failed` when krilla cannot write the file.
pub fn render(
    doc: &RenderDocument,
    created: Timestamp,
    document_id: &str,
    resources: &mut Resources<'_, '_>,
) -> Result<(Vec<u8>, PdfReport), PrintError> {
    let failed = |what: &str, err: &dyn std::fmt::Debug| {
        PrintError::new(ErrorCode::PdfFailed, format!("{what}: {err:?}"))
    };
    let configuration = ConfigurationBuilder::new()
        .with_version(PdfVersion::Pdf16)
        .finish()
        .map_err(|err| failed("krilla configuration", &err))?;
    let settings = SerializeSettings {
        no_device_cs: true,
        xmp_metadata: false,
        compress_content_streams: true,
        configuration,
        ..SerializeSettings::default()
    };
    let mut krilla_doc = Document::new_with(settings);
    krilla_doc.set_metadata(
        Metadata::new()
            .title(doc.title.clone())
            .creator(CREATOR.to_owned())
            .producer(producer())
            .document_id(document_id.to_owned())
            .creation_date(krilla_date(created)),
    );
    let mut report = PdfReport::default();
    for (index, page) in doc.pages.iter().enumerate() {
        draw_page(&mut krilla_doc, page, index + 1, resources, &mut report)?;
    }
    let bytes = krilla_doc
        .finish()
        .map_err(|err| failed("krilla could not write the file", &err))?;
    report.pages = doc.pages.len();
    Ok((bytes, report))
}

fn draw_page(
    krilla_doc: &mut Document,
    page: &Page,
    number: usize,
    resources: &mut Resources<'_, '_>,
    report: &mut PdfReport,
) -> Result<(), PrintError> {
    let size =
        Size::from_wh(points(page.media_mm[0]), points(page.media_mm[1])).ok_or_else(|| {
            PrintError::new(ErrorCode::BadGeometry, "the media box has no size").on_page(number)
        })?;
    let settings = PageSettings::new(size)
        .with_trim_box(Some(
            rect(&page.trim_mm).map_err(|err| err.on_page(number))?,
        ))
        .with_bleed_box(Some(
            rect(&page.bleed_mm).map_err(|err| err.on_page(number))?,
        ));
    let mut krilla_page = krilla_doc.start_page_with(settings);
    let mut surface = krilla_page.surface();
    for (index, item) in page.items.iter().enumerate() {
        draw_item(&mut surface, item, (number, index), resources, report).map_err(|err| {
            if err.page().is_some() {
                err
            } else {
                err.at(number, index)
            }
        })?;
    }
    surface.finish();
    krilla_page.finish();
    Ok(())
}

fn draw_item(
    surface: &mut Surface<'_>,
    item: &Item,
    at: (usize, usize),
    resources: &mut Resources<'_, '_>,
    report: &mut PdfReport,
) -> Result<(), PrintError> {
    match item {
        Item::Shape(shape) => draw_shape(surface, shape),
        Item::Image(image) => draw_image(surface, image, at, resources.images, report),
        Item::Text(text) => draw_text(surface, text, at, resources.fonts, report),
    }
}

fn draw_shape(surface: &mut Surface<'_>, shape: &Shape) -> Result<(), PrintError> {
    let mut path = PathBuilder::new();
    path.push_rect(rect(&shape.box_mm)?);
    let path = path
        .finish()
        .ok_or_else(|| PrintError::new(ErrorCode::BadGeometry, "the shape is not a rectangle"))?;
    surface.set_fill(Some(fill(&shape.fill)?));
    surface.set_stroke(
        shape
            .stroke
            .as_deref()
            .map(|colour| stroke(colour, shape.stroke_pt))
            .transpose()?,
    );
    surface.draw_path(&path);
    Ok(())
}

/// Pixels over placed inches on the long side of the box: the resolution the print shops quote.
fn long_side_ppi(pixels: (u32, u32), (width_mm, height_mm): (f64, f64)) -> f64 {
    if width_mm >= height_mm {
        f64::from(pixels.0) / (width_mm / MM_PER_INCH)
    } else {
        f64::from(pixels.1) / (height_mm / MM_PER_INCH)
    }
}

fn draw_image(
    surface: &mut Surface<'_>,
    item: &ImageItem,
    at: (usize, usize),
    store: &mut ImageStore,
    report: &mut PdfReport,
) -> Result<(), PrintError> {
    let placed = store.place(&item.file, &item.box_mm)?;
    let (width_mm, height_mm) = (
        item.box_mm[2] - item.box_mm[0],
        item.box_mm[3] - item.box_mm[1],
    );
    let size = Size::from_wh(points(width_mm), points(height_mm)).ok_or_else(|| {
        PrintError::new(ErrorCode::BadGeometry, "the image box has no size").file(&item.file)
    })?;
    surface.push_transform(&Transform::from_translate(
        points(item.box_mm[0]),
        points(item.box_mm[1]),
    ));
    surface.draw_image(placed.image, size);
    surface.pop();
    report.images.push(ImageReport {
        page: at.0,
        item: at.1,
        file: item.file.clone(),
        width_mm,
        height_mm,
        pixel_width: placed.pixels.0,
        pixel_height: placed.pixels.1,
        ppi: long_side_ppi(placed.pixels, (width_mm, height_mm)),
    });
    Ok(())
}

fn draw_text(
    surface: &mut Surface<'_>,
    item: &TextItem,
    at: (usize, usize),
    fonts: &Typefaces<'_>,
    report: &mut PdfReport,
) -> Result<(), PrintError> {
    let face = fonts.get(Font::parse(&item.font)?);
    let align = Align::parse(&item.align)?;
    let (printable, missing) = face.split_unprintable(&item.text);
    if !missing.is_empty() {
        report.texts_unprintable.push(TextUnprintable {
            page: at.0,
            item: at.1,
            characters: missing,
        });
    }
    let (left, top) = (points(item.box_mm[0]), points(item.box_mm[1]));
    let (width, height) = (
        points(item.box_mm[2] - item.box_mm[0]),
        points(item.box_mm[3] - item.box_mm[1]),
    );
    let (size, min) = (item.size_pt as f32, item.min_size_pt as f32);
    let laid = fit(face, &printable, width, height, size, min);
    if laid.size_pt < size {
        report.texts_shrunk.push(TextShrunk {
            page: at.0,
            item: at.1,
            from_pt: item.size_pt,
            to_pt: f64::from(laid.size_pt),
        });
    }
    if let Some((kept, total)) = laid.cut {
        report.texts_cut.push(TextCut {
            page: at.0,
            item: at.1,
            size_pt: f64::from(laid.size_pt),
            kept_chars: kept,
            total_chars: total,
        });
    }
    surface.set_fill(Some(fill(&item.colour)?));
    surface.set_stroke(None);
    draw_lines(
        surface,
        face,
        &laid.lines,
        laid.size_pt,
        align,
        (left, top, width),
    );
    Ok(())
}

fn draw_lines(
    surface: &mut Surface<'_>,
    face: &Typeface<'_>,
    lines: &[String],
    size_pt: f32,
    align: Align,
    (left, top, width): (f32, f32, f32),
) {
    for (index, line) in lines
        .iter()
        .enumerate()
        .filter(|(_, line)| !line.is_empty())
    {
        let slack = width - face.width_pt(line, size_pt);
        let x = match align {
            Align::Left => left,
            Align::Centre => left + slack / 2.0,
            Align::Right => left + slack,
        };
        let baseline =
            top + face.ascent_pt(size_pt) + index as f32 * super::text::LINE_PITCH_EM * size_pt;
        surface.draw_text(
            Point::from_xy(x, baseline),
            face.krilla.clone(),
            size_pt,
            line,
            false,
            TextDirection::Auto,
        );
    }
}
