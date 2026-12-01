//! The render document (`print_render/1`, `INTERFACE.md` section 7): the serde types, the limits and every
//! refusal that needs no file. A document that passes [`RenderDocument::from_json`] holds nothing the PDF stage
//! has to refuse for its shape; the files it names are checked when they are opened.

use std::io;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::report::{ErrorCode, PrintError};

/// The only version of the document this program reads.
pub const VERSION: u32 = 1;
/// Most pages in one document.
pub const MAX_PAGES: usize = 1_000;
/// Most image items in one document.
pub const MAX_IMAGES: usize = 4_000;
/// Most image bytes in one document: the files krilla holds until it writes the file (RN12 measured about
/// three times this in memory).
pub const MAX_IMAGE_BYTES: u64 = 1 << 30;
/// Most characters in one text item.
pub const MAX_TEXT_CHARS: usize = 2_000;

/// A whole document: pages in millimetres, written by L-PX from the stored layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderDocument {
    /// Document version, 1.
    pub version: u32,
    /// `pdf_x4` or `pdf_plain`.
    pub standard: String,
    /// `fogra39` for `pdf_x4`, null for `pdf_plain`.
    pub output_intent: Option<String>,
    /// The document title (Info `Title`, XMP `dc:title`).
    pub title: String,
    /// The public id of the print document as a hyphenated UUID: the PDF's `DocumentID`, so a re-export after
    /// an edit keeps it while the `InstanceID` changes. Without it the id is derived from the document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_id: Option<String>,
    /// Creation time, `YYYY-MM-DDTHH:MM:SSZ`.
    pub created: String,
    /// The pages, in order.
    pub pages: Vec<Page>,
}

/// One page. Boxes are `[x0, y0, x1, y1]` from the top-left of the media box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Page {
    /// Width and height of the media box.
    pub media_mm: [f64; 2],
    /// The `TrimBox`.
    pub trim_mm: [f64; 4],
    /// The `BleedBox`; equal to `trim_mm` when the profile has no bleed.
    pub bleed_mm: [f64; 4],
    /// What the page draws, in drawing order.
    pub items: Vec<Item>,
}

/// One thing on a page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Item {
    /// An opaque rectangle.
    Shape(Shape),
    /// A crop JPEG filling a box.
    Image(ImageItem),
    /// A text in a box.
    Text(TextItem),
}

/// A rectangle with an opaque fill and an optional stroke.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    /// The rectangle.
    pub box_mm: [f64; 4],
    /// Fill colour, `#rrggbb`.
    pub fill: String,
    /// Stroke colour, `#rrggbb`, or null for none.
    pub stroke: Option<String>,
    /// Stroke width in points; 0 with no stroke.
    pub stroke_pt: f64,
}

/// A crop file placed to fill a box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageItem {
    /// File name inside the input folder.
    pub file: String,
    /// The box the image fills.
    pub box_mm: [f64; 4],
}

/// A text in a box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextItem {
    /// The text; `\n` starts a new line.
    pub text: String,
    /// The box the text must stay inside.
    pub box_mm: [f64; 4],
    /// `sans`, `sans_bold` or `serif`.
    pub font: String,
    /// The size to start at.
    pub size_pt: f64,
    /// The smallest size before the text is cut.
    pub min_size_pt: f64,
    /// `left`, `centre` or `right`.
    pub align: String,
    /// Colour, `#rrggbb`.
    pub colour: String,
}

/// Which PDF standard the file is written to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standard {
    /// PDF/X-4 identified: output intent, XMP and Info keys.
    PdfX4,
    /// A plain PDF 1.6 with ICC-based colour and no output intent.
    PdfPlain,
}

/// A font the program ships.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Font {
    /// Noto Sans Regular.
    Sans,
    /// Noto Sans Bold.
    SansBold,
    /// Noto Serif Regular.
    Serif,
}

/// Horizontal placement of a line inside its box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    /// Flush with the left edge.
    Left,
    /// Centred.
    Centre,
    /// Flush with the right edge.
    Right,
}

/// An opaque sRGB colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgb {
    /// Red.
    pub r: u8,
    /// Green.
    pub g: u8,
    /// Blue.
    pub b: u8,
}

/// A creation time to the second, in UTC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timestamp {
    /// Year, 1970 to 9999.
    pub year: u16,
    /// Month, 1 to 12.
    pub month: u8,
    /// Day of the month.
    pub day: u8,
    /// Hour, 0 to 23.
    pub hour: u8,
    /// Minute, 0 to 59.
    pub minute: u8,
    /// Second, 0 to 59.
    pub second: u8,
}

impl Standard {
    /// Reads `standard` together with `output_intent`.
    ///
    /// # Errors
    /// `unknown_standard` for a name that is not `pdf_x4` or `pdf_plain`, for `pdf_x4` without the `fogra39`
    /// output intent and for `pdf_plain` with one.
    pub fn parse(standard: &str, output_intent: Option<&str>) -> Result<Self, PrintError> {
        match (standard, output_intent) {
            ("pdf_x4", Some("fogra39")) => Ok(Self::PdfX4),
            ("pdf_plain", None) => Ok(Self::PdfPlain),
            ("pdf_x4" | "pdf_plain", _) => Err(PrintError::new(
                ErrorCode::UnknownStandard,
                format!("output_intent {output_intent:?} does not go with standard {standard:?}"),
            )),
            _ => Err(PrintError::new(
                ErrorCode::UnknownStandard,
                format!("standard {standard:?} is not pdf_x4 or pdf_plain"),
            )),
        }
    }
}

impl Font {
    /// Reads a font name.
    ///
    /// # Errors
    /// `unknown_font` for any name but `sans`, `sans_bold` and `serif`.
    pub fn parse(name: &str) -> Result<Self, PrintError> {
        match name {
            "sans" => Ok(Self::Sans),
            "sans_bold" => Ok(Self::SansBold),
            "serif" => Ok(Self::Serif),
            _ => Err(PrintError::new(
                ErrorCode::UnknownFont,
                format!("font {name:?} is not sans, sans_bold or serif"),
            )),
        }
    }
}

impl Align {
    /// Reads an alignment name.
    ///
    /// # Errors
    /// `bad_align` for any name but `left`, `centre` and `right`.
    pub fn parse(name: &str) -> Result<Self, PrintError> {
        match name {
            "left" => Ok(Self::Left),
            "centre" => Ok(Self::Centre),
            "right" => Ok(Self::Right),
            _ => Err(PrintError::new(
                ErrorCode::BadAlign,
                format!("align {name:?} is not left, centre or right"),
            )),
        }
    }
}

impl Rgb {
    /// Reads `#rrggbb`; a colour with an alpha part or a name is refused because a print page has no
    /// transparency.
    ///
    /// # Errors
    /// `bad_colour` for anything but a `#` and six hex digits.
    pub fn parse(text: &str) -> Result<Self, PrintError> {
        let bad = || {
            PrintError::new(
                ErrorCode::BadColour,
                format!("colour {text:?} is not #rrggbb"),
            )
        };
        let hex = text
            .strip_prefix('#')
            .filter(|h| h.len() == 6 && h.is_ascii())
            .ok_or_else(bad)?;
        let channel = |at: usize| u8::from_str_radix(&hex[at..at + 2], 16).map_err(|_| bad());
        Ok(Self {
            r: channel(0)?,
            g: channel(2)?,
            b: channel(4)?,
        })
    }
}

impl Timestamp {
    /// Reads `YYYY-MM-DDTHH:MM:SSZ`.
    ///
    /// # Errors
    /// `bad_timestamp` for any other shape or a date that does not exist.
    pub fn parse(text: &str) -> Result<Self, PrintError> {
        let bad = || {
            PrintError::new(
                ErrorCode::BadTimestamp,
                format!("created {text:?} is not YYYY-MM-DDTHH:MM:SSZ"),
            )
        };
        let bytes = text.as_bytes();
        let shape = b"dddd-dd-ddTdd:dd:ddZ";
        let shaped = bytes.len() == shape.len()
            && bytes.iter().zip(shape).all(|(c, s)| {
                if *s == b'd' {
                    c.is_ascii_digit()
                } else {
                    c == s
                }
            });
        if !shaped {
            return Err(bad());
        }
        let number = |from: usize, to: usize| text[from..to].parse::<u16>().map_err(|_| bad());
        let narrow = |value: u16| u8::try_from(value).map_err(|_| bad());
        let stamp = Self {
            year: number(0, 4)?,
            month: narrow(number(5, 7)?)?,
            day: narrow(number(8, 10)?)?,
            hour: narrow(number(11, 13)?)?,
            minute: narrow(number(14, 16)?)?,
            second: narrow(number(17, 19)?)?,
        };
        let real = stamp.year >= 1970
            && (1..=12).contains(&stamp.month)
            && (1..=days_in_month(stamp.year, stamp.month)).contains(&stamp.day)
            && stamp.hour < 24
            && stamp.minute < 60
            && stamp.second < 60;
        if real { Ok(stamp) } else { Err(bad()) }
    }
}

fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Refuses a file name that leaves the input folder: an empty name, an absolute path, a `..` part or a
/// drive prefix.
///
/// # Errors
/// `bad_path` naming the file.
pub fn check_file_name(file: &str) -> Result<(), PrintError> {
    let plain = !file.is_empty()
        && !file.contains('\0')
        && Path::new(file)
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    if plain {
        Ok(())
    } else {
        Err(PrintError::new(
            ErrorCode::BadPath,
            "a file name must be a relative path inside the input folder",
        )
        .file(file))
    }
}

/// The real path of `file` inside `root` (a canonical folder): it must exist and stay inside `root` after symbolic
/// links are followed.
///
/// # Errors
/// `image_missing` when the file does not exist, `io` when it cannot be opened, `bad_path` when it resolves outside
/// `root`.
pub fn resolve_inside(root: &Path, file: &str) -> Result<PathBuf, PrintError> {
    let path = root.join(file).canonicalize().map_err(|err| {
        let code = if err.kind() == io::ErrorKind::NotFound {
            ErrorCode::ImageMissing
        } else {
            ErrorCode::Io
        };
        PrintError::new(code, format!("cannot open the file: {err}")).file(file)
    })?;
    if path.starts_with(root) {
        Ok(path)
    } else {
        Err(PrintError::new(
            ErrorCode::BadPath,
            "the file resolves outside the input folder",
        )
        .file(file))
    }
}

impl RenderDocument {
    /// Reads and checks a document.
    ///
    /// # Errors
    /// `bad_document` when the bytes are not a document of this shape (an unknown key included), then the
    /// refusals of [`RenderDocument::validate`].
    pub fn from_json(bytes: &[u8]) -> Result<Self, PrintError> {
        let document: Self = serde_json::from_slice(bytes).map_err(|err| {
            PrintError::new(
                ErrorCode::BadDocument,
                format!("the render document is not valid: {err}"),
            )
        })?;
        document.validate()?;
        Ok(document)
    }

    /// The `document_id` as a UUID, `None` when the document has none.
    ///
    /// # Errors
    /// `bad_document` when it is not a hyphenated UUID.
    pub fn document_uuid(&self) -> Result<Option<Uuid>, PrintError> {
        let Some(id) = &self.document_id else {
            return Ok(None);
        };
        let parsed = (id.len() == 36).then(|| Uuid::parse_str(id).ok()).flatten();
        parsed.map(Some).ok_or_else(|| {
            PrintError::new(
                ErrorCode::BadDocument,
                "document_id is not a hyphenated UUID",
            )
        })
    }

    /// The standard of the document.
    ///
    /// # Errors
    /// See [`Standard::parse`].
    pub fn standard(&self) -> Result<Standard, PrintError> {
        Standard::parse(&self.standard, self.output_intent.as_deref())
    }

    /// Every refusal that needs no file: version, limits, names, colours, boxes and paths.
    ///
    /// # Errors
    /// The first refusal found, naming its page and item.
    pub fn validate(&self) -> Result<(), PrintError> {
        if self.version != VERSION {
            return Err(PrintError::new(
                ErrorCode::UnsupportedVersion,
                format!("version {} is not {VERSION}", self.version),
            ));
        }
        self.standard()?;
        self.document_uuid()?;
        if self.title.trim().is_empty() {
            return Err(PrintError::new(
                ErrorCode::BadDocument,
                "the title is empty",
            ));
        }
        Timestamp::parse(&self.created)?;
        if self.pages.is_empty() || self.pages.len() > MAX_PAGES {
            return Err(PrintError::new(
                ErrorCode::LimitPages,
                format!(
                    "{} pages; a document has 1 to {MAX_PAGES}",
                    self.pages.len()
                ),
            ));
        }
        let mut images = 0;
        for (index, page) in self.pages.iter().enumerate() {
            images += validate_page(page, index + 1)?;
            if images > MAX_IMAGES {
                return Err(PrintError::new(
                    ErrorCode::LimitImages,
                    format!("more than {MAX_IMAGES} images"),
                )
                .on_page(index + 1));
            }
        }
        Ok(())
    }
}

/// Larger than any press sheet and inside the 14,400 pt the PDF reference gives as the page limit.
const MAX_MEDIA_MM: f64 = 5_000.0;
const MAX_SIZE_PT: f64 = 1_000.0;
/// How far a box may stick out of the one around it before it counts as outside (rounding of millimetres).
const NEST_TOLERANCE_MM: f64 = 1e-6;

/// Checks one page and returns how many images it holds.
fn validate_page(page: &Page, number: usize) -> Result<usize, PrintError> {
    let geometry =
        |message: String| PrintError::new(ErrorCode::BadGeometry, message).on_page(number);
    let [width, height] = page.media_mm;
    if ![width, height]
        .iter()
        .all(|side| side.is_finite() && *side > 0.0 && *side <= MAX_MEDIA_MM)
    {
        return Err(geometry(format!(
            "media {width} x {height} mm is not between 0 and {MAX_MEDIA_MM} mm"
        )));
    }
    for (name, boxed) in [("trim", &page.trim_mm), ("bleed", &page.bleed_mm)] {
        if !is_box(boxed) {
            return Err(geometry(format!(
                "{name} box {boxed:?} is not [x0, y0, x1, y1] with x0 < x1 and y0 < y1"
            )));
        }
    }
    if !contains(&[0.0, 0.0, width, height], &page.bleed_mm)
        || !contains(&page.bleed_mm, &page.trim_mm)
    {
        return Err(geometry(
            "the trim box must lie inside the bleed box and the bleed box inside the media box"
                .into(),
        ));
    }
    let mut images = 0;
    for (index, item) in page.items.iter().enumerate() {
        validate_item(item).map_err(|err| err.at(number, index))?;
        if matches!(item, Item::Image(_)) {
            images += 1;
        }
    }
    Ok(images)
}

fn is_box(boxed: &[f64; 4]) -> bool {
    boxed.iter().all(|v| v.is_finite()) && boxed[0] < boxed[2] && boxed[1] < boxed[3]
}

fn contains(outer: &[f64; 4], inner: &[f64; 4]) -> bool {
    inner[0] >= outer[0] - NEST_TOLERANCE_MM
        && inner[1] >= outer[1] - NEST_TOLERANCE_MM
        && inner[2] <= outer[2] + NEST_TOLERANCE_MM
        && inner[3] <= outer[3] + NEST_TOLERANCE_MM
}

fn item_box(boxed: &[f64; 4]) -> Result<(), PrintError> {
    if is_box(boxed) {
        Ok(())
    } else {
        Err(PrintError::new(
            ErrorCode::BadGeometry,
            format!("box {boxed:?} is not [x0, y0, x1, y1] with x0 < x1 and y0 < y1"),
        ))
    }
}

/// The page and item of an error are added by the caller.
fn validate_item(item: &Item) -> Result<(), PrintError> {
    match item {
        Item::Shape(shape) => {
            item_box(&shape.box_mm)?;
            Rgb::parse(&shape.fill)?;
            if let Some(stroke) = &shape.stroke {
                Rgb::parse(stroke)?;
            }
            let width_ok = shape.stroke_pt.is_finite()
                && shape.stroke_pt >= 0.0
                && (shape.stroke.is_none() || shape.stroke_pt > 0.0);
            if width_ok {
                Ok(())
            } else {
                Err(PrintError::new(
                    ErrorCode::BadGeometry,
                    "stroke_pt must be 0 or more, and above 0 when there is a stroke",
                ))
            }
        }
        Item::Image(image) => {
            item_box(&image.box_mm)?;
            check_file_name(&image.file)
        }
        Item::Text(text) => validate_text(text),
    }
}

fn validate_text(text: &TextItem) -> Result<(), PrintError> {
    item_box(&text.box_mm)?;
    Font::parse(&text.font)?;
    Align::parse(&text.align)?;
    Rgb::parse(&text.colour)?;
    let chars = text.text.chars().count();
    if chars > MAX_TEXT_CHARS {
        return Err(PrintError::new(
            ErrorCode::LimitTextChars,
            format!("a text of {chars} characters; the limit is {MAX_TEXT_CHARS}"),
        ));
    }
    let sizes_ok = text.size_pt.is_finite()
        && text.size_pt > 0.0
        && text.size_pt <= MAX_SIZE_PT
        && text.min_size_pt.is_finite()
        && text.min_size_pt > 0.0
        && text.min_size_pt <= text.size_pt;
    if sizes_ok {
        Ok(())
    } else {
        Err(PrintError::new(
            ErrorCode::BadGeometry,
            format!(
                "sizes {} and {} pt: 0 < min_size_pt <= size_pt <= {MAX_SIZE_PT}",
                text.size_pt, text.min_size_pt
            ),
        ))
    }
}
