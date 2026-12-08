//! The two things `op-print` prints on stdout: one JSON report when it wrote a PDF, one JSON error when it
//! refused or failed (`INTERFACE.md` section 7). Page numbers are 1-based; an item number is the 0-based
//! index of the item in its page's `items` list, so the caller finds the text or image it wrote.

use std::fmt;

use serde::Serialize;

/// What one written PDF holds: counts, each placed image with its resolution, and every text the program had
/// to change.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PdfReport {
    /// Pages written.
    pub pages: usize,
    /// Size of the file in bytes.
    pub bytes: u64,
    /// Every placed image, in drawing order.
    pub images: Vec<ImageReport>,
    /// Texts set smaller than asked so that they fit their box.
    pub texts_shrunk: Vec<TextShrunk>,
    /// Texts that still did not fit at `min_size_pt` and were cut with an ellipsis.
    pub texts_cut: Vec<TextCut>,
    /// Texts holding characters the font has no glyph for; those characters are left out of the page.
    pub texts_unprintable: Vec<TextUnprintable>,
}

/// One placed image: its file, the size it was placed at and the resolution that gives.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ImageReport {
    /// Page of the image.
    pub page: usize,
    /// Index of the image in the page's `items`.
    pub item: usize,
    /// The crop file, as the document names it.
    pub file: String,
    /// Width of the box the image fills, in millimetres.
    pub width_mm: f64,
    /// Height of the box the image fills, in millimetres.
    pub height_mm: f64,
    /// Width of the file in pixels.
    pub pixel_width: u32,
    /// Height of the file in pixels.
    pub pixel_height: u32,
    /// Pixels per inch along the long side of the box (what the print shops quote).
    pub ppi: f64,
}

/// A text set smaller than its asked size.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TextShrunk {
    /// Page of the text.
    pub page: usize,
    /// Index of the text in the page's `items`.
    pub item: usize,
    /// The size the document asked for.
    pub from_pt: f64,
    /// The size the text was set at.
    pub to_pt: f64,
}

/// A text cut at `min_size_pt` with an ellipsis.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TextCut {
    /// Page of the text.
    pub page: usize,
    /// Index of the text in the page's `items`.
    pub item: usize,
    /// The size the text was set at.
    pub size_pt: f64,
    /// Characters of the text that were kept before the ellipsis.
    pub kept_chars: usize,
    /// Characters of the text.
    pub total_chars: usize,
}

/// A text with characters the font cannot draw.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TextUnprintable {
    /// Page of the text.
    pub page: usize,
    /// Index of the text in the page's `items`.
    pub item: usize,
    /// The characters without a glyph, each once, in the order they first appear.
    pub characters: String,
}

impl PdfReport {
    /// The report as the one JSON line `op-print pdf` prints.
    ///
    /// # Errors
    /// Returns the serialiser's error; the report holds only strings and numbers, so it does not occur.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

/// Why `op-print` refused or failed. The name never changes once published: the Python client maps each to a
/// served sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    /// A command line the program cannot read: a missing option, an unknown command or option.
    BadArguments,
    /// The render document is not JSON of the `print_render/1` shape, or its title is empty.
    BadDocument,
    /// `version` is not 1.
    UnsupportedVersion,
    /// `standard` is neither `pdf_x4` nor `pdf_plain`, or `output_intent` does not go with it.
    UnknownStandard,
    /// A font name other than `sans`, `sans_bold` or `serif`.
    UnknownFont,
    /// An `align` other than `left`, `centre` or `right`.
    BadAlign,
    /// A colour that is not `#rrggbb`.
    BadColour,
    /// A box, size or page geometry that is not finite, not positive or not nested.
    BadGeometry,
    /// `created` is not `YYYY-MM-DDTHH:MM:SSZ` or names a date that does not exist.
    BadTimestamp,
    /// More pages than the limit.
    LimitPages,
    /// More images than the limit.
    LimitImages,
    /// More image bytes than the limit.
    LimitImageBytes,
    /// A text longer than the limit.
    LimitTextChars,
    /// A file name with `..`, an absolute path, or one that resolves outside the input folder.
    BadPath,
    /// An image file that does not exist or cannot be read.
    ImageMissing,
    /// An image file that is not a JPEG krilla reads.
    ImageInvalid,
    /// An image whose pixel aspect differs from its box by more than 0.5 percent.
    ImageAspect,
    /// A font file missing from the fonts folder.
    FontMissing,
    /// A font file that is not a font.
    FontInvalid,
    /// The output-intent profile missing from the profiles folder or not an ICC profile.
    ProfileMissing,
    /// krilla or lopdf failed to write the file.
    PdfFailed,
    /// The output file could not be written.
    Io,
}

impl ErrorCode {
    /// The code as it appears in the JSON error.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BadArguments => "bad_arguments",
            Self::BadDocument => "bad_document",
            Self::UnsupportedVersion => "unsupported_version",
            Self::UnknownStandard => "unknown_standard",
            Self::UnknownFont => "unknown_font",
            Self::BadAlign => "bad_align",
            Self::BadColour => "bad_colour",
            Self::BadGeometry => "bad_geometry",
            Self::BadTimestamp => "bad_timestamp",
            Self::LimitPages => "limit_pages",
            Self::LimitImages => "limit_images",
            Self::LimitImageBytes => "limit_image_bytes",
            Self::LimitTextChars => "limit_text_chars",
            Self::BadPath => "bad_path",
            Self::ImageMissing => "image_missing",
            Self::ImageInvalid => "image_invalid",
            Self::ImageAspect => "image_aspect",
            Self::FontMissing => "font_missing",
            Self::FontInvalid => "font_invalid",
            Self::ProfileMissing => "profile_missing",
            Self::PdfFailed => "pdf_failed",
            Self::Io => "io",
        }
    }
}

/// One refusal or failure: a code, a sentence for the log, and the item it names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PrintError {
    #[serde(serialize_with = "serialize_code")]
    code: ErrorCode,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    page: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    item: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file: Option<String>,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde `serialize_with` calls the function with a reference"
)]
fn serialize_code<S: serde::Serializer>(code: &ErrorCode, out: S) -> Result<S::Ok, S::Error> {
    out.serialize_str(code.as_str())
}

impl PrintError {
    /// A refusal that names no item (a document-wide limit, a missing font file).
    #[must_use]
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            page: None,
            item: None,
            file: None,
        }
    }

    /// Names the page (1-based) and the item (index in the page's `items`) the refusal is about.
    #[must_use]
    pub fn at(mut self, page: usize, item: usize) -> Self {
        self.page = Some(page);
        self.item = Some(item);
        self
    }

    /// Names a page only (a page's boxes).
    #[must_use]
    pub fn on_page(mut self, page: usize) -> Self {
        self.page = Some(page);
        self
    }

    /// Names the file the refusal is about.
    #[must_use]
    pub fn file(mut self, file: impl Into<String>) -> Self {
        self.file = Some(file.into());
        self
    }

    /// The code of the refusal.
    #[must_use]
    pub fn code(&self) -> ErrorCode {
        self.code
    }

    /// The page the refusal names, 1-based.
    #[must_use]
    pub fn page(&self) -> Option<usize> {
        self.page
    }

    /// The item the refusal names, 0-based in its page.
    #[must_use]
    pub fn item(&self) -> Option<usize> {
        self.item
    }

    /// The file the refusal names.
    #[must_use]
    pub fn file_name(&self) -> Option<&str> {
        self.file.as_deref()
    }

    /// The error as the one JSON line `op-print` prints before it exits non-zero: `{"error": {...}}`.
    #[must_use]
    pub fn to_json(&self) -> String {
        #[derive(Serialize)]
        struct Wrapper<'a> {
            error: &'a PrintError,
        }
        // A struct of strings and numbers always serialises; the fallback keeps the contract of one JSON line.
        serde_json::to_string(&Wrapper { error: self }).unwrap_or_else(|_| {
            format!(
                r#"{{"error":{{"code":"{}","message":"unprintable error"}}}}"#,
                self.code.as_str()
            )
        })
    }
}

impl fmt::Display for PrintError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}: {}", self.code.as_str(), self.message)?;
        if let (Some(page), Some(item)) = (self.page, self.item) {
            write!(out, " (page {page}, item {item})")?;
        } else if let Some(page) = self.page {
            write!(out, " (page {page})")?;
        }
        if let Some(file) = &self.file {
            write!(out, " ({file})")?;
        }
        Ok(())
    }
}

impl std::error::Error for PrintError {}
