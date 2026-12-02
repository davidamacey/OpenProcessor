//! `op-print pdf`: a render document and a folder of crop JPEGs become one PDF.
//!
//! Order of work: the document's own refusals (already done by [`RenderDocument::from_json`]), then every check
//! that needs only file names and sizes (the image budget, the fonts, the output profile), then krilla's pages, then
//! for `pdf_x4` the lopdf identification. The output file is written last and atomically, so a refused document
//! leaves no file.

mod images;
mod pages;
pub mod pdfx;
pub mod text;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use uuid::Uuid;

use self::images::ImageStore;
use self::pages::Resources;
use self::text::FontFiles;
use crate::document::{RenderDocument, Standard, Timestamp};
use crate::report::{ErrorCode, PdfReport, PrintError};

/// The three folders a run reads.
#[derive(Debug, Clone)]
pub struct Inputs {
    /// The crop JPEGs the document names.
    pub input_dir: PathBuf,
    /// The three Noto font files.
    pub fonts_dir: PathBuf,
    /// The output-intent profile (`pdf_x4` only).
    pub profiles_dir: PathBuf,
}

/// A finished PDF in memory with its report.
pub struct Written {
    /// The file.
    pub bytes: Vec<u8>,
    /// What went into it.
    pub report: PdfReport,
}

impl std::fmt::Debug for Written {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("Written")
            .field("bytes", &self.bytes.len())
            .field("report", &self.report)
            .finish()
    }
}

/// Writes the document to bytes.
///
/// # Errors
/// Any refusal or failure; see [`ErrorCode`].
pub fn write_pdf(doc: &RenderDocument, inputs: &Inputs) -> Result<Written, PrintError> {
    let standard = doc.standard()?;
    let created = Timestamp::parse(&doc.created)?;
    let mut store = ImageStore::open(&inputs.input_dir)?;
    store.check_budget(doc)?;
    let font_files = FontFiles::load(&inputs.fonts_dir)?;
    let profile = match standard {
        Standard::PdfX4 => Some(read_profile(&inputs.profiles_dir)?),
        Standard::PdfPlain => None,
    };
    let typefaces = font_files.typefaces()?;

    let (document_id, document_hash) = document_identity(doc)?;
    let mut resources = Resources {
        images: &mut store,
        fonts: &typefaces,
    };
    let (raw, mut report) = pages::render(doc, created, &document_id, &mut resources)?;
    let bytes = match profile {
        Some(profile) => {
            let instance_id = uuid_of(&[&document_hash, &raw]);
            let identity = pdfx::Identity {
                title: &doc.title,
                created,
                document_id: &document_id,
                instance_id: &instance_id,
            };
            pdfx::identify(&raw, &identity, &profile)?
        }
        None => raw,
    };
    report.bytes = bytes.len() as u64;
    Ok(Written { bytes, report })
}

/// Writes the document to `output`, atomically: the file appears complete or not at all.
///
/// # Errors
/// Any refusal or failure; the output path is untouched when this returns an error.
pub fn write_file(
    doc: &RenderDocument,
    inputs: &Inputs,
    output: &Path,
) -> Result<PdfReport, PrintError> {
    let written = write_pdf(doc, inputs)?;
    let io = |err: std::io::Error| {
        PrintError::new(ErrorCode::Io, format!("cannot write the output: {err}"))
            .file(output.to_string_lossy())
    };
    let folder = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut part = tempfile::NamedTempFile::new_in(folder).map_err(io)?;
    part.write_all(&written.bytes).map_err(io)?;
    part.persist(output).map_err(|err| io(err.error))?;
    Ok(written.report)
}

fn read_profile(dir: &Path) -> Result<Vec<u8>, PrintError> {
    let bytes = fs::read(dir.join(pdfx::PROFILE_FILE)).map_err(|err| {
        PrintError::new(
            ErrorCode::ProfileMissing,
            format!("cannot read the output profile: {err}"),
        )
        .file(pdfx::PROFILE_FILE)
    })?;
    pdfx::check_profile(&bytes)?;
    Ok(bytes)
}

/// A UUID URN made from a SHA-256 of the parts (RFC 9562 version 8, the custom-bytes version).
fn uuid_of(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut bytes = [0_u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    format!("uuid:{}", Uuid::new_v8(bytes).hyphenated())
}

/// `xmpMM:DocumentID` (the document's own `document_id`, else derived from the document), plus the document's hash that the instance id builds on. The
/// same document always has the same id; the instance id also depends on the bytes krilla wrote.
fn document_identity(doc: &RenderDocument) -> Result<(String, Vec<u8>), PrintError> {
    let json = serde_json::to_vec(doc).map_err(|err| {
        PrintError::new(
            ErrorCode::PdfFailed,
            format!("cannot hash the document: {err}"),
        )
    })?;
    let document_id = match doc.document_uuid()? {
        Some(id) => format!("uuid:{}", id.hyphenated()),
        None => uuid_of(&[&json]),
    };
    Ok((document_id, Sha256::digest(&json).to_vec()))
}
