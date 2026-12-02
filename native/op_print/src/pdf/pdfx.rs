//! The PDF/X-4 identification, added to krilla's bytes with lopdf: one XMP packet (xmp-writer), one output
//! intent with the embedded profile, and the two Info keys. Nothing else in the file changes: no page, content
//! stream, font or image object is touched (a test compares the page content streams before and after).
//!
//! No open-source tool certifies PDF/X-4; the file is "identified and checked by rule" (`INTERFACE.md` section 8).

use lopdf::{Dictionary, Document, Object, Stream, StringFormat};
use xmp_writer::{DateTime, RenditionClass, Timezone, XmpWriter};

use super::pages::{CREATOR, producer};
use crate::document::Timestamp;
use crate::report::{ErrorCode, PrintError};

/// `OutputConditionIdentifier` of Coated FOGRA39, the name the ICC registry gives it
/// (<https://registry.color.org/cmyk-registry/fogra39>).
const CONDITION_IDENTIFIER: &str = "FOGRA39";
const CONDITION: &str = "Coated FOGRA39 (ISO 12647-2:2004)";
const REGISTRY: &str = "http://www.color.org";
const PROFILE_INFO: &str = "FOGRA39L Coated";
/// The file in the profiles folder.
pub const PROFILE_FILE: &str = "FOGRA39L_coated.icc";

const PDFX_VERSION: &str = "PDF/X-4";
/// ICC header: profile class at byte 12, colour space at byte 16, `acsp` at byte 36 (ICC.1:2010 section 7.2).
const ICC_HEADER_LEN: usize = 128;

/// What the identification writes beyond krilla's own metadata.
pub struct Identity<'a> {
    /// The document title (equal to Info `Title`).
    pub title: &'a str,
    /// Creation and modification time (equal to Info `CreationDate` and `ModDate`).
    pub created: Timestamp,
    /// `xmpMM:DocumentID`.
    pub document_id: &'a str,
    /// `xmpMM:InstanceID`.
    pub instance_id: &'a str,
}

/// Checks that `bytes` is a CMYK output profile (`prtr`, `CMYK`, `acsp`).
///
/// # Errors
/// `profile_missing` when it is not.
pub fn check_profile(bytes: &[u8]) -> Result<(), PrintError> {
    let header_ok = bytes.len() >= ICC_HEADER_LEN
        && &bytes[12..16] == b"prtr"
        && &bytes[16..20] == b"CMYK"
        && &bytes[36..40] == b"acsp";
    if header_ok {
        Ok(())
    } else {
        Err(PrintError::new(
            ErrorCode::ProfileMissing,
            "the output profile is not a CMYK output (prtr) ICC profile",
        )
        .file(PROFILE_FILE))
    }
}

fn failed(what: &str, err: &dyn std::fmt::Display) -> PrintError {
    PrintError::new(ErrorCode::PdfFailed, format!("{what}: {err}"))
}

fn xmp_date(stamp: Timestamp) -> DateTime {
    DateTime {
        year: stamp.year,
        month: Some(stamp.month),
        day: Some(stamp.day),
        hour: Some(stamp.hour),
        minute: Some(stamp.minute),
        second: Some(stamp.second),
        timezone: Some(Timezone::Utc),
    }
}

/// The XMP packet of a PDF/X-4 file: every key `INTERFACE.md` section 8 rule 2 lists.
fn packet(identity: &Identity<'_>) -> String {
    let date = xmp_date(identity.created);
    let mut xmp = XmpWriter::new();
    xmp.title([(None, identity.title)]);
    xmp.creator_tool(CREATOR);
    xmp.producer(&producer());
    xmp.create_date(date);
    xmp.modify_date(date);
    xmp.metadata_date(date);
    xmp.format("application/pdf");
    xmp.document_id(identity.document_id);
    xmp.instance_id(identity.instance_id);
    xmp.version_id("1");
    xmp.rendition_class(RenditionClass::Default);
    xmp.pdfx_version(PDFX_VERSION);
    xmp.trapped(false);
    xmp.finish(None)
}

fn literal(text: &str) -> Object {
    Object::String(text.as_bytes().to_vec(), StringFormat::Literal)
}

fn output_intent(profile: lopdf::ObjectId) -> Dictionary {
    let mut intent = Dictionary::new();
    intent.set("Type", Object::Name(b"OutputIntent".to_vec()));
    intent.set("S", Object::Name(b"GTS_PDFX".to_vec()));
    intent.set("OutputConditionIdentifier", literal(CONDITION_IDENTIFIER));
    intent.set("OutputCondition", literal(CONDITION));
    intent.set("RegistryName", literal(REGISTRY));
    intent.set("Info", literal(PROFILE_INFO));
    intent.set("DestOutputProfile", Object::Reference(profile));
    intent
}

/// Adds the PDF/X-4 identification to the file krilla wrote.
///
/// # Errors
/// `pdf_failed` when lopdf cannot read the bytes, or the file lacks the catalog or the Info dictionary
/// krilla always writes.
pub fn identify(
    raw: &[u8],
    identity: &Identity<'_>,
    profile: &[u8],
) -> Result<Vec<u8>, PrintError> {
    let mut doc =
        Document::load_mem(raw).map_err(|err| failed("lopdf cannot read krilla's file", &err))?;

    let mut metadata = Dictionary::new();
    metadata.set("Type", Object::Name(b"Metadata".to_vec()));
    metadata.set("Subtype", Object::Name(b"XML".to_vec()));
    let metadata_id = doc.add_object(Stream::new(metadata, packet(identity).into_bytes()));

    let mut profile_dict = Dictionary::new();
    profile_dict.set("N", Object::Integer(4));
    let profile_id = doc.add_object(Stream::new(profile_dict, profile.to_vec()));
    let intent_id = doc.add_object(output_intent(profile_id));

    let root_id = doc
        .trailer
        .get(b"Root")
        .and_then(Object::as_reference)
        .map_err(|err| failed("the file has no catalog", &err))?;
    let catalog = doc
        .get_object_mut(root_id)
        .and_then(Object::as_dict_mut)
        .map_err(|err| failed("the catalog is not a dictionary", &err))?;
    catalog.set("Metadata", Object::Reference(metadata_id));
    catalog.set(
        "OutputIntents",
        Object::Array(vec![Object::Reference(intent_id)]),
    );

    let info_id = doc
        .trailer
        .get(b"Info")
        .and_then(Object::as_reference)
        .map_err(|err| failed("the file has no Info dictionary", &err))?;
    let info = doc
        .get_object_mut(info_id)
        .and_then(Object::as_dict_mut)
        .map_err(|err| failed("Info is not a dictionary", &err))?;
    info.set("GTS_PDFXVersion", literal(PDFX_VERSION));
    info.set("Trapped", Object::Name(b"False".to_vec()));

    let mut out = Vec::with_capacity(raw.len() + profile.len() + 4096);
    doc.save_to(&mut out)
        .map_err(|err| failed("lopdf cannot write the file", &err))?;
    Ok(out)
}
