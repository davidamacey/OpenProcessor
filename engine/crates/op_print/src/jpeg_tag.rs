//! `op-print tag-jpeg`: copies print JPEGs with the sRGB profile and a 300 ppi density, without touching a pixel.
//!
//! Only the segments before the scan are changed (img-parts 0.4.2): `ImageICC::set_icc_profile` puts the profile
//! in `APP2` segments, and the JFIF `APP0` segment gets its units byte set to dots per inch and both density fields
//! set to 300 (ITU-T T.871 section 10.1; img-parts has no JFIF call). The entropy-coded scan after the `SOS`
//! marker is written back byte for byte, so the picture is the engine's own crop and the profile only says what
//! its colours mean.

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;

use bytes::Bytes;
use img_parts::ImageICC;
use img_parts::jpeg::{Jpeg, JpegSegment, markers};
use serde::{Deserialize, Serialize};

use crate::document::{MAX_IMAGE_BYTES, MAX_IMAGES, check_file_name, resolve_inside};
use crate::report::{ErrorCode, PrintError};

/// The sRGB profile file in the profiles folder.
pub const PROFILE_FILE: &str = "sRGB-v2-magic.icc";
/// The density written into every tagged file, in pixels per inch.
pub const PPI: u16 = 300;
/// Version of the list file.
pub const LIST_VERSION: u32 = 1;

/// `JFIF\0`, the version (2 bytes), the units byte, two density fields and two thumbnail sizes.
const JFIF_LEN: usize = 14;
const JFIF_MAGIC: &[u8] = b"JFIF\0";
const UNITS_AT: usize = 7;
const X_DENSITY_AT: usize = 8;
const Y_DENSITY_AT: usize = 10;
const DOTS_PER_INCH: u8 = 1;
/// A fresh JFIF 1.01 segment without a thumbnail.
const FRESH_JFIF: [u8; JFIF_LEN] = [b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 0, 0, 0, 0, 0];

/// The list file: the crop files to tag, by name inside the input folder.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TagList {
    /// List version, 1.
    pub version: u32,
    /// File names, each a single name (no folder) inside the input folder.
    pub files: Vec<String>,
}

/// One tagged file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TaggedFile {
    /// The file name, as listed.
    pub file: String,
    /// Size of the input file.
    pub bytes_in: u64,
    /// Size of the tagged file.
    pub bytes_out: u64,
}

/// What `op-print tag-jpeg` wrote.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct TagReport {
    /// Every tagged file, in list order.
    pub files: Vec<TaggedFile>,
}

impl TagReport {
    /// The report as the one JSON line `op-print tag-jpeg` prints.
    ///
    /// # Errors
    /// Returns the serialiser's error; the report holds only strings and numbers, so it does not occur.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

impl TagList {
    /// Reads and checks a list.
    ///
    /// # Errors
    /// `bad_document` (not a list of this shape, or a name twice), `unsupported_version`, `limit_images` (more
    /// files than a document holds), `bad_path` (a name that is not a single plain file name).
    pub fn from_json(bytes: &[u8]) -> Result<Self, PrintError> {
        let list: Self = serde_json::from_slice(bytes).map_err(|err| {
            PrintError::new(
                ErrorCode::BadDocument,
                format!("the list is not valid: {err}"),
            )
        })?;
        if list.version != LIST_VERSION {
            return Err(PrintError::new(
                ErrorCode::UnsupportedVersion,
                format!("list version {} is not {LIST_VERSION}", list.version),
            ));
        }
        if list.files.len() > MAX_IMAGES {
            return Err(PrintError::new(
                ErrorCode::LimitImages,
                format!("more than {MAX_IMAGES} files to tag"),
            ));
        }
        let mut seen = HashSet::new();
        for file in &list.files {
            check_file_name(file)?;
            if Path::new(file).components().count() != 1 || !seen.insert(file.as_str()) {
                return Err(PrintError::new(
                    ErrorCode::BadPath,
                    "a file name must be a single name, and listed once",
                )
                .file(file));
            }
        }
        Ok(list)
    }
}

/// The JFIF segment with its density set: a copy of the file's own when it has one, else a fresh one.
fn with_density(existing: Option<&JpegSegment>) -> JpegSegment {
    let mut contents = match existing {
        Some(segment) if segment.contents().len() >= JFIF_LEN => segment.contents().to_vec(),
        _ => FRESH_JFIF.to_vec(),
    };
    contents[UNITS_AT] = DOTS_PER_INCH;
    contents[X_DENSITY_AT..X_DENSITY_AT + 2].copy_from_slice(&PPI.to_be_bytes());
    contents[Y_DENSITY_AT..Y_DENSITY_AT + 2].copy_from_slice(&PPI.to_be_bytes());
    JpegSegment::new_with_contents(markers::APP0, Bytes::from(contents))
}

/// Tags one JPEG in memory.
///
/// # Errors
/// `image_invalid` when the bytes are not a JPEG img-parts reads.
pub fn tag_bytes(input: Bytes, profile: &Bytes) -> Result<Vec<u8>, PrintError> {
    let mut jpeg = Jpeg::from_bytes(input).map_err(|err| {
        PrintError::new(ErrorCode::ImageInvalid, format!("not a JPEG file: {err}"))
    })?;
    let segments = jpeg.segments_mut();
    let at = segments
        .iter()
        .position(|s| s.marker() == markers::APP0 && s.contents().starts_with(JFIF_MAGIC));
    let jfif = with_density(at.map(|i| &segments[i]));
    match at {
        Some(i) => segments[i] = jfif,
        // JFIF comes first after SOI (T.871 section 10.1)
        None => segments.insert(0, jfif),
    }
    jpeg.set_icc_profile(Some(profile.clone()));
    Ok(jpeg.encoder().bytes().to_vec())
}

fn read_profile(dir: &Path) -> Result<Bytes, PrintError> {
    let bytes = fs::read(dir.join(PROFILE_FILE)).map_err(|err| {
        PrintError::new(
            ErrorCode::ProfileMissing,
            format!("cannot read the sRGB profile: {err}"),
        )
        .file(PROFILE_FILE)
    })?;
    let rgb_display = bytes.len() >= 40
        && &bytes[12..16] == b"mntr"
        && &bytes[16..20] == b"RGB "
        && &bytes[36..40] == b"acsp";
    if rgb_display {
        Ok(Bytes::from(bytes))
    } else {
        Err(PrintError::new(
            ErrorCode::ProfileMissing,
            "the sRGB profile is not an RGB display (mntr) ICC profile",
        )
        .file(PROFILE_FILE))
    }
}

fn io_error(what: &str, err: &std::io::Error, file: &str) -> PrintError {
    PrintError::new(ErrorCode::Io, format!("{what}: {err}")).file(file)
}

/// Tags every file of the list: reads `input_dir/<name>`, writes `output_dir/<name>` (atomically).
///
/// Nothing is read until the list's total size is known to be inside the limit, and a file that leaves the
/// input folder (a link out of it included) is refused.
///
/// # Errors
/// `image_missing`, `bad_path`, `limit_image_bytes`, `image_invalid`, `profile_missing`, `io`.
pub fn tag_files(
    list: &TagList,
    input_dir: &Path,
    profiles_dir: &Path,
    output_dir: &Path,
) -> Result<TagReport, PrintError> {
    let root = input_dir.canonicalize().map_err(|err| {
        PrintError::new(
            ErrorCode::ImageMissing,
            format!("cannot open the input folder: {err}"),
        )
    })?;
    let out = output_dir.canonicalize().map_err(|err| {
        PrintError::new(
            ErrorCode::Io,
            format!("cannot open the output folder: {err}"),
        )
    })?;
    if out == root {
        return Err(PrintError::new(
            ErrorCode::BadPath,
            "the output folder is the input folder",
        ));
    }
    let profile = read_profile(profiles_dir)?;
    let mut paths = Vec::with_capacity(list.files.len());
    let mut total = 0_u64;
    for file in &list.files {
        let path = resolve_inside(&root, file)?;
        let size = fs::metadata(&path)
            .map_err(|err| io_error("cannot stat the file", &err, file))?
            .len();
        total = total.saturating_add(size);
        if total > MAX_IMAGE_BYTES {
            return Err(PrintError::new(
                ErrorCode::LimitImageBytes,
                format!("the files add up to more than {MAX_IMAGE_BYTES} bytes"),
            ));
        }
        paths.push(path);
    }
    let mut report = TagReport::default();
    for (file, path) in list.files.iter().zip(paths) {
        let input = fs::read(&path).map_err(|err| io_error("cannot read the file", &err, file))?;
        let bytes_in = input.len() as u64;
        let tagged = tag_bytes(Bytes::from(input), &profile).map_err(|err| err.file(file))?;
        let mut part = tempfile::NamedTempFile::new_in(&out)
            .map_err(|err| io_error("cannot write the output", &err, file))?;
        part.write_all(&tagged)
            .map_err(|err| io_error("cannot write the output", &err, file))?;
        part.persist(out.join(file))
            .map_err(|err| io_error("cannot write the output", &err.error, file))?;
        report.files.push(TaggedFile {
            file: file.clone(),
            bytes_in,
            bytes_out: tagged.len() as u64,
        });
    }
    Ok(report)
}
