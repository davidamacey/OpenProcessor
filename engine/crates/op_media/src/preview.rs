//! The JPEG a camera RAW carries inside it, read through the ExifTool pool.
//!
//! A RAW holds up to three full-size JPEGs under the tags `JpgFromRaw`, `PreviewImage` and
//! `OtherImage` (<https://exiftool.org/TagNames/EXIF.html>, <https://exiftool.org/TagNames/Canon.html>);
//! `-b` writes a binary tag, and with `-j` ExifTool prints it as `base64:<data>`
//! (<https://exiftool.org/exiftool_pod.html>, `-b`, `-j`). Which of them is the largest is read first
//! from the `(Binary data N bytes, ...)` text ExifTool prints for a binary tag without `-b`, so only
//! one picture is ever fetched. A file is a RAW by the `File:FileType` ExifTool finds in its content
//! (the list of supported formats, <https://exiftool.org/#supported>), never by its suffix: the
//! `.TIF` files of a Phase One back are `IIQ`.

use std::path::Path;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use op_config::formats;
use serde_json::Value;

use crate::exiftool::{ExifToolError, ExifToolPool, Tags};

/// The tags a preview read asks ExifTool for: the file type and the three places a RAW keeps a JPEG.
pub const PREVIEW_TAGS: [&str; 4] = ["FileType", "JpgFromRaw", "PreviewImage", "OtherImage"];

/// The most a read may print: a preview of up to about 96 MiB, 4/3 as base64.
const PICTURE_MAX_OUTPUT: usize = 128 * 1024 * 1024;

/// The first bytes of a JPEG: the start-of-image marker and the first marker's `FF`.
const JPEG_START: [u8; 3] = [0xFF, 0xD8, 0xFF];

/// What the tags of a file say about its embedded JPEG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Embedded {
    /// ExifTool found no RAW format in the content (`file_type` is what it did find, if anything).
    NotRaw {
        /// The `File:FileType`, when ExifTool gave one.
        file_type: Option<String>,
    },
    /// A picture format the engine decodes itself, whatever the file is named.
    Picture {
        /// The `File:FileType`.
        file_type: String,
    },
    /// A RAW with none of the three tags.
    NoJpeg {
        /// The `File:FileType`.
        file_type: String,
    },
    /// A RAW whose largest tag ExifTool lists, but whose extracted bytes are no JPEG of that size.
    NotAJpeg {
        /// The `File:FileType`.
        file_type: String,
        /// The tag as ExifTool prints it with `-G1`.
        tag: String,
        /// The size ExifTool stated for it, in bytes.
        size: u64,
    },
    /// The largest of the embedded pictures.
    Largest {
        /// The `File:FileType`.
        file_type: String,
        /// The tag as ExifTool prints it with `-G1` (`SubIFD:JpgFromRaw`), which names it in a read.
        tag: String,
        /// The size ExifTool states for it, in bytes.
        size: u64,
    },
}

/// Why no picture came out of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewRead {
    /// The JPEG bytes (they start with the JPEG marker and have the stated size).
    Jpeg {
        /// The `File:FileType`.
        file_type: String,
        /// The picture.
        bytes: Vec<u8>,
    },
    /// The file is a picture of its own (JPEG, PNG, GIF, BMP, WebP, HEIC or HEIF by ExifTool's `File:FileType`): no preview is made, the file
    /// itself is decoded.
    Itself {
        /// The `File:FileType`.
        file_type: String,
    },
    /// A file that is no RAW or a RAW with no embedded JPEG.
    Refused(Embedded),
}

/// The size in `(Binary data N bytes, use -b option to extract)`.
fn binary_size(value: &Value) -> Option<u64> {
    let text = value.as_str()?.strip_prefix("(Binary data ")?;
    text.split_once(' ')?.0.parse().ok()
}

/// The group-qualified key of `tag` in `tags` (`SubIFD:JpgFromRaw` for `JpgFromRaw`).
fn keys_of<'a>(tags: &'a Tags, tag: &'a str) -> impl Iterator<Item = (&'a str, &'a Value)> {
    tags.iter()
        .filter(move |(key, _)| key.rsplit(':').next() == Some(tag))
        .map(|(key, value)| (key.as_str(), value))
}

/// What the tags of one read say: not a RAW, a RAW with no JPEG, or the largest JPEG.
#[must_use]
pub fn pick(tags: &Tags) -> Embedded {
    let file_type = keys_of(tags, "FileType")
        .find_map(|(_, v)| v.as_str())
        .map(str::to_owned);
    if let Some(picture) = file_type
        .as_ref()
        .filter(|t| formats::picture_file_types().contains(t))
    {
        return Embedded::Picture {
            file_type: picture.clone(),
        };
    }
    let Some(file_type) = file_type.filter(|t| formats::raw_file_types().contains(t)) else {
        return Embedded::NotRaw {
            file_type: keys_of(tags, "FileType")
                .find_map(|(_, v)| v.as_str())
                .map(str::to_owned),
        };
    };
    let largest = PREVIEW_TAGS[1..]
        .iter()
        .flat_map(|tag| keys_of(tags, tag))
        .filter_map(|(key, value)| Some((key, binary_size(value)?)))
        .filter(|(_, size)| *size > 0)
        .max_by_key(|(_, size)| *size);
    match largest {
        Some((tag, size)) => Embedded::Largest {
            file_type,
            tag: tag.to_owned(),
            size,
        },
        None => Embedded::NoJpeg { file_type },
    }
}

/// The picture bytes of `tag`'s answer (`base64:<data>`), when they are a JPEG of the stated size.
fn jpeg_of(answer: &Tags, tag: &str, size: u64) -> Option<Vec<u8>> {
    let data = answer.get(tag)?.as_str()?.strip_prefix("base64:")?;
    let bytes = STANDARD.decode(data).ok()?;
    (bytes.starts_with(&JPEG_START) && u64::try_from(bytes.len()).ok()? == size).then_some(bytes)
}

/// The largest JPEG embedded in the RAW at `path`: two reads on the pool (the tags and sizes, then
/// the one picture within `bound`). A file that is no RAW or holds no JPEG, and a picture that is not
/// the JPEG ExifTool stated, are [`PreviewRead::Refused`].
///
/// # Errors
///
/// The pool's [`ExifToolError`] on an outage, a timeout or a busy pool.
pub async fn read_embedded_jpeg(
    pool: &ExifToolPool,
    path: &Path,
    bound: Duration,
) -> Result<PreviewRead, ExifToolError> {
    let tags = pool.read(path, &PREVIEW_TAGS).await?;
    let (file_type, tag, size) = match pick(&tags) {
        Embedded::Largest {
            file_type,
            tag,
            size,
        } => (file_type, tag, size),
        Embedded::Picture { file_type } => return Ok(PreviewRead::Itself { file_type }),
        refused => return Ok(PreviewRead::Refused(refused)),
    };
    let answer = pool
        .read_picture(path, &tag, bound, PICTURE_MAX_OUTPUT)
        .await?;
    Ok(match jpeg_of(&answer, &tag, size) {
        Some(bytes) => PreviewRead::Jpeg { file_type, bytes },
        None => PreviewRead::Refused(Embedded::NotAJpeg {
            file_type,
            tag,
            size,
        }),
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tags(value: Value) -> Tags {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn a_cr2_gives_its_preview_image() {
        let t = tags(json!({
            "File:FileType": "CR2",
            "IFD0:PreviewImage": "(Binary data 5900891 bytes, use -b option to extract)",
            "IFD1:ThumbnailImage": "(Binary data 14944 bytes, use -b option to extract)"
        }));
        assert_eq!(
            pick(&t),
            Embedded::Largest {
                file_type: "CR2".into(),
                tag: "IFD0:PreviewImage".into(),
                size: 5_900_891
            }
        );
    }

    #[test]
    fn the_larger_of_two_pictures_wins_whatever_its_tag() {
        let t = tags(json!({
            "File:FileType": "NEF",
            "SubIFD:JpgFromRaw": "(Binary data 1008793 bytes, use -b option to extract)",
            "PreviewIFD:PreviewImage": "(Binary data 914796 bytes, use -b option to extract)"
        }));
        assert!(matches!(pick(&t), Embedded::Largest { tag, .. } if tag == "SubIFD:JpgFromRaw"));
        let t = tags(json!({
            "File:FileType": "ARW",
            "IFD0:PreviewImage": "(Binary data 100 bytes, use -b option to extract)",
            "Sony:OtherImage": "(Binary data 200 bytes, use -b option to extract)"
        }));
        assert!(
            matches!(pick(&t), Embedded::Largest { tag, size: 200, .. } if tag == "Sony:OtherImage")
        );
    }

    #[test]
    fn a_tif_that_is_an_iiq_is_a_raw_by_content_and_a_raw_without_a_picture_says_so() {
        let t = tags(json!({"File:FileType": "IIQ"}));
        assert_eq!(
            pick(&t),
            Embedded::NoJpeg {
                file_type: "IIQ".into()
            }
        );
    }

    /// The tags of a real file, as `exiftool -j -G1 -FileType -JpgFromRaw -PreviewImage -OtherImage` printed them
    /// (`tests/fixtures/exiftool/<name>.json`: tags only, never the picture; raw.pixls.us, CC0).
    fn recorded(name: &str) -> Tags {
        let text = match name {
            "panasonic_dc_gh6_rw2" => {
                include_str!("../tests/fixtures/exiftool/panasonic_dc_gh6_rw2.json")
            }
            "phase_one_iq4_150mp" => {
                include_str!("../tests/fixtures/exiftool/phase_one_iq4_150mp.json")
            }
            other => panic!("no recorded tags named {other}"),
        };
        let document: Value = serde_json::from_str(text).unwrap();
        document["tags"].as_object().unwrap().clone()
    }

    #[test]
    fn a_panasonic_gh6_gives_the_1920_px_jpeg_the_hybrid_decides_is_too_small() {
        // The picture is picked; whether it serves is Python's `preview_serves` (long side under 3,000 px
        // gives `preview_small`): the pick only has to name the one JPEG ExifTool lists.
        assert_eq!(
            pick(&recorded("panasonic_dc_gh6_rw2")),
            Embedded::Largest {
                file_type: "RW2".into(),
                tag: "IFD0:JpgFromRaw".into(),
                size: 1_006_657
            }
        );
    }

    #[test]
    fn a_phase_one_iq4_150mp_lists_no_jpeg_so_the_raw_goes_to_the_full_decode() {
        assert_eq!(
            pick(&recorded("phase_one_iq4_150mp")),
            Embedded::NoJpeg {
                file_type: "IIQ".into()
            }
        );
    }

    #[test]
    fn a_sigma_x3f_is_a_raw_with_a_jpeg_of_its_own() {
        let t = tags(json!({
            "File:FileType": "X3F",
            "X3F:PreviewImage": "(Binary data 31992 bytes, use -b option to extract)",
            "X3F:JpgFromRaw": "(Binary data 10939560 bytes, use -b option to extract)"
        }));
        assert!(matches!(
            pick(&t),
            Embedded::Largest { file_type, size: 10_939_560, .. } if file_type == "X3F"
        ));
    }

    #[test]
    fn a_plain_tiff_or_text_is_no_raw_even_with_a_preview_tag() {
        for kind in ["TIFF", "TXT", "BZ2", "Canon 1D RAW"] {
            let t = tags(json!({
                "File:FileType": kind,
                "IFD0:PreviewImage": "(Binary data 9 bytes, use -b option to extract)"
            }));
            assert_eq!(
                pick(&t),
                Embedded::NotRaw {
                    file_type: Some(kind.into())
                }
            );
        }
        assert_eq!(pick(&tags(json!({}))), Embedded::NotRaw { file_type: None });
    }

    #[test]
    fn a_file_with_a_raw_name_that_is_a_picture_format_is_that_picture() {
        // A Raspberry Pi `.raw` and a phone's `.dng` are JPEGs by content (raw.pixls.us).
        for kind in formats::picture_file_types() {
            let t = tags(json!({
                "File:FileType": kind,
                "IFD0:PreviewImage": "(Binary data 9 bytes, use -b option to extract)"
            }));
            assert_eq!(
                pick(&t),
                Embedded::Picture {
                    file_type: kind.into()
                }
            );
        }
    }

    #[test]
    fn no_file_type_is_both_a_raw_and_a_picture() {
        for kind in formats::picture_file_types() {
            assert!(!formats::raw_file_types().contains(kind), "{kind}");
        }
    }

    #[test]
    fn the_bytes_must_be_a_jpeg_of_the_stated_size() {
        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0, 1, 2];
        let good = tags(json!({"A:PreviewImage": format!("base64:{}", STANDARD.encode(jpeg))}));
        assert_eq!(jpeg_of(&good, "A:PreviewImage", 6), Some(jpeg.to_vec()));
        assert_eq!(jpeg_of(&good, "A:PreviewImage", 7), None);
        let png = tags(
            json!({"A:PreviewImage": format!("base64:{}", STANDARD.encode([0x89, 0x50, 0x4E, 0x47]))}),
        );
        assert_eq!(jpeg_of(&png, "A:PreviewImage", 4), None);
        assert_eq!(jpeg_of(&good, "A:Other", 6), None);
    }
}
