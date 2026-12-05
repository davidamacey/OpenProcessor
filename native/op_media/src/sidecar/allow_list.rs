//! The allow-list copy: a file stripped of every tag, then given back only what is served.
//!
//! A copy that removes some tags and keeps the rest (the owner's `coarse` and `drop`) is right for
//! the owner and wrong for a visitor: face-region names, keywords, serial numbers and embedded
//! previews stay in it. A copy for a share goes the other way. ExifTool deletes every tag
//! (`-all=`) and copies back from the original (`-tagsFromFile @`) only the tags named after it,
//! the colour profile and the orientation first (the documented form, "deleting all metadata but
//! keeping the ICC profile and orientation", <https://exiftool.org/exiftool_pod.html>,
//! `-tagsFromFile` and `-all=`; <https://exiftool.org/faq.html> for what `-all=` cannot remove).
//!
//! The copy is then read back with every tag listed (`ExifToolPool::read_everything`) and
//! [`leftovers`] names each tag that is neither the container's own structure nor served.
//! The allowed list is written out below, tag by tag and never as a pattern: a tag that is not on
//! it makes the copy refused, so a format whose details ExifTool cannot remove is never sent as it
//! was.

use serde_json::{Map, Value};

/// What a copy may carry besides the picture, the colour profile and the orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Served {
    /// Nothing: width, height, colour profile and orientation only (`strip`).
    Nothing,
    /// Date and time, camera, lens and exposure (`drop`).
    Taken,
    /// [`Served::Taken`], the town and above, and the position (written by the caller) (`coarse`).
    TakenWithTown,
}

/// The tag names of a group that are allowed, or every tag of it.
enum Names {
    All,
    Only(&'static [&'static str]),
}

/// A group of ExifTool's family 1 and the tags of it that are allowed.
struct Rule {
    group: &'static str,
    names: Names,
}

const fn only(group: &'static str, names: &'static [&'static str]) -> Rule {
    Rule {
        group,
        names: Names::Only(names),
    }
}

const fn all(group: &'static str) -> Rule {
    Rule {
        group,
        names: Names::All,
    }
}

/// The container's own structure and the colour profile: allowed in every copy.
const STRUCTURE: &[Rule] = &[
    all("System"),
    all("ICC_Profile"),
    all("ICC-header"),
    all("ICC-view"),
    all("ICC-meas"),
    only(
        "File",
        &[
            "FileType",
            "FileTypeExtension",
            "MIMEType",
            "ExifByteOrder",
            "CurrentIPTCDigest",
            "ImageWidth",
            "ImageHeight",
            "EncodingProcess",
            "BitsPerSample",
            "ColorComponents",
            "YCbCrSubSampling",
        ],
    ),
    only("ExifTool", &["ExifToolVersion", "Warning"]),
    only(
        "JFIF",
        &[
            "JFIFVersion",
            "ResolutionUnit",
            "XResolution",
            "YResolution",
        ],
    ),
    only("Composite", &["ImageSize", "Megapixels"]),
    // The JPEG's Adobe APP14 segment survives `-all=`: four read-only decoding hints (ExifTool lists the
    // tags as not writable, <https://exiftool.org/TagNames/JPEG.html#Adobe>), the colour transform among them
    // (0 none, 1 YCbCr, 2 YCCK) that a decoder needs. It holds no name, place or time.
    only(
        "Adobe",
        &[
            "DCTEncodeVersion",
            "APP14Flags0",
            "APP14Flags1",
            "ColorTransform",
        ],
    ),
    only(
        "IFD0",
        &[
            "Orientation",
            "XResolution",
            "YResolution",
            "ResolutionUnit",
            "YCbCrPositioning",
            "ImageWidth",
            "ImageHeight",
            "BitsPerSample",
            "Compression",
            "PhotometricInterpretation",
            "FillOrder",
            "StripOffsets",
            "StripByteCounts",
            "SamplesPerPixel",
            "RowsPerStrip",
            "PlanarConfiguration",
            "PageNumber",
            "WhitePoint",
            "PrimaryChromaticities",
            "TileWidth",
            "TileLength",
            "TileOffsets",
            "TileByteCounts",
            "Predictor",
            "ExtraSamples",
            "SampleFormat",
        ],
    ),
    only(
        "ExifIFD",
        &[
            "ExifVersion",
            "FlashpixVersion",
            "ComponentsConfiguration",
            "ColorSpace",
        ],
    ),
    only(
        "PNG",
        &[
            "ImageWidth",
            "ImageHeight",
            "BitDepth",
            "ColorType",
            "Compression",
            "Filter",
            "Interlace",
            "WhitePointX",
            "WhitePointY",
            "RedX",
            "RedY",
            "GreenX",
            "GreenY",
            "BlueX",
            "BlueY",
            "Gamma",
            "SRGBRendering",
            "ProfileName",
            "Palette",
            "BackgroundColor",
            "Transparency",
            "SignificantBits",
        ],
    ),
    only(
        "PNG-pHYs",
        &["PixelsPerUnitX", "PixelsPerUnitY", "PixelUnits"],
    ),
    only(
        "QuickTime",
        &[
            "MajorBrand",
            "MinorVersion",
            "CompatibleBrands",
            "HandlerType",
            "HEVCConfigurationVersion",
            "GeneralProfileSpace",
            "GeneralTierFlag",
            "GeneralProfileIDC",
            "GenProfileCompatibilityFlags",
            "ConstraintIndicatorFlags",
            "GeneralLevelIDC",
            "MinSpatialSegmentationIDC",
            "ParallelismType",
            "ChromaFormat",
            "BitDepthLuma",
            "BitDepthChroma",
            "AverageFrameRate",
            "ConstantFrameRate",
            "NumTemporalLayers",
            "TemporalIDNested",
            "ColorProfiles",
            "ColorPrimaries",
            "TransferCharacteristics",
            "MatrixCoefficients",
            "VideoFullRangeFlag",
            "ImageSpatialExtent",
            "ImagePixelDepth",
            "MediaDataSize",
            "MediaDataOffset",
            "MediaData",
            "Rotation",
        ],
    ),
    only("Meta", &["PrimaryItemReference"]),
];

/// Date and time, camera, lens and exposure: what `drop` and `coarse` serve of a photo
/// (`INTERFACE.md` section 10). No serial number, owner name, description or maker note.
const TAKEN: &[Rule] = &[
    only("IFD0", &["Make", "Model"]),
    only(
        "ExifIFD",
        &[
            "DateTimeOriginal",
            "CreateDate",
            "OffsetTime",
            "OffsetTimeOriginal",
            "OffsetTimeDigitized",
            "SubSecTimeOriginal",
            "SubSecTimeDigitized",
            "LensMake",
            "LensModel",
            "LensInfo",
            "ExposureTime",
            "FNumber",
            "ISO",
            "FocalLength",
            "FocalLengthIn35mmFormat",
            "ExposureProgram",
            "ExposureCompensation",
            "MeteringMode",
            "Flash",
            "WhiteBalance",
        ],
    ),
    only(
        "Composite",
        &[
            "ShutterSpeed",
            "Aperture",
            "FocalLength35efl",
            "ScaleFactor35efl",
            "LightValue",
            "CircleOfConfusion",
            "HyperfocalDistance",
            "FOV",
            "SubSecDateTimeOriginal",
            "SubSecCreateDate",
            "LensID",
        ],
    ),
];

/// The town and above, and the position the caller writes, which `coarse` serves.
const TOWN: &[Rule] = &[
    only(
        "IPTC",
        &["City", "Province-State", "Country-PrimaryLocationName"],
    ),
    only("IPTC", &["ApplicationRecordVersion", "CodedCharacterSet"]),
    only("XMP-photoshop", &["City", "State", "Country"]),
    only("XMP-iptcCore", &["CountryCode"]),
    only("XMP-x", &["XMPToolkit"]),
    only(
        "GPS",
        &[
            "GPSVersionID",
            "GPSLatitude",
            "GPSLatitudeRef",
            "GPSLongitude",
            "GPSLongitudeRef",
        ],
    ),
    only("Composite", &["GPSLatitude", "GPSLongitude", "GPSPosition"]),
];

/// Tags ExifTool copies back, named as it takes them after `-tagsFromFile @`.
const COPY_TAKEN: &[&str] = &[
    "-Make",
    "-Model",
    "-DateTimeOriginal",
    "-CreateDate",
    "-OffsetTime",
    "-OffsetTimeOriginal",
    "-OffsetTimeDigitized",
    "-SubSecTimeOriginal",
    "-SubSecTimeDigitized",
    "-LensMake",
    "-LensModel",
    "-LensInfo",
    "-ExposureTime",
    "-FNumber",
    "-ISO",
    "-FocalLength",
    "-FocalLengthIn35mmFormat",
    "-ExposureProgram",
    "-ExposureCompensation",
    "-MeteringMode",
    "-Flash",
    "-WhiteBalance",
];

/// The town and above; the group is named so the value stays in the group it is read from.
const COPY_TOWN: &[&str] = &[
    "-IPTC:City",
    "-IPTC:Province-State",
    "-IPTC:Country-PrimaryLocationName",
    "-XMP-photoshop:City",
    "-XMP-photoshop:State",
    "-XMP-photoshop:Country",
    "-XMP-iptcCore:CountryCode",
];

/// The descriptive tags of a TIFF's first directory. ExifTool cannot delete that directory as a
/// group (`-all=` warns "Can't delete IFD0 from TIFF"), so each is deleted by name before the
/// served tags are copied back.
const TIFF_DESCRIPTIONS: &[&str] = &[
    "Make",
    "Model",
    "Software",
    "Artist",
    "Copyright",
    "ImageDescription",
    "DateTime",
    "HostComputer",
    "DocumentName",
    "PageName",
    "XPTitle",
    "XPComment",
    "XPAuthor",
    "XPKeywords",
    "XPSubject",
    "Rating",
    "RatingPercent",
    "OwnerName",
    "CameraSerialNumber",
    "ImageHistory",
    "ProcessingSoftware",
];

/// The tags ExifTool writes by itself when a copy gets an EXIF directory it did not have (the "mandatory"
/// tags of an EXIF block: a copy that serves a date or a camera is given them although the file never
/// held them in that form). They name no person, place or time, but a share serves only what the choice
/// names, so each is deleted by name before the served tags are copied back (an explicit delete is not
/// overridden by the automatic write, measured with ExifTool 12.76).
const MANDATORY_STRUCTURE: &[&str] = &[
    "IFD0:YCbCrPositioning",
    "IFD0:XResolution",
    "IFD0:YResolution",
    "IFD0:ResolutionUnit",
    "ExifIFD:ExifVersion",
    "ExifIFD:FlashpixVersion",
    "ExifIFD:ComponentsConfiguration",
    "ExifIFD:ColorSpace",
];

/// The arguments of an allow-list copy, before the caller's own assignments (the rounded
/// position): everything deleted, then `served` copied back from the original with the colour
/// profile and the orientation.
#[must_use]
pub fn arguments(served: Served) -> Vec<String> {
    let mut out = vec!["-all=".to_owned()];
    out.extend(TIFF_DESCRIPTIONS.iter().map(|t| format!("-IFD0:{t}=")));
    if served != Served::Nothing {
        out.extend(MANDATORY_STRUCTURE.iter().map(|t| format!("-{t}=")));
    }
    out.push("-tagsFromFile".to_owned());
    out.push("@".to_owned());
    out.push("-icc_profile".to_owned());
    out.push("-orientation".to_owned());
    if served != Served::Nothing {
        out.extend(COPY_TAKEN.iter().map(|t| (*t).to_owned()));
    }
    if served == Served::TakenWithTown {
        out.extend(COPY_TOWN.iter().map(|t| (*t).to_owned()));
    }
    out
}

fn permits(rules: &[Rule], group: &str, name: &str) -> bool {
    rules.iter().any(|r| {
        r.group == group
            && match r.names {
                Names::All => true,
                Names::Only(names) => names.contains(&name),
            }
    })
}

/// The tags of a read-back (`Group1:Tag` keys) that a copy serving `served` may not hold, sorted.
/// `SourceFile` is the file's own name in the answer, not a tag.
#[must_use]
pub fn leftovers(tags: &Map<String, Value>, served: Served) -> Vec<String> {
    let mut left: Vec<String> = tags
        .keys()
        .filter(|key| key.as_str() != "SourceFile")
        .filter(|key| {
            let (group, name) = key.split_once(':').unwrap_or(("", key.as_str()));
            let allowed = permits(STRUCTURE, group, name)
                || (served != Served::Nothing && permits(TAKEN, group, name))
                || (served == Served::TakenWithTown && permits(TOWN, group, name));
            !allowed
        })
        .cloned()
        .collect();
    left.sort();
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(json: &str) -> Map<String, Value> {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn a_strip_keeps_the_profile_and_the_orientation_and_serves_nothing_else() {
        let got = arguments(Served::Nothing);
        assert_eq!(got[0], "-all=");
        let from = got.iter().position(|a| a == "-tagsFromFile").unwrap();
        assert_eq!(got[from + 1], "@");
        assert_eq!(&got[from + 2..], ["-icc_profile", "-orientation"]);
    }

    #[test]
    fn the_tags_exiftool_adds_when_it_builds_a_directory_are_deleted_by_name() {
        for served in [Served::Taken, Served::TakenWithTown] {
            let args = arguments(served);
            let from = args.iter().position(|a| a == "-tagsFromFile").unwrap();
            for deleted in [
                "-IFD0:YCbCrPositioning=",
                "-IFD0:XResolution=",
                "-IFD0:YResolution=",
                "-IFD0:ResolutionUnit=",
                "-ExifIFD:ExifVersion=",
                "-ExifIFD:FlashpixVersion=",
                "-ExifIFD:ComponentsConfiguration=",
                "-ExifIFD:ColorSpace=",
            ] {
                let at = args.iter().position(|a| a == deleted);
                assert!(at.is_some_and(|i| i < from), "{served:?}: {deleted}");
            }
        }
    }

    #[test]
    fn what_is_copied_back_is_named_tag_by_tag_and_holds_no_serial_or_description() {
        let args = arguments(Served::TakenWithTown);
        let from = args.iter().position(|a| a == "-tagsFromFile").unwrap();
        let copied = &args[from + 2..];
        for tag in [
            "-DateTimeOriginal",
            "-Make",
            "-LensModel",
            "-ExposureTime",
            "-IPTC:City",
        ] {
            assert!(copied.iter().any(|a| a == tag), "{tag}");
        }
        for never in [
            "Serial",
            "Description",
            "Keywords",
            "Subject",
            "Region",
            "Artist",
            "Preview",
            "Thumbnail",
            "MakerNote",
            "Comment",
            "Owner",
            "Copyright",
            "all",
        ] {
            assert!(
                copied.iter().all(|a| !a.contains(never)),
                "{never} is copied back: {copied:?}"
            );
        }
        let taken = arguments(Served::Taken);
        assert!(taken.iter().all(|a| !a.contains("IPTC:City")));
    }

    #[test]
    fn the_read_back_of_a_strip_allows_the_container_and_the_profile_only() {
        let clean = tags(
            r#"{"SourceFile": "x.jpg", "System:FileName": "copy.jpg", "File:ImageWidth": 6,
                "ICC_Profile:ProfileDescription": "sP3", "ICC-header:ProfileClass": "mntr",
                "IFD0:Orientation": 6, "JFIF:JFIFVersion": 1.01, "Composite:ImageSize": "6 6"}"#,
        );
        assert!(leftovers(&clean, Served::Nothing).is_empty());
        let dirty = tags(
            r#"{"SourceFile": "x.jpg", "IFD0:Make": "Canon", "ExifIFD:SerialNumber": "1",
                "XMP-mwg-rs:RegionName": "Bob", "File:Comment": "hi", "GPS:GPSLatitude": 1.0,
                "IFD1:ThumbnailImage": "(Binary data)", "ExifTool:Error": "bad"}"#,
        );
        assert_eq!(
            leftovers(&dirty, Served::Nothing),
            [
                "ExifIFD:SerialNumber",
                "ExifTool:Error",
                "File:Comment",
                "GPS:GPSLatitude",
                "IFD0:Make",
                "IFD1:ThumbnailImage",
                "XMP-mwg-rs:RegionName"
            ]
        );
    }

    #[test]
    fn the_jpeg_adobe_decoding_hints_are_structure_and_nothing_else_of_that_group_is() {
        let held = tags(
            r#"{"Adobe:DCTEncodeVersion": 100, "Adobe:APP14Flags0": "[14]", "Adobe:APP14Flags1": "(none)",
                "Adobe:ColorTransform": "YCbCr", "Adobe:Comment": "x"}"#,
        );
        assert_eq!(leftovers(&held, Served::Nothing), ["Adobe:Comment"]);
    }

    #[test]
    fn a_taken_copy_serves_camera_and_time_but_never_a_place_a_serial_or_a_name() {
        let held = tags(
            r#"{"IFD0:Make": "Canon", "ExifIFD:DateTimeOriginal": "x", "ExifIFD:LensModel": "y",
                "GPS:GPSLatitude": 1.0, "IPTC:City": "Seattle", "ExifIFD:SerialNumber": "1",
                "IFD0:Artist": "Bob", "ExifIFD:BodySerialNumber": "2"}"#,
        );
        assert_eq!(
            leftovers(&held, Served::Taken),
            [
                "ExifIFD:BodySerialNumber",
                "ExifIFD:SerialNumber",
                "GPS:GPSLatitude",
                "IFD0:Artist",
                "IPTC:City"
            ]
        );
    }

    #[test]
    fn a_coarse_copy_also_serves_the_town_and_a_position() {
        let held = tags(
            r#"{"GPS:GPSLatitude": 48.12, "GPS:GPSLatitudeRef": "N", "IPTC:City": "Seattle",
                "XMP-photoshop:Country": "USA", "IPTC:Sub-location": "Pier",
                "GPS:GPSAltitude": 12.5, "XMP-exif:GPSLatitude": "48,7N"}"#,
        );
        assert_eq!(
            leftovers(&held, Served::TakenWithTown),
            [
                "GPS:GPSAltitude",
                "IPTC:Sub-location",
                "XMP-exif:GPSLatitude"
            ]
        );
    }

    #[test]
    fn a_key_with_no_group_is_never_allowed() {
        let held = tags(r#"{"Mystery": 1}"#);
        assert_eq!(leftovers(&held, Served::TakenWithTown), ["Mystery"]);
    }
}
