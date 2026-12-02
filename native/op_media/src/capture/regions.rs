//! The named face regions a file carries, read as ExifTool's structured tags.
//!
//! Two sets of tags hold them. The Metadata Working Group's region list, `XMP-mwg-rs:RegionInfo`
//! (<https://exiftool.org/TagNames/MWG.html#Regions>), has an `AppliedToDimensions` (`W`, `H`,
//! `Unit`) and a `RegionList` of items with an `Area` (`X`, `Y` the centre, `W`, `H` the size, all
//! normalised, `Unit`), a `Name` and a `Type`. Microsoft's `XMP-MP:RegionInfoMP`
//! (<https://exiftool.org/TagNames/Microsoft.html#RegionInfo>) has `Regions` of
//! `PersonDisplayName` and `Rectangle` (`x, y, w, h`, the top left corner, normalised); it is read
//! only when a file has no MWG list.
//!
//! A first read asks for the flattened `RegionType` and `RegionPersonDisplayName` only to learn that
//! a file has regions (flattened, a list's fields lose their pairing, so they are never used for
//! values); [`merge_structured`] then reads the structure with `-struct`
//! (<https://exiftool.org/struct.html>) into the tag map, where [`parse_regions`] reads it.
//!
//! The areas are kept as the file states them. MWG expresses them against the *stored* image,
//! before the EXIF orientation (MWG Guidelines 2.0, as quoted at
//! <https://exiftool.org/forum/index.php?topic=14046.0>); mapping them to the displayed frame, and
//! checking `AppliedToDimensions` against the stored size, is the library's, which knows the
//! photo's size and frame.

use std::path::Path;

use serde_json::{Map, Value};

use super::{location, text};
use crate::exiftool::{ExifToolError, ExifToolPool};

/// The structured tags a region read asks for.
pub const REGION_TAGS: [&str; 2] = ["XMP-mwg-rs:RegionInfo", "XMP-MP:RegionInfoMP"];

/// The flattened tags the first read asks for to learn that a file has regions.
pub const REGION_FLAG_TAGS: [&str; 2] = ["XMP-mwg-rs:RegionType", "XMP-MP:RegionPersonDisplayName"];

const MWG_TAG: &str = REGION_TAGS[0];
const MP_TAG: &str = REGION_TAGS[1];

/// The most regions kept from one file.
pub const REGIONS_MAX: usize = 200;

/// Which tags a region came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionSource {
    /// `XMP-mwg-rs:RegionInfo`.
    Mwg,
    /// `XMP-MP:RegionInfoMP`.
    Mp,
}

/// One named face region: the area as the file states it, normalised to the stored image.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceRegion {
    /// The person's name, as the file spells it (printable, trimmed, at most 128 characters).
    pub name: String,
    /// The tags it came from.
    pub source: RegionSource,
    /// The centre, 0 to 1 across the stored image.
    pub x: f64,
    /// The centre, 0 to 1 down the stored image.
    pub y: f64,
    /// The width, above 0 up to 1.
    pub w: f64,
    /// The height, above 0 up to 1.
    pub h: f64,
    /// `AppliedToDimensions` in pixels: the size of the image the area was written against.
    pub applied: Option<(u32, u32)>,
}

/// Whether the first read printed a tag that says the file has regions.
#[must_use]
pub fn has_region_tags(tags: &Map<String, Value>) -> bool {
    REGION_FLAG_TAGS.iter().any(|key| tags.contains_key(*key))
}

/// Read the region structures of `path` into `tags` when the first read showed any. A file that
/// cannot be read a second time is an outage (the caller treats it as the first read's own).
///
/// # Errors
///
/// The pool's [`ExifToolError`].
pub async fn merge_structured(
    pool: &ExifToolPool,
    path: &Path,
    tags: &mut Map<String, Value>,
) -> Result<(), ExifToolError> {
    if !has_region_tags(tags) {
        return Ok(());
    }
    let structured = pool.read_structured(path, &REGION_TAGS).await?;
    for key in REGION_TAGS {
        if let Some(value) = structured.get(key) {
            tags.insert(key.to_owned(), value.clone());
        }
    }
    Ok(())
}

/// A list of structures as ExifTool prints it: an array, or the one item itself.
fn items(value: Option<&Value>) -> Vec<&Value> {
    match value {
        Some(Value::Array(list)) => list.iter().collect(),
        Some(other) => vec![other],
        None => Vec::new(),
    }
}

fn field<'a>(object: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    object.get(name)
}

fn applied_to(info: &Map<String, Value>) -> Option<(u32, u32)> {
    let dims = items(field(info, "AppliedToDimensions"))
        .into_iter()
        .next()?
        .as_object()?;
    let side = |name: &str| {
        let n = field(dims, name).and_then(location::number)?;
        (n.fract() == 0.0 && (1.0..=f64::from(u32::MAX)).contains(&n)).then_some(n as u32)
    };
    Some((side("W")?, side("H")?))
}

fn in_unit(n: f64) -> bool {
    (0.0..=1.0).contains(&n)
}

fn mwg_region(item: &Value, applied: Option<(u32, u32)>) -> Option<FaceRegion> {
    let item = item.as_object()?;
    let kind = text(field(item, "Type"))?;
    if !kind.eq_ignore_ascii_case("face") {
        return None;
    }
    let name = text(field(item, "Name"))?;
    let area = field(item, "Area")?.as_object()?;
    let unit = text(field(area, "Unit"))?;
    if !unit.eq_ignore_ascii_case("normalized") {
        return None;
    }
    let get = |n: &str| field(area, n).and_then(location::number);
    let (x, y, w, h) = (get("X")?, get("Y")?, get("W")?, get("H")?);
    (in_unit(x) && in_unit(y) && in_unit(w) && in_unit(h) && w > 0.0 && h > 0.0).then_some(
        FaceRegion {
            name,
            source: RegionSource::Mwg,
            x,
            y,
            w,
            h,
            applied,
        },
    )
}

fn mp_region(item: &Value) -> Option<FaceRegion> {
    let item = item.as_object()?;
    let name = text(field(item, "PersonDisplayName"))?;
    let rectangle = field(item, "Rectangle")?.as_str()?;
    let numbers: Vec<f64> = rectangle
        .split(',')
        .map(|part| part.trim().parse::<f64>().ok().filter(|n| n.is_finite()))
        .collect::<Option<_>>()?;
    let [left, top, w, h] = numbers[..] else {
        return None;
    };
    let (x, y) = (left + w / 2.0, top + h / 2.0);
    (in_unit(left)
        && in_unit(top)
        && in_unit(x)
        && in_unit(y)
        && w > 0.0
        && w <= 1.0
        && h > 0.0
        && h <= 1.0)
        .then_some(FaceRegion {
            name,
            source: RegionSource::Mp,
            x,
            y,
            w,
            h,
            applied: None,
        })
}

/// The named face regions in `tags` (the map of a read after [`merge_structured`]): the MWG list's
/// items of `Type` `Face` that have a name and a valid normalised area, else Microsoft's named
/// rectangles. At most [`REGIONS_MAX`], in file order.
#[must_use]
pub fn parse_regions(tags: &Map<String, Value>) -> Vec<FaceRegion> {
    let mut found: Vec<FaceRegion> = Vec::new();
    if let Some(info) = tags.get(MWG_TAG).and_then(Value::as_object) {
        let applied = applied_to(info);
        found.extend(
            items(field(info, "RegionList"))
                .into_iter()
                .filter_map(|item| mwg_region(item, applied)),
        );
    } else if let Some(info) = tags.get(MP_TAG).and_then(Value::as_object) {
        found.extend(
            items(field(info, "Regions"))
                .into_iter()
                .filter_map(mp_region),
        );
    }
    found.truncate(REGIONS_MAX);
    found
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tags(key: &str, value: Value) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert(key.to_owned(), value);
        map
    }

    fn mwg(list: Value) -> Map<String, Value> {
        tags(
            MWG_TAG,
            json!({"AppliedToDimensions": {"W": 4000, "H": 3000, "Unit": "pixel"}, "RegionList": list}),
        )
    }

    fn face(name: Option<&str>, kind: &str, x: f64) -> Value {
        let mut item = json!({
            "Area": {"X": x, "Y": 0.3, "W": 0.1, "H": 0.2, "Unit": "normalized"},
            "Type": kind,
        });
        if let Some(name) = name {
            item["Name"] = json!(name);
        }
        item
    }

    #[test]
    fn a_named_face_is_kept_with_its_own_area_and_an_unnamed_neighbour_does_not_shift_it() {
        let got = parse_regions(&mwg(json!([
            face(Some("Alice"), "Face", 0.25),
            face(None, "Pet", 0.5),
            face(Some("Bob"), "Face", 0.75),
        ])));
        let seen: Vec<(&str, f64)> = got.iter().map(|r| (r.name.as_str(), r.x)).collect();
        assert_eq!(seen, [("Alice", 0.25), ("Bob", 0.75)]);
        assert_eq!(got[0].applied, Some((4000, 3000)));
    }

    #[test]
    fn only_faces_with_a_name_and_a_valid_normalised_area_are_kept() {
        let mut bad_unit = face(Some("A"), "Face", 0.5);
        bad_unit["Area"]["Unit"] = json!("pixel");
        let mut outside = face(Some("B"), "Face", 1.5);
        outside["Area"]["X"] = json!(1.5);
        let mut empty = face(Some("C"), "Face", 0.5);
        empty["Area"]["W"] = json!(0.0);
        let list = json!([
            bad_unit,
            outside,
            empty,
            face(Some("  "), "Face", 0.5),
            face(Some("Pet name"), "Pet", 0.5),
            face(Some("Ok"), "face", 0.5)
        ]);
        let got = parse_regions(&mwg(list));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].name, "Ok");
    }

    #[test]
    fn one_item_may_come_back_as_an_object_and_dimensions_may_be_absent() {
        let info = json!({"RegionList": face(Some("Solo"), "Face", 0.4)});
        let got = parse_regions(&tags(MWG_TAG, info));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].applied, None);
    }

    #[test]
    fn microsoft_rectangles_are_read_from_the_corner_when_there_is_no_mwg_list() {
        let info = json!({"Regions": [
            {"PersonDisplayName": "Carol", "Rectangle": "0.1, 0.2, 0.3, 0.4"},
            {"Rectangle": "0.1, 0.2, 0.3, 0.4"},
            {"PersonDisplayName": "Bad", "Rectangle": "0.1, 0.2, 0.3"},
        ]});
        let got = parse_regions(&tags(MP_TAG, info.clone()));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].source, RegionSource::Mp);
        assert!((got[0].x - 0.25).abs() < 1e-9 && (got[0].y - 0.4).abs() < 1e-9);
        let mut both = mwg(json!([face(Some("Dan"), "Face", 0.5)]));
        both.insert(MP_TAG.to_owned(), info);
        assert_eq!(parse_regions(&both)[0].name, "Dan");
    }

    #[test]
    fn a_file_has_regions_when_a_flat_flag_tag_was_printed() {
        assert!(has_region_tags(&tags(REGION_FLAG_TAGS[1], json!("x"))));
        assert!(!has_region_tags(&Map::new()));
    }
}
