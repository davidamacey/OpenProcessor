//! The oriented width and height of a picture, read from its header by the ExifTool pool and never
//! by decoding pixels (`INTERFACE.md` section 3.1).
//!
//! ExifTool prints the size of a file as `ImageWidth` and `ImageHeight` in the group of the format
//! (`File` for JPEG, `PNG`, `RIFF` for WebP, `EXIF` for TIFF; see
//! <https://exiftool.org/TagNames/index.html>), and `-fast` stops after the metadata
//! (<https://exiftool.org/exiftool_pod.html>). The EXIF orientation values 5 to 8 turn the picture
//! by a quarter, so they swap the sides, as the decode of ingest does.

use std::path::Path;

use serde_json::{Map, Value};

use crate::capture::orientation;
use crate::exiftool::{ExifToolError, ExifToolPool};

/// The tags a size read asks ExifTool for, in the keys `-G1` prints them under (the width and
/// height carry the group of the format, so they are asked for without one).
pub const DIMENSION_TAGS: [&str; 3] = ["ImageWidth", "ImageHeight", "IFD0:Orientation"];

/// The most a side may be: the answer is a `u32` and a header that claims more is not a picture
/// this product holds.
const MAX_SIDE: u64 = u32::MAX as u64;

/// A picture's width and height with the EXIF orientation applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Pixels across.
    pub width: u32,
    /// Pixels down.
    pub height: u32,
}

/// The oriented size in `tags`, the tag map of one read, or `None` when the header gave no
/// positive width and height of one group.
#[must_use]
pub fn oriented_dimensions(tags: &Map<String, Value>) -> Option<Dimensions> {
    let (group, width) = tags.iter().find_map(|(key, value)| {
        let group = key.strip_suffix(":ImageWidth")?;
        Some((group, side(value)?))
    })?;
    let height = side(tags.get(&format!("{group}:ImageHeight"))?)?;
    let quarter_turn = orientation(tags.get("IFD0:Orientation")).is_some_and(|o| o >= 5);
    Some(if quarter_turn {
        Dimensions {
            width: height,
            height: width,
        }
    } else {
        Dimensions { width, height }
    })
}

fn side(value: &Value) -> Option<u32> {
    let n = value.as_u64()?;
    (1..=MAX_SIDE).contains(&n).then_some(n as u32)
}

/// The oriented size of the file at `path` read through `pool`; `None` when its header gives none.
///
/// # Errors
///
/// The pool's [`ExifToolError`] on an outage or a busy pool.
pub async fn read_dimensions(
    pool: &ExifToolPool,
    path: &Path,
) -> Result<Option<Dimensions>, ExifToolError> {
    let tags = pool.read(path, &DIMENSION_TAGS).await?;
    Ok(oriented_dimensions(&tags))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tags(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    fn size(value: Value) -> Option<(u32, u32)> {
        oriented_dimensions(&tags(value)).map(|d| (d.width, d.height))
    }

    #[test]
    fn the_sides_of_a_group_are_read_whatever_the_format_names_it() {
        for group in ["File", "PNG", "RIFF", "EXIF", "QuickTime"] {
            let key = |name: &str| format!("{group}:{name}");
            let given = json!({ key("ImageWidth"): 23, key("ImageHeight"): 15 });
            assert_eq!(size(given), Some((23, 15)), "{group}");
        }
    }

    #[test]
    fn a_quarter_turn_swaps_the_sides_and_the_other_orientations_do_not() {
        for (orientation, want) in [
            (1, (23, 15)),
            (2, (23, 15)),
            (3, (23, 15)),
            (4, (23, 15)),
            (5, (15, 23)),
            (6, (15, 23)),
            (7, (15, 23)),
            (8, (15, 23)),
        ] {
            let given = json!({"File:ImageWidth": 23, "File:ImageHeight": 15,
                               "IFD0:Orientation": orientation});
            assert_eq!(size(given), Some(want), "orientation {orientation}");
        }
        let odd = json!({"File:ImageWidth": 23, "File:ImageHeight": 15, "IFD0:Orientation": 9});
        assert_eq!(size(odd), Some((23, 15)));
    }

    #[test]
    fn a_header_with_no_positive_pair_has_no_size() {
        assert_eq!(size(json!({})), None);
        assert_eq!(size(json!({"File:ImageWidth": 23})), None);
        assert_eq!(
            size(json!({"File:ImageWidth": 0, "File:ImageHeight": 15})),
            None
        );
        assert_eq!(
            size(json!({"File:ImageWidth": "23", "File:ImageHeight": 15})),
            None
        );
        assert_eq!(
            size(json!({"PNG:ImageWidth": 23, "File:ImageHeight": 15})),
            None,
            "the two sides must come from one group"
        );
        assert_eq!(
            size(json!({"File:ImageWidth": 5_000_000_000_u64, "File:ImageHeight": 15})),
            None
        );
    }
}
