//! The video inside an Android motion photo: where it lies, the check that it lies inside the file,
//! and its bytes.
//!
//! The format ([Motion Photo format 1.0](https://developer.android.com/media/platform/motion-photo-format))
//! appends a video to a JPEG and describes it in the XMP of the image: the `Container:Directory`
//! (ExifTool's `XMP-GContainer:ContainerDirectory`, a list of items with `Mime`, `Semantic`, `Length`
//! and, on the first item, `Padding`) says where each item lies. The item with the semantic
//! `MotionPhoto` is the video container and "must be at the end of the file": its start is the file
//! length minus its `Length`. Items are tightly packed in directory order, so the primary image ends
//! at that start minus the lengths of the items between the image and the video (a gain map) and
//! minus the primary item's `Padding`. The older `MicroVideo` form (a Pixel 2 and 3 file; the
//! 1.0 specification drops it) names the same start as `MicroVideoOffset` bytes before the end.
//!
//! A directory is the file's own claim, so nothing in it is trusted. [`plan`] works only with
//! checked arithmetic and refuses an offset outside the file, a length of zero or past the cap, and
//! a layout that does not end where the image ends; [`confirm`] then refuses a clip that does not
//! begin an ISO base media file (an `ftyp` box, <https://mp4ra.org/>) or whose image does not end in
//! the JPEG end-of-image marker. [`read_clip`] reads exactly the planned range. The same rule
//! stands in `src/domain/motion_photo.py`, which decides what the job asks; this is the one place
//! the bytes are read.

use std::io::SeekFrom;
use std::path::Path;

use serde_json::Value;
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

use crate::exiftool::{ExifToolError, ExifToolPool};
use crate::sidecar::export::{ExportRequest, export_copy};
use crate::sidecar::location::{LocationChoice, LocationError};

/// The tags a read of a motion photo asks ExifTool for.
pub const MOTION_TAGS: [&str; 4] = [
    "XMP-GCamera:MotionPhoto",
    "XMP-GCamera:MicroVideo",
    "XMP-GCamera:MicroVideoOffset",
    "XMP-GContainer:ContainerDirectory",
];

/// The JPEG start-of-image marker.
const SOI: [u8; 2] = [0xFF, 0xD8];
/// The JPEG end-of-image marker.
const EOI: [u8; 2] = [0xFF, 0xD9];
/// The video's box type at byte 4 of an ISO base media file.
const FTYP: &[u8; 4] = b"ftyp";
/// The semantic of the video container item.
const VIDEO_SEMANTIC: &str = "MotionPhoto";
/// The MIME types the format allows for the video item.
const VIDEO_MIMES: [&str; 2] = ["video/mp4", "video/quicktime"];

/// One item of the container directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// `Item:Mime`.
    pub mime: String,
    /// `Item:Semantic`.
    pub semantic: String,
    /// `Item:Length` (0 for the primary item and for a resource shared with the one before).
    pub length: u64,
    /// `Item:Padding` (only the first item may have one).
    pub padding: u64,
}

/// How a file says where its video is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layout {
    /// The Motion Photo format 1.0: the container directory.
    Container(Vec<Item>),
    /// The older form: bytes from the end of the file to the start of the video.
    MicroVideo {
        /// `Camera:MicroVideoOffset`.
        offset: u64,
    },
}

/// Why no clip is taken from a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The file says nothing about a video (or `MotionPhoto` is 0 or less, which the format reads
    /// as "not a motion photo").
    NotMotion,
    /// A motion photo in a form this build does not extract (a Samsung trailer, a HEIC or AVIF
    /// file).
    FormatNotSupported,
    /// The directory is not what the format allows (no or two video items, an item after the
    /// video, a length it does not state).
    BadDirectory,
    /// The video would start outside the file, or inside the image.
    OutsideFile,
    /// The video's length is zero.
    Empty,
    /// The video is longer than the cap.
    TooLarge,
    /// The bytes at the start are not an ISO base media file, or the clip is shorter than a box.
    NoFtyp,
    /// The image does not end where the directory says (no end-of-image marker there).
    ImageEnd,
}

/// The planned range of the clip, and where the image ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clip {
    /// First byte of the video.
    pub start: u64,
    /// Length of the video in bytes.
    pub length: u64,
    /// One past the last byte of the image the directory implies.
    pub image_end: u64,
}

/// The bytes [`confirm`] looks at, read from the file by [`probe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probe {
    /// The first two bytes of the file.
    pub head: [u8; 2],
    /// The two bytes before `image_end`.
    pub image_tail: [u8; 2],
    /// Bytes 4 to 8 of the clip.
    pub clip_box: [u8; 4],
}

/// The smallest ISO base media box: a 4-byte size and a 4-byte type. A clip shorter than this holds
/// no `ftyp` box, and [`probe`] would read its type past the end of the file.
const MIN_BOX: u64 = 8;

/// The range of the video for `layout` in a file of `file_len` bytes, at most `max_bytes` long.
///
/// # Errors
///
/// A [`Refusal`] naming the first rule the layout breaks.
pub fn plan(layout: &Layout, file_len: u64, max_bytes: u64) -> Result<Clip, Refusal> {
    let (length, between, padding) = match layout {
        Layout::MicroVideo { offset } => (*offset, 0, 0),
        Layout::Container(items) => container_lengths(items)?,
    };
    if length == 0 {
        return Err(Refusal::Empty);
    }
    if length < MIN_BOX {
        return Err(Refusal::NoFtyp);
    }
    if length > max_bytes {
        return Err(Refusal::TooLarge);
    }
    let start = file_len.checked_sub(length).ok_or(Refusal::OutsideFile)?;
    let image_end = start
        .checked_sub(between)
        .and_then(|v| v.checked_sub(padding))
        .ok_or(Refusal::OutsideFile)?;
    if image_end < 4 {
        return Err(Refusal::OutsideFile);
    }
    Ok(Clip {
        start,
        length,
        image_end,
    })
}

/// `(video length, lengths of the items between the image and the video, primary padding)`.
fn container_lengths(items: &[Item]) -> Result<(u64, u64, u64), Refusal> {
    let videos: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, i)| i.semantic == VIDEO_SEMANTIC)
        .map(|(n, _)| n)
        .collect();
    let [at] = videos[..] else {
        return Err(Refusal::BadDirectory);
    };
    let video = &items[at];
    if at == 0 || !VIDEO_MIMES.contains(&video.mime.as_str()) {
        return Err(Refusal::BadDirectory);
    }
    // the video container is the last item of the file: nothing after it takes bytes
    if items[at + 1..].iter().any(|i| i.length > 0) {
        return Err(Refusal::BadDirectory);
    }
    let between = items[1..at]
        .iter()
        .try_fold(0u64, |sum, i| sum.checked_add(i.length))
        .ok_or(Refusal::OutsideFile)?;
    Ok((video.length, between, items[0].padding))
}

/// The second check, on the bytes [`probe`] read.
///
/// # Errors
///
/// [`Refusal::FormatNotSupported`] for a file that is not a JPEG, [`Refusal::ImageEnd`] when the
/// image does not end in an end-of-image marker where the layout puts its end, [`Refusal::NoFtyp`]
/// when the clip is not an ISO base media file.
pub fn confirm(probe: &Probe) -> Result<(), Refusal> {
    if probe.head != SOI {
        return Err(Refusal::FormatNotSupported);
    }
    if probe.image_tail != EOI {
        return Err(Refusal::ImageEnd);
    }
    if &probe.clip_box != FTYP {
        return Err(Refusal::NoFtyp);
    }
    Ok(())
}

/// Read the bytes [`confirm`] needs: three small reads at known offsets, none outside `file_len`.
///
/// # Errors
///
/// An I/O error of the file.
pub async fn probe(file: &mut File, clip: &Clip) -> std::io::Result<Probe> {
    Ok(Probe {
        head: read_at(file, 0).await?,
        image_tail: read_at(file, clip.image_end - 2).await?,
        clip_box: read_at(file, clip.start + 4).await?,
    })
}

async fn read_at<const N: usize>(file: &mut File, at: u64) -> std::io::Result<[u8; N]> {
    let mut buf = [0u8; N];
    file.seek(SeekFrom::Start(at)).await?;
    file.read_exact(&mut buf).await?;
    Ok(buf)
}

/// The clip's bytes: exactly `clip.length` bytes from `clip.start`.
///
/// # Errors
///
/// An I/O error, among them an unexpected end of file when the file shrank since [`plan`].
pub async fn read_clip(file: &mut File, clip: &Clip) -> std::io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(clip.start)).await?;
    let mut bytes = vec![0u8; usize::try_from(clip.length).map_err(std::io::Error::other)?];
    file.read_exact(&mut bytes).await?;
    Ok(bytes)
}

/// Why a read of a file's layout failed or what it found.
#[derive(Debug)]
pub enum Found {
    /// The video's layout.
    Layout(Layout),
    /// No clip can be taken.
    Refused(Refusal),
}

/// The layout the tags describe (`-j -G1 -n -struct` output of [`MOTION_TAGS`]).
#[must_use]
pub fn layout_of(tags: &serde_json::Map<String, Value>) -> Found {
    let flag = integer(tags.get("XMP-GCamera:MotionPhoto"));
    if matches!(flag, Some(v) if v <= 0) {
        return Found::Refused(Refusal::NotMotion);
    }
    if let Some(items) = tags
        .get("XMP-GContainer:ContainerDirectory")
        .and_then(Value::as_array)
    {
        return match items.iter().map(item_of).collect::<Option<Vec<_>>>() {
            Some(items) if !items.is_empty() => Found::Layout(Layout::Container(items)),
            _ => Found::Refused(Refusal::BadDirectory),
        };
    }
    let micro = integer(tags.get("XMP-GCamera:MicroVideo"));
    if micro == Some(1) {
        return match tags.get("XMP-GCamera:MicroVideoOffset") {
            Some(v) => match unsigned(v) {
                Some(offset) => Found::Layout(Layout::MicroVideo { offset }),
                None => Found::Refused(Refusal::BadDirectory),
            },
            None => Found::Refused(Refusal::BadDirectory),
        };
    }
    // a flag with no directory and no offset: a trailer of another maker, which is not read
    if flag == Some(1) {
        Found::Refused(Refusal::FormatNotSupported)
    } else {
        Found::Refused(Refusal::NotMotion)
    }
}

fn integer(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// A non-negative whole number, as a JSON number or a string of digits.
fn unsigned(value: &Value) -> Option<u64> {
    match value {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// One list entry: `{"Item": {...}}` (ExifTool's structure) or the fields themselves.
fn item_of(entry: &Value) -> Option<Item> {
    let fields = entry.get("Item").unwrap_or(entry).as_object()?;
    let text = |name: &str| fields.get(name).and_then(Value::as_str).map(str::to_owned);
    let number = |name: &str| match fields.get(name) {
        None => Some(0),
        Some(v) => unsigned(v),
    };
    Some(Item {
        mime: text("Mime")?,
        semantic: text("Semantic")?,
        length: number("Length")?,
        padding: number("Padding")?,
    })
}

/// What a motion photo gave.
#[derive(Debug, PartialEq, Eq)]
pub enum Taken {
    /// The clip's bytes, checked.
    Clip(Vec<u8>),
    /// Nothing was taken, and why.
    Refused(Refusal),
}

/// Why [`take_clip`] could not answer.
#[derive(Debug)]
pub enum TakeError {
    /// ExifTool did not answer.
    ExifTool(ExifToolError),
    /// The file could not be read.
    Io(std::io::Error),
}

/// Read the layout of the file at `source` through `pool`, check it against the file and return
/// the clip. Nothing outside the planned range is read, and the range lies inside the file.
///
/// # Errors
///
/// [`TakeError`] when the pool or the file fails; a file that is not a motion photo, or whose
/// layout is refused, is `Ok(Taken::Refused(..))`.
pub async fn take_clip(
    pool: &ExifToolPool,
    source: &Path,
    max_bytes: u64,
) -> Result<Taken, TakeError> {
    let tags = pool
        .read_structured(source, &MOTION_TAGS)
        .await
        .map_err(TakeError::ExifTool)?;
    let layout = match layout_of(&tags) {
        Found::Layout(layout) => layout,
        Found::Refused(why) => return Ok(Taken::Refused(why)),
    };
    let mut file = File::open(source).await.map_err(TakeError::Io)?;
    let file_len = file.metadata().await.map_err(TakeError::Io)?.len();
    let clip = match plan(&layout, file_len, max_bytes) {
        Ok(clip) => clip,
        Err(why) => return Ok(Taken::Refused(why)),
    };
    let seen = probe(&mut file, &clip).await.map_err(TakeError::Io)?;
    if let Err(why) = confirm(&seen) {
        return Ok(Taken::Refused(why));
    }
    read_clip(&mut file, &clip)
        .await
        .map(Taken::Clip)
        .map_err(TakeError::Io)
}

/// The clip with every place tag removed, or `None` when ExifTool cannot remove them all (a format
/// it does not write, or a place left after the rewrite). A phone writes the position it was at
/// into the clip's own atoms (`UserData:GPSCoordinates`, the `\u{a9}xyz` atom; `Keys:GPSCoordinates`
/// on an iPhone), and the clip is a copy this product keeps and serves, so it must not carry what
/// the library's location policy may drop from the photo
/// (<https://exiftool.org/TagNames/QuickTime.html>). The rewrite is
/// [`export_copy`] with `drop`: ExifTool's `-o` copy, read
/// back for any `Location` tag. `scratch` is an empty folder the caller removes.
///
/// # Errors
///
/// [`TakeError`] when the pool or a file fails.
pub async fn without_location(
    pool: &ExifToolPool,
    scratch: &Path,
    clip: &[u8],
) -> Result<Option<Vec<u8>>, TakeError> {
    let (source, out) = (scratch.join("clip.mp4"), scratch.join("kept.mp4"));
    tokio::fs::write(&source, clip)
        .await
        .map_err(TakeError::Io)?;
    match export_copy(
        pool,
        &source,
        &out,
        &ExportRequest::place_only(LocationChoice::Drop),
    )
    .await
    {
        Ok(()) => tokio::fs::read(&out).await.map(Some).map_err(TakeError::Io),
        Err(
            LocationError::LocationRemains(_)
            | LocationError::DetailsRemain(_)
            | LocationError::ExifTool(ExifToolError::NotCreated)
            | LocationError::BadPosition
            | LocationError::Refused(_)
            | LocationError::Tags(_)
            | LocationError::Io(_),
        ) => Ok(None),
        Err(LocationError::ExifTool(e)) => Err(TakeError::ExifTool(e)),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const MAX: u64 = 1000;

    fn video(length: u64) -> Item {
        Item {
            mime: "video/mp4".into(),
            semantic: "MotionPhoto".into(),
            length,
            padding: 0,
        }
    }

    fn primary(padding: u64) -> Item {
        Item {
            mime: "image/jpeg".into(),
            semantic: "Primary".into(),
            length: 0,
            padding,
        }
    }

    fn gain_map(length: u64) -> Item {
        Item {
            mime: "image/jpeg".into(),
            semantic: "GainMap".into(),
            length,
            padding: 0,
        }
    }

    #[test]
    fn the_video_ends_the_file_and_the_image_ends_before_padding_and_gain_map() {
        let layout = Layout::Container(vec![primary(8), gain_map(100), video(300)]);
        assert_eq!(
            plan(&layout, 1000, MAX),
            Ok(Clip {
                start: 700,
                length: 300,
                image_end: 700 - 100 - 8
            })
        );
    }

    #[test]
    fn the_older_form_counts_from_the_end() {
        let layout = Layout::MicroVideo { offset: 250 };
        let clip = plan(&layout, 900, MAX).unwrap();
        assert_eq!((clip.start, clip.length, clip.image_end), (650, 250, 650));
    }

    #[test]
    fn crafted_ranges_are_refused() {
        let cases: [(&str, Layout, u64, Refusal); 9] = [
            (
                "past the start of the file",
                Layout::MicroVideo { offset: 5000 },
                900,
                Refusal::TooLarge,
            ),
            (
                "longer than the file",
                Layout::MicroVideo { offset: 950 },
                900,
                Refusal::OutsideFile,
            ),
            (
                "zero length",
                Layout::MicroVideo { offset: 0 },
                900,
                Refusal::Empty,
            ),
            (
                "zero length item",
                Layout::Container(vec![primary(0), video(0)]),
                900,
                Refusal::Empty,
            ),
            (
                "a huge length",
                Layout::Container(vec![primary(0), video(u64::MAX)]),
                900,
                Refusal::TooLarge,
            ),
            (
                "overlaps the image",
                Layout::Container(vec![primary(0), video(900)]),
                900,
                Refusal::OutsideFile,
            ),
            (
                "padding past the image",
                Layout::Container(vec![primary(500), video(600)]),
                1000,
                Refusal::OutsideFile,
            ),
            (
                "gain map lengths overflow",
                Layout::Container(vec![
                    primary(0),
                    gain_map(u64::MAX),
                    gain_map(u64::MAX),
                    video(10),
                ]),
                1000,
                Refusal::OutsideFile,
            ),
            (
                "no video item",
                Layout::Container(vec![primary(0), gain_map(10)]),
                900,
                Refusal::BadDirectory,
            ),
        ];
        for (what, layout, len, want) in cases {
            assert_eq!(plan(&layout, len, MAX), Err(want), "{what}");
        }
    }

    #[test]
    fn an_item_after_the_video_or_two_videos_are_refused() {
        let after = Layout::Container(vec![primary(0), video(10), gain_map(5)]);
        assert_eq!(plan(&after, 900, MAX), Err(Refusal::BadDirectory));
        let two = Layout::Container(vec![primary(0), video(10), video(10)]);
        assert_eq!(plan(&two, 900, MAX), Err(Refusal::BadDirectory));
        let first = Layout::Container(vec![video(10)]);
        assert_eq!(plan(&first, 900, MAX), Err(Refusal::BadDirectory));
    }

    #[test]
    fn the_confirm_needs_a_jpeg_its_end_marker_and_an_ftyp_box() {
        let good = Probe {
            head: SOI,
            image_tail: EOI,
            clip_box: *b"ftyp",
        };
        assert_eq!(confirm(&good), Ok(()));
        let no_box = Probe {
            clip_box: *b"free",
            ..good
        };
        assert_eq!(confirm(&no_box), Err(Refusal::NoFtyp));
        let no_end = Probe {
            image_tail: [1, 2],
            ..good
        };
        assert_eq!(confirm(&no_end), Err(Refusal::ImageEnd));
        let heic = Probe {
            head: [0, 0],
            ..good
        };
        assert_eq!(confirm(&heic), Err(Refusal::FormatNotSupported));
    }

    fn tags(value: Value) -> serde_json::Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn the_directory_is_read_from_exiftools_structure() {
        let found = layout_of(&tags(json!({
            "XMP-GCamera:MotionPhoto": 1,
            "XMP-GContainer:ContainerDirectory": [
                {"Item": {"Mime": "image/jpeg", "Semantic": "Primary", "Length": 0, "Padding": 0}},
                {"Item": {"Mime": "video/mp4", "Semantic": "MotionPhoto", "Length": "300"}}
            ]
        })));
        let Found::Layout(Layout::Container(items)) = found else {
            panic!("no container layout: {found:?}");
        };
        assert_eq!(items, vec![primary(0), video(300)]);
    }

    #[test]
    fn a_negative_or_fractional_length_is_a_bad_directory() {
        for length in [json!(-4), json!(2.5), json!("x")] {
            let found = layout_of(&tags(json!({
                "XMP-GContainer:ContainerDirectory": [
                    {"Item": {"Mime": "image/jpeg", "Semantic": "Primary"}},
                    {"Item": {"Mime": "video/mp4", "Semantic": "MotionPhoto", "Length": length}}
                ]
            })));
            assert!(
                matches!(found, Found::Refused(Refusal::BadDirectory)),
                "{found:?}"
            );
        }
    }

    #[test]
    fn a_length_below_the_smallest_box_is_refused_before_the_probe_reads_past_the_file() {
        for length in 1..MIN_BOX {
            let micro = Layout::MicroVideo { offset: length };
            let directory = Layout::Container(vec![primary(0), video(length)]);
            for layout in [micro, directory] {
                assert_eq!(plan(&layout, 900, MAX), Err(Refusal::NoFtyp), "{length}");
            }
        }
        assert!(plan(&Layout::MicroVideo { offset: MIN_BOX }, 900, MAX).is_ok());
    }

    #[test]
    fn the_flag_decides_between_not_motion_and_not_supported() {
        let refused = |v: Value| match layout_of(&tags(v)) {
            Found::Refused(why) => why,
            Found::Layout(l) => panic!("{l:?}"),
        };
        assert_eq!(refused(json!({})), Refusal::NotMotion);
        assert_eq!(
            refused(json!({"XMP-GCamera:MotionPhoto": 0, "XMP-GContainer:ContainerDirectory": []})),
            Refusal::NotMotion
        );
        assert_eq!(
            refused(json!({"XMP-GCamera:MotionPhoto": 1})),
            Refusal::FormatNotSupported
        );
        assert_eq!(
            refused(json!({"XMP-GCamera:MicroVideo": 1})),
            Refusal::BadDirectory
        );
    }

    #[test]
    fn the_older_form_reads_its_offset() {
        let found = layout_of(&tags(
            json!({"XMP-GCamera:MicroVideo": 1, "XMP-GCamera:MicroVideoOffset": 4096}),
        ));
        assert!(matches!(
            found,
            Found::Layout(Layout::MicroVideo { offset: 4096 })
        ));
    }

    #[tokio::test]
    async fn the_clip_is_the_appended_bytes_and_nothing_else_is_read() {
        let mut jpeg = vec![0xFF, 0xD8, 1, 2, 3, 4, 5, 6, 0xFF, 0xD9];
        let mut mp4 = vec![0, 0, 0, 24];
        mp4.extend_from_slice(b"ftypisom");
        mp4.extend_from_slice(&[7; 12]);
        let image_len = jpeg.len();
        jpeg.extend_from_slice(&mp4);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MP.jpg");
        std::fs::write(&path, &jpeg).unwrap();

        let layout = Layout::MicroVideo {
            offset: mp4.len() as u64,
        };
        let clip = plan(&layout, jpeg.len() as u64, MAX).unwrap();
        assert_eq!(clip.start as usize, image_len);
        let mut file = File::open(&path).await.unwrap();
        confirm(&probe(&mut file, &clip).await.unwrap()).unwrap();
        assert_eq!(read_clip(&mut file, &clip).await.unwrap(), mp4);
    }

    /// A file of `image` then `clip` and what `plan` + `probe` + `confirm` make of a claimed layout.
    async fn judged(image: &[u8], clip: &[u8], layout: Layout) -> Result<(), Refusal> {
        let mut bytes = image.to_vec();
        bytes.extend_from_slice(clip);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MP.jpg");
        std::fs::write(&path, &bytes).unwrap();
        let clip = plan(&layout, bytes.len() as u64, MAX)?;
        let mut file = File::open(&path).await.unwrap();
        confirm(&probe(&mut file, &clip).await.unwrap())
    }

    const JPEG: [u8; 10] = [0xFF, 0xD8, 1, 2, 3, 4, 5, 6, 0xFF, 0xD9];

    fn mp4() -> Vec<u8> {
        let mut clip = vec![0, 0, 0, 24];
        clip.extend_from_slice(b"ftypisom");
        clip.extend_from_slice(&[7; 12]);
        clip
    }

    // The crafted cases of Immich's v3.4 fix ("validates video byte ranges before extraction",
    // https://github.com/immich-app/immich/releases/tag/v3.4.0) and of the crafted motion files of
    // set V (`scripts/datasets/_video_set_v_crafted.py`, `padding_past_the_end`,
    // `micro_offset_past_the_file`, `micro_offset_zero`): each is refused with its code.

    #[tokio::test]
    async fn a_directory_length_past_the_end_of_the_file_is_refused() {
        let want = Err(Refusal::OutsideFile);
        let size = (JPEG.len() + mp4().len()) as u64;
        let past = Layout::Container(vec![primary(0), video(size + 1)]);
        assert_eq!(judged(&JPEG, &mp4(), past).await, want);
        let micro = Layout::MicroVideo { offset: size + 1 };
        assert_eq!(judged(&JPEG, &mp4(), micro).await, want);
    }

    #[tokio::test]
    async fn a_length_that_takes_the_whole_file_or_leaves_no_image_is_refused() {
        let size = (JPEG.len() + mp4().len()) as u64;
        for length in [size, size - 1, size - 3] {
            let layout = Layout::Container(vec![primary(0), video(length)]);
            assert_eq!(
                judged(&JPEG, &mp4(), layout).await,
                Err(Refusal::OutsideFile),
                "length {length}"
            );
        }
    }

    #[tokio::test]
    async fn an_offset_that_overlaps_the_image_is_refused_by_the_bytes() {
        // the claim starts inside the picture (the range fits the file): the image does not end
        // where the claim says, so the end marker is not there
        let layout = Layout::MicroVideo {
            offset: (JPEG.len() + mp4().len()) as u64 - 5,
        };
        assert_eq!(judged(&JPEG, &mp4(), layout).await, Err(Refusal::ImageEnd));
    }

    #[tokio::test]
    async fn padding_past_the_end_of_the_image_is_refused() {
        let layout = Layout::Container(vec![
            primary(JPEG.len() as u64 + 1),
            video(mp4().len() as u64),
        ]);
        assert_eq!(
            judged(&JPEG, &mp4(), layout).await,
            Err(Refusal::OutsideFile)
        );
    }

    #[tokio::test]
    async fn a_zero_or_tiny_offset_is_refused_and_a_true_one_is_taken() {
        assert_eq!(
            judged(&JPEG, &mp4(), Layout::MicroVideo { offset: 0 }).await,
            Err(Refusal::Empty)
        );
        assert_eq!(
            judged(&JPEG, &mp4(), Layout::MicroVideo { offset: 7 }).await,
            Err(Refusal::NoFtyp)
        );
        let layout = Layout::MicroVideo {
            offset: mp4().len() as u64,
        };
        assert_eq!(judged(&JPEG, &mp4(), layout).await, Ok(()));
    }

    #[tokio::test]
    async fn a_clip_that_is_not_a_video_container_is_refused_even_at_the_right_place() {
        let mut free = mp4();
        free[4..8].copy_from_slice(b"free");
        let layout = Layout::MicroVideo {
            offset: free.len() as u64,
        };
        assert_eq!(judged(&JPEG, &free, layout).await, Err(Refusal::NoFtyp));
    }
}
