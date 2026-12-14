//! The records and enums of the browse object: photos, albums, pages and the change signal.
//!
//! The names follow the server contract (`PhotoRow`, `AlbumRow`); each conversion is a `From`, so a
//! field added to the core cannot be forgotten silently.

use op_phone_core::changes::StoreChange as CoreChange;
use op_phone_core::client::covers::Cover as CoreCover;
use op_phone_core::client::download::MediaPart as CorePart;
use op_phone_core::client::library::{MediaRequest as CoreRequest, OriginalFile as CoreFile};
use op_phone_core::store::browse::{MonthCount as CoreMonth, Page};
use op_phone_core::wire::{AlbumRow, HdrKind, Media, PhotoRow};
use op_phone_core::wire_detail::{
    DetailMediaKind, PhotoDetail, PhotoHint as CoreHint, RedactBox, RedactKind, RedactStyle,
};
use op_phone_core::wire_hints::{HintKind as CoreHintKind, HintPayload as CorePayload};

use crate::hints::{HintKind, HintPayload, LabelScore, TextLine};

/// How a photo shows in the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum PhotoMedia {
    /// A still photo.
    Photo,
    /// A video.
    Video,
    /// A Live Photo.
    Live,
}

impl From<Media> for PhotoMedia {
    fn from(media: Media) -> Self {
        match media {
            Media::Photo => Self::Photo,
            Media::Video => Self::Video,
            Media::Live => Self::Live,
        }
    }
}

/// How a photo file carries HDR, as the server read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum PhotoHdr {
    /// Standard dynamic range (the server's `none`). Not named `None`: Swift reads `.none` of a
    /// `PhotoHdr?` as `Optional.none`.
    Sdr,
    /// An SDR picture with a gain map.
    GainMap,
    /// A PQ transfer characteristic.
    Pq,
    /// An HLG transfer characteristic.
    Hlg,
}

impl From<HdrKind> for PhotoHdr {
    fn from(kind: HdrKind) -> Self {
        match kind {
            HdrKind::Sdr => Self::Sdr,
            HdrKind::GainMap => Self::GainMap,
            HdrKind::Pq => Self::Pq,
            HdrKind::Hlg => Self::Hlg,
        }
    }
}

/// One photo of the phone's copy of the library (the server's `PhotoRow`).
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct Photo {
    /// The photo's id.
    pub image_id: String,
    /// Width over height after rotation.
    pub aspect: f64,
    /// The ThumbHash placeholder (base64), `None` until made; decode it with `decode_thumbhash`.
    pub thumbhash: Option<String>,
    /// Capture time on the wall clock where it was taken.
    pub taken_local: Option<String>,
    /// Capture time in UTC.
    pub taken_utc: Option<String>,
    /// Whether the person marked it a favourite.
    pub favourite: bool,
    /// Whether it shows in the timeline (false when archived).
    pub in_timeline: bool,
    /// Photo, video or Live Photo.
    pub media: PhotoMedia,
    /// A video's length in seconds.
    pub duration_s: Option<f64>,
    /// The stack the photo belongs to.
    pub stack_id: Option<String>,
    /// The stack's pick state of this photo.
    pub stack_pick: Option<String>,
    /// The badges the tile shows.
    pub badges: Vec<String>,
    /// The served alt text.
    pub alt: String,
    /// When the row last changed.
    pub updated: String,
    /// How the file carries HDR; `None` until the server has read the file.
    pub hdr_kind: Option<PhotoHdr>,
    /// Names the bytes of the photo's files; a new value means they were replaced.
    pub content_etag: Option<String>,
}

impl From<PhotoRow> for Photo {
    fn from(row: PhotoRow) -> Self {
        Self {
            image_id: row.image_id,
            aspect: row.aspect,
            thumbhash: row.thumbhash,
            taken_local: row.taken_local,
            taken_utc: row.taken_utc,
            favourite: row.favourite,
            in_timeline: row.in_timeline,
            media: row.media.into(),
            duration_s: row.duration_s,
            stack_id: row.stack_id,
            stack_pick: row.stack_pick,
            badges: row.badges,
            alt: row.alt,
            updated: row.updated,
            hdr_kind: row.hdr_kind.map(Into::into),
            content_etag: row.content_etag,
        }
    }
}

/// One album (the server's `AlbumRow`).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct Album {
    /// The album's id.
    pub album_id: String,
    /// The album's name.
    pub name: String,
    /// The photo that covers it.
    pub cover_image_id: Option<String>,
    /// How many photos it holds.
    pub count: i64,
    /// How its photos are ordered: `position`, `taken_asc` or `taken_desc`.
    pub sort: String,
    /// When the row last changed.
    pub updated: String,
}

impl From<AlbumRow> for Album {
    fn from(row: AlbumRow) -> Self {
        Self {
            album_id: row.album_id,
            name: row.name,
            cover_image_id: row.cover_image_id,
            count: row.count,
            sort: row.sort,
            updated: row.updated,
        }
    }
}

/// One month of the timeline.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct MonthCount {
    /// `YYYY-MM`, or empty for photos without a capture time.
    pub month: String,
    /// The photos of the month that show in the timeline.
    pub count: u64,
}

impl From<CoreMonth> for MonthCount {
    fn from(month: CoreMonth) -> Self {
        Self {
            month: month.month,
            count: month.count,
        }
    }
}

/// A page of photos; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct PhotoPage {
    /// The photos, in the read's order.
    pub photos: Vec<Photo>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<PhotoRow>> for PhotoPage {
    fn from(page: Page<PhotoRow>) -> Self {
        Self {
            photos: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// A page of albums; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AlbumPage {
    /// The albums, by name.
    pub albums: Vec<Album>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<AlbumRow>> for AlbumPage {
    fn from(page: Page<AlbumRow>) -> Self {
        Self {
            albums: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// What one change of the store touched.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoreChange {
    /// The change counter after this change; compare it with `Browse.version()`.
    pub version: u64,
    /// Photo rows changed.
    pub photos: bool,
    /// Album rows or memberships changed.
    pub albums: bool,
    /// The whole store was emptied: every view reloads.
    pub reset: bool,
    /// The photos the feed withdrew; their cached files are already gone.
    pub withdrawn: Vec<String>,
}

impl From<&CoreChange> for StoreChange {
    fn from(change: &CoreChange) -> Self {
        Self {
            version: change.version,
            photos: change.photos,
            albums: change.albums,
            reset: change.reset,
            withdrawn: change.withdrawn.clone(),
        }
    }
}

/// A decoded ThumbHash: RGBA8 pixels, not premultiplied, at most 32 pixels a side.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct Placeholder {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes: red, green, blue, alpha per pixel, row by row.
    pub rgba: Vec<u8>,
}

/// Which stored file of a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum MediaPart {
    /// The original file.
    Original,
    /// The motion clip of a Live Photo.
    Motion,
    /// The edited copy.
    Edited,
}

impl From<MediaPart> for CorePart {
    fn from(part: MediaPart) -> Self {
        match part {
            MediaPart::Original => Self::Original,
            MediaPart::Motion => Self::Motion,
            MediaPart::Edited => Self::Edited,
        }
    }
}

/// A stored original or member as a file on the phone.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct OriginalFile {
    /// The file's path (in the shell's caches folder, which the system may empty).
    pub path: String,
    /// Its size in bytes.
    pub size_bytes: u64,
    /// The `Content-Type` the server gave, when it is still known.
    pub content_type: Option<String>,
}

impl From<CoreFile> for OriginalFile {
    fn from(file: CoreFile) -> Self {
        Self {
            path: file.path.to_string_lossy().into_owned(),
            size_bytes: file.size_bytes,
            content_type: file.content_type,
        }
    }
}

/// One HTTP header.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct HttpHeader {
    /// The header's name.
    pub name: String,
    /// Its value.
    pub value: String,
}

/// What a media player needs to make the call itself.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct MediaRequest {
    /// The absolute URL (a `file://` URL in the stub).
    pub url: String,
    /// The headers to send with it.
    pub headers: Vec<HttpHeader>,
}

impl From<CoreRequest> for MediaRequest {
    fn from(request: CoreRequest) -> Self {
        Self {
            url: request.url,
            headers: request
                .headers
                .into_iter()
                .map(|(name, value)| HttpHeader { name, value })
                .collect(),
        }
    }
}

/// Told how far a download is. The core calls `progress` from the thread that is downloading, at
/// most once per MiB and at the end; an implementation must return at once and be safe to call
/// from any thread.
#[uniffi::export(foreign)]
pub trait TransferListener: Send + Sync {
    /// `done_bytes` are in the file; `total_bytes` is the whole size when the server said it.
    fn progress(&self, done_bytes: u64, total_bytes: Option<u64>);
}

/// Told when the store changed. The core calls `store_changed` on the thread that made the change,
/// after every lock is released, so an implementation may read the core inside the call; it must
/// only hop to its own main thread or dispatcher and return, and be safe to call from any thread.
#[uniffi::export(foreign)]
pub trait StoreObserver: Send + Sync {
    /// The store changed.
    fn store_changed(&self, change: StoreChange);
}

/// Whether a file is a photo or a video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum MediaKind {
    /// A still image file.
    Photo,
    /// A video file.
    Video,
}

impl From<DetailMediaKind> for MediaKind {
    fn from(kind: DetailMediaKind) -> Self {
        match kind {
            DetailMediaKind::Photo => Self::Photo,
            DetailMediaKind::Video => Self::Video,
        }
    }
}

/// An album a photo is in.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AlbumRef {
    /// The album's id.
    pub album_id: String,
    /// Its title.
    pub title: String,
}

/// A person on a photo.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct PhotoPerson {
    /// The person's id.
    pub person_id: String,
    /// Their name; `None` while unnamed.
    pub name: Option<String>,
    /// Their age when the photo was taken.
    pub age_years: Option<u32>,
}

/// How many of one class of object were found in a photo.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct ObjectCount {
    /// The class id.
    pub class_name: String,
    /// The name to show.
    pub display_name: String,
    /// How many.
    pub count: u32,
}

/// One other file of a photo.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct PhotoFile {
    /// What the file is: `motion`, `edited`, `recipe`, `raw`, `sidecar` or `subtitle`.
    pub role: String,
    /// The file's name.
    pub display_name: String,
    /// Its size in bytes.
    pub size_bytes: u64,
    /// The kind of file in words.
    pub format: String,
}

/// What a phone read in a photo, shown after the server's own values.
#[derive(Debug, Clone, uniffi::Record)]
pub struct PhotoHint {
    /// What the reading is.
    pub kind: HintKind,
    /// Served words for the kind.
    pub label: String,
    /// The phone that sent it; `None` when that phone is gone.
    pub device: Option<String>,
    /// The framework and OS version that made it.
    pub model: String,
    /// When the server stored it (UTC).
    pub at: String,
    /// The reading.
    pub payload: HintPayload,
}

/// What a box of the in-app display covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum CoverKind {
    /// A face.
    Face,
    /// A licence plate.
    Plate,
}

/// How a covered box is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum CoverStyle {
    /// A blur of the picture under the box.
    Blur,
    /// An opaque fill.
    Cover,
}

/// One box of a picture to blur or cover, as the server named it (`RedactBox`): normalized corners
/// inside the frame, already grown by the server.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct CoverBox {
    /// What the box covers.
    pub kind: CoverKind,
    /// How to draw it.
    pub style: CoverStyle,
    /// Normalized left edge.
    pub x1: f64,
    /// Normalized top edge.
    pub y1: f64,
    /// Normalized right edge.
    pub x2: f64,
    /// Normalized bottom edge.
    pub y2: f64,
}

impl From<RedactBox> for CoverBox {
    /// A box that does not hold four numbers is covered whole and opaque: the picture is never
    /// shown for a box the phone cannot place.
    fn from(served: RedactBox) -> Self {
        let kind = match served.kind {
            RedactKind::Face => CoverKind::Face,
            RedactKind::Plate => CoverKind::Plate,
        };
        let (style, [x1, y1, x2, y2]) = match <[f64; 4]>::try_from(served.r#box) {
            Ok(corners) => (
                match served.style {
                    RedactStyle::Blur => CoverStyle::Blur,
                    RedactStyle::Cover => CoverStyle::Cover,
                },
                corners,
            ),
            Err(_) => (CoverStyle::Cover, [0.0, 0.0, 1.0, 1.0]),
        };
        Self {
            kind,
            style,
            x1,
            y1,
            x2,
            y2,
        }
    }
}

/// What to draw over one grid cell's thumbnail, as the core read it for the photo.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct CellCover {
    /// The photo.
    pub image_id: String,
    /// The boxes to blur or cover; empty under `show`.
    pub redact: Vec<CoverBox>,
    /// True while the boxes are not all known (or nothing could be asked): the whole picture is
    /// replaced by a placeholder.
    pub redact_pending: bool,
}

impl From<(String, CoreCover)> for CellCover {
    fn from((image_id, cover): (String, CoreCover)) -> Self {
        Self {
            image_id,
            redact: cover.boxes.into_iter().map(Into::into).collect(),
            redact_pending: cover.pending,
        }
    }
}

/// What the info sheet shows of one photo (a subset of the server's `PhotoDetail`).
#[derive(Debug, Clone, uniffi::Record)]
pub struct PhotoInfo {
    /// The photo's id.
    pub image_id: String,
    /// The original file's name.
    pub file_name: String,
    /// The original file's size in bytes.
    pub file_size_bytes: u64,
    /// The kind of the original file in words: JPEG, HEIC, CR2.
    pub file_format: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Photo, or video for a video file.
    pub media_kind: MediaKind,
    /// `equirectangular` for a 360-degree photo.
    pub panorama: Option<String>,
    /// Why the clip of a motion photo was not taken out of the file.
    pub motion_note: Option<String>,
    /// How the file carries HDR; `None` until the photo has been read.
    pub hdr_kind: Option<PhotoHdr>,
    /// Served words for the HDR kind.
    pub hdr_label: Option<String>,
    /// The photo's title.
    pub title: Option<String>,
    /// The photo's caption.
    pub caption: Option<String>,
    /// Keyword paths.
    pub keywords: Vec<String>,
    /// Wall-clock capture time.
    pub taken_local: Option<String>,
    /// Capture time in UTC.
    pub taken_utc: Option<String>,
    /// Minutes east of UTC where it was taken.
    pub offset_minutes: Option<i32>,
    /// The camera's make.
    pub camera_make: Option<String>,
    /// The camera's model.
    pub camera_model: Option<String>,
    /// The lens.
    pub lens_model: Option<String>,
    /// Focal length in millimetres.
    pub focal_length_mm: Option<f64>,
    /// Focal length as on a 35 mm camera.
    pub focal_length_35mm: Option<f64>,
    /// Where it was taken, in words.
    pub place_label: Option<String>,
    /// The albums it is in.
    pub albums: Vec<AlbumRef>,
    /// The people on it.
    pub people: Vec<PhotoPerson>,
    /// The objects found.
    pub objects: Vec<ObjectCount>,
    /// Its other files.
    pub files: Vec<PhotoFile>,
    /// The text read in it; `None` while the text has not been read.
    pub text_ocr: Option<String>,
    /// Whether it is a favourite.
    pub favourite: bool,
    /// What phones read in it.
    pub phone_hints: Vec<PhotoHint>,
    /// The boxes the picture is drawn over with while the in-app display action of faces or plates
    /// is `blur` or `hide`; empty under `show`.
    pub redact: Vec<CoverBox>,
    /// True while the analysis that finds the boxes has not settled: show a placeholder, never
    /// the picture.
    pub redact_pending: bool,
    /// True while faces are covered: `people` is empty.
    pub faces_hidden: bool,
}

fn hint_kind(kind: CoreHintKind) -> HintKind {
    match kind {
        CoreHintKind::Text => HintKind::Text,
        CoreHintKind::Labels => HintKind::Labels,
        CoreHintKind::Quality => HintKind::Quality,
        CoreHintKind::Aesthetics => HintKind::Aesthetics,
    }
}

fn hint_payload(payload: CorePayload) -> HintPayload {
    match payload {
        CorePayload::Text(text) => HintPayload::Text {
            lines: text
                .lines
                .into_iter()
                .map(|line| TextLine {
                    text: line.text,
                    x1: line.bounds[0],
                    y1: line.bounds[1],
                    x2: line.bounds[2],
                    y2: line.bounds[3],
                    confidence: line.confidence,
                })
                .collect(),
        },
        CorePayload::Labels(labels) => HintPayload::Labels {
            labels: labels
                .labels
                .into_iter()
                .map(|l| LabelScore {
                    label: l.label,
                    confidence: l.confidence,
                })
                .collect(),
        },
        CorePayload::Score(score) => HintPayload::Score {
            name: score.name,
            value: score.value,
        },
    }
}

impl From<CoreHint> for PhotoHint {
    fn from(hint: CoreHint) -> Self {
        Self {
            kind: hint_kind(hint.kind),
            label: hint.label,
            device: hint.device,
            model: hint.model,
            at: hint.at,
            payload: hint_payload(hint.payload),
        }
    }
}

impl From<PhotoDetail> for PhotoInfo {
    fn from(detail: PhotoDetail) -> Self {
        let people = detail.visible_people().to_vec();
        let text_ocr = detail.text.available.then_some(detail.text.ocr);
        Self {
            image_id: detail.image_id,
            file_name: detail.file_name,
            file_size_bytes: detail.file_size_bytes,
            file_format: detail.file_format,
            width: detail.width,
            height: detail.height,
            media_kind: detail.media_kind.into(),
            panorama: detail.panorama,
            motion_note: detail.motion.map(|motion| motion.note),
            hdr_kind: detail.hdr_kind.map(Into::into),
            hdr_label: detail.hdr_label,
            title: detail.title,
            caption: detail.caption,
            keywords: detail.keywords,
            taken_local: detail.capture.taken_local,
            taken_utc: detail.capture.taken_utc,
            offset_minutes: detail.capture.offset_minutes,
            camera_make: detail.capture.camera_make,
            camera_model: detail.capture.camera_model,
            lens_model: detail.capture.lens_model,
            focal_length_mm: detail.capture.focal_length_mm,
            focal_length_35mm: detail.capture.focal_length_35mm,
            place_label: detail.place.map(|place| place.label),
            albums: detail
                .albums
                .into_iter()
                .map(|a| AlbumRef {
                    album_id: a.album_id,
                    title: a.title,
                })
                .collect(),
            people: people
                .into_iter()
                .map(|p| PhotoPerson {
                    person_id: p.person_id,
                    name: p.name,
                    age_years: p.age_years,
                })
                .collect(),
            objects: detail
                .objects
                .into_iter()
                .map(|o| ObjectCount {
                    display_name: if o.display_name.is_empty() {
                        o.class_name.clone()
                    } else {
                        o.display_name
                    },
                    class_name: o.class_name,
                    count: o.count,
                })
                .collect(),
            files: detail
                .files
                .into_iter()
                .map(|f| PhotoFile {
                    role: f.role,
                    display_name: f.display_name,
                    size_bytes: f.size_bytes,
                    format: f.format,
                })
                .collect(),
            text_ocr,
            favourite: detail.annotations.favourite,
            phone_hints: detail.phone_hints.into_iter().map(Into::into).collect(),
            redact: detail.redact.into_iter().map(Into::into).collect(),
            redact_pending: detail.redact_pending,
            faces_hidden: detail.faces_hidden,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detail(redact: &serde_json::Value, pending: bool, faces_hidden: bool) -> PhotoDetail {
        serde_json::from_value(serde_json::json!({
            "image_id": "p1", "file_name": "a.jpg", "file_size_bytes": 1, "file_format": "JPEG",
            "width": 4, "height": 3, "capture": {}, "place": null, "objects": [],
            "text": {"ocr": "", "available": false, "failure": null, "retry_scope": null},
            "title": null, "caption": null, "keywords": [], "albums": [],
            "annotations": {"favourite": false}, "people": [], "files": [], "panorama": null,
            "media_kind": "photo", "motion": null, "hdr_kind": null, "hdr_label": null,
            "phone_hints": [], "redact": redact, "redact_pending": pending,
            "faces_hidden": faces_hidden,
        }))
        .expect("a detail of the wire shape")
    }

    #[test]
    fn the_served_boxes_pending_flag_and_hidden_faces_reach_the_info() {
        let served = serde_json::json!([
            {"kind": "face", "style": "blur", "box": [0.1, 0.2, 0.3, 0.4]},
            {"kind": "plate", "style": "cover", "box": [0.5, 0.6, 0.7, 0.8]},
        ]);

        let info = PhotoInfo::from(detail(&served, true, true));

        assert_eq!(
            info.redact,
            [
                CoverBox {
                    kind: CoverKind::Face,
                    style: CoverStyle::Blur,
                    x1: 0.1,
                    y1: 0.2,
                    x2: 0.3,
                    y2: 0.4,
                },
                CoverBox {
                    kind: CoverKind::Plate,
                    style: CoverStyle::Cover,
                    x1: 0.5,
                    y1: 0.6,
                    x2: 0.7,
                    y2: 0.8,
                },
            ]
        );
        assert!(info.redact_pending && info.faces_hidden);
    }

    #[test]
    fn a_detail_with_nothing_covered_has_no_boxes_and_is_not_pending() {
        let info = PhotoInfo::from(detail(&serde_json::json!([]), false, false));

        assert!(info.redact.is_empty());
        assert!(!info.redact_pending && !info.faces_hidden);
    }

    #[test]
    fn a_box_the_phone_cannot_place_covers_the_whole_picture_opaque() {
        let served = serde_json::json!([{"kind": "face", "style": "blur", "box": [0.1, 0.2]}]);

        let info = PhotoInfo::from(detail(&served, false, false));

        assert_eq!(
            info.redact,
            [CoverBox {
                kind: CoverKind::Face,
                style: CoverStyle::Cover,
                x1: 0.0,
                y1: 0.0,
                x2: 1.0,
                y2: 1.0,
            }]
        );
    }

    #[test]
    fn a_cover_with_a_box_the_phone_cannot_place_is_covered_whole_and_opaque() {
        let served = RedactBox {
            kind: RedactKind::Plate,
            style: RedactStyle::Blur,
            r#box: vec![0.1],
        };
        let cell = CellCover::from((
            "p1".to_owned(),
            CoreCover {
                boxes: vec![served],
                pending: false,
            },
        ));

        assert_eq!(cell.image_id, "p1");
        assert!(!cell.redact_pending);
        assert_eq!(cell.redact[0].style, CoverStyle::Cover);
        assert_eq!((cell.redact[0].x2, cell.redact[0].y2), (1.0, 1.0));
    }

    #[test]
    fn a_whole_cover_is_pending_with_no_boxes() {
        let cell = CellCover::from(("p1".to_owned(), CoreCover::whole()));

        assert!(cell.redact_pending && cell.redact.is_empty());
    }
}
