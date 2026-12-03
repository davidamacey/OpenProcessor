//! The records and enums of the browse object: photos, albums, pages and the change signal.
//!
//! The names follow the server contract (`PhotoRow`, `AlbumRow`); each conversion is a `From`, so a
//! field added to the core cannot be forgotten silently.

use op_phone_core::changes::StoreChange as CoreChange;
use op_phone_core::store::browse::{MonthCount as CoreMonth, Page};
use op_phone_core::wire::{AlbumRow, HdrKind, Media, PhotoRow};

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
        }
    }
}

/// One album (the server's `AlbumRow`).
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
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
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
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

/// Told when the store changed. The core calls `store_changed` on the thread that made the change,
/// after every lock is released, so an implementation may read the core inside the call; it must
/// only hop to its own main thread or dispatcher and return, and be safe to call from any thread.
#[uniffi::export(foreign)]
pub trait StoreObserver: Send + Sync {
    /// The store changed.
    fn store_changed(&self, change: StoreChange);
}
