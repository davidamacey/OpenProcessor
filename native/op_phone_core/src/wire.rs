//! The wire types the phone reads and sends: the sync feed (`INTERFACE.md` section 5) and the
//! backup check and verify calls (section 8), named and shaped as the models of
//! `src/schemas/curation/phone.py` (lane W16).
//!
//! Unknown fields are ignored only inside the rows of a [`SyncLine`] (a newer server may add a
//! field to a row without breaking an older app); every other model refuses them, so a server
//! change is seen by the contract test and not silently dropped. The contract test
//! (`src/wire_contract.rs`) compares every type here with the generated contract.

use serde::{Deserialize, Serialize};

/// The line type and feed kind of a photo row.
pub const KIND_PHOTO: &str = "photo.v1";
/// The feed kind of an album row.
pub const KIND_ALBUM: &str = "album.v1";
/// The feed kind of an album member row.
pub const KIND_ALBUM_MEMBER: &str = "album_member.v1";

/// What the phone asks of `POST .../phone/sync/stream`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SyncStreamRequest {
    /// The device's id.
    pub device_id: String,
    /// The kinds wanted, in the order the feed sends them.
    pub kinds: Vec<String>,
    /// True to ask for a full resync.
    pub reset: bool,
}

/// What the phone posts to `POST .../phone/sync/ack`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SyncAckRequest {
    /// The device's id.
    pub device_id: String,
    /// The last ack of each kind that was stored.
    pub acks: Vec<String>,
}

/// What the phone sends to `DELETE .../phone/sync/ack`: drop these kinds' checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SyncResetRequest {
    /// The device's id.
    pub device_id: String,
    /// The kinds whose checkpoints are dropped.
    pub kinds: Vec<String>,
}

/// How a photo shows in the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum Media {
    /// A still photo.
    Photo,
    /// A video.
    Video,
    /// A Live Photo.
    Live,
}

impl Media {
    /// The word stored and sent.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Video => "video",
            Self::Live => "live",
        }
    }
}

/// One photo the person may see (the feed's `photo.v1` data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoRow {
    /// The photo's wire id.
    pub image_id: String,
    /// Width over height after rotation.
    pub aspect: f64,
    /// The ThumbHash placeholder, null until made.
    pub thumbhash: Option<String>,
    /// Capture time on the wall clock where it was taken.
    pub taken_local: Option<String>,
    /// Capture time in UTC.
    pub taken_utc: Option<String>,
    /// Whether the person marked it a favourite.
    pub favourite: bool,
    /// Whether it shows in the timeline.
    pub in_timeline: bool,
    /// Photo, video or Live Photo.
    pub media: Media,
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
}

/// One album (the feed's `album.v1` data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AlbumRow {
    /// The album's wire id.
    pub album_id: String,
    /// The album's name.
    pub name: String,
    /// The photo that covers it.
    pub cover_image_id: Option<String>,
    /// How many photos it holds.
    pub count: i64,
    /// The sort word the web page serves.
    pub sort: String,
    /// When the row last changed.
    pub updated: String,
}

/// One photo in one album (the feed's `album_member.v1` data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AlbumMemberRow {
    /// The album.
    pub album_id: String,
    /// The photo.
    pub image_id: String,
    /// Where the photo sits in the album.
    pub position: f64,
}

/// The data of `photo.delete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoDeleteData {
    /// The photo that left the phone's view.
    pub image_id: String,
}

/// The data of `album.delete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AlbumDeleteData {
    /// The album that left the phone's view.
    pub album_id: String,
}

/// The data of `album_member.delete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AlbumMemberDeleteData {
    /// The album.
    pub album_id: String,
    /// The photo removed from it.
    pub image_id: String,
}

/// The data of `sync.reset.v1`: nothing.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ResetData {}

/// The data of `sync.complete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct CompleteData {
    /// The horizon every kind reached.
    pub horizon: String,
}

/// One line of the feed, tagged by `type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(tag = "type")]
pub enum SyncLine {
    /// A photo to store.
    #[serde(rename = "photo.v1")]
    Photo {
        /// The row.
        data: PhotoRow,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// A photo to remove.
    #[serde(rename = "photo.delete.v1")]
    PhotoDelete {
        /// What to remove.
        data: PhotoDeleteData,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// An album to store.
    #[serde(rename = "album.v1")]
    Album {
        /// The row.
        data: AlbumRow,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// An album to remove.
    #[serde(rename = "album.delete.v1")]
    AlbumDelete {
        /// What to remove.
        data: AlbumDeleteData,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// An album membership to store.
    #[serde(rename = "album_member.v1")]
    AlbumMember {
        /// The row.
        data: AlbumMemberRow,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// An album membership to remove.
    #[serde(rename = "album_member.delete.v1")]
    AlbumMemberDelete {
        /// What to remove.
        data: AlbumMemberDeleteData,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// Clear the store and start again (the only line of its stream).
    #[serde(rename = "sync.reset.v1")]
    Reset {
        /// Nothing.
        data: ResetData,
    },
    /// Every kind reached the horizon.
    #[serde(rename = "sync.complete.v1")]
    Complete {
        /// The horizon.
        data: CompleteData,
        /// The checkpoint of the first kind at the horizon.
        ack: String,
        /// One checkpoint per kind at the horizon.
        #[serde(default)]
        acks: Vec<String>,
    },
}

/// One local resource the phone asks the library about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BackupCheckItem {
    /// The app's reference for the resource.
    #[serde(rename = "ref")]
    pub item_ref: String,
    /// The image id the core computed.
    pub image_id: String,
}

/// What the phone posts to `POST .../phone/backup/check` (at most 1,000 items).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BackupCheckRequest {
    /// The device's id.
    pub device_id: String,
    /// The resources.
    pub items: Vec<BackupCheckItem>,
}

/// Whether the library holds an image id (a plan, never a proof).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Presence {
    /// The library holds it.
    Present,
    /// The library does not hold it.
    Absent,
}

/// The library's answer for one checked item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BackupCheckResult {
    /// The reference the phone sent.
    #[serde(rename = "ref")]
    pub item_ref: String,
    /// Present or absent.
    pub state: Presence,
}

/// The answer of `POST .../phone/backup/check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BackupCheckAnswer {
    /// One result per item sent.
    pub items: Vec<BackupCheckResult>,
}

/// One resource to verify byte for byte.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VerifyItem {
    /// The app's reference for the resource.
    #[serde(rename = "ref")]
    pub item_ref: String,
    /// The image id the core computed.
    pub image_id: String,
    /// The SHA-256 of the whole file, in hex.
    pub sha256: String,
}

/// What the phone posts to `POST .../phone/backup/verify` (at most 500 items).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VerifyRequest {
    /// The device's id.
    pub device_id: String,
    /// The resources.
    pub items: Vec<VerifyItem>,
}

/// What verify found for one item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum VerifyState {
    /// The photo exists, its SHA-256 equals and the stored file is there.
    Kept,
    /// The library has no such photo.
    Missing,
    /// The library has a photo of that id with other bytes.
    Different,
    /// The photo exists but its file is not stored.
    NotStored,
}

/// The library's answer for one verified item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VerifyResult {
    /// The reference the phone sent.
    #[serde(rename = "ref")]
    pub item_ref: String,
    /// What was found.
    pub state: VerifyState,
}

/// The answer of `POST .../phone/backup/verify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VerifyAnswer {
    /// One result per item sent.
    pub items: Vec<VerifyResult>,
}
