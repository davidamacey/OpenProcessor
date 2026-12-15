//! The wire types the phone reads and sends: the sync feed (`INTERFACE.md` section 5) and the
//! backup check and verify calls (section 8), named and shaped as the models of
//! `src/schemas/curation/phone.py` (lane W16).
//!
//! Unknown fields are ignored only inside the rows of a [`SyncLine`] (a newer server may add a
//! field to a row without breaking an older app); every other model refuses them, so a server
//! change is seen by the contract test and not silently dropped. The contract test
//! (`src/wire_contract.rs`) compares every type here with the generated contract.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::wire_shared::{
    KIND_SHARED_ALBUM, KIND_SHARED_ALBUM_MEMBER, SharedAlbumGone, SharedAlbumMemberGone,
    SharedAlbumMemberRow, SharedAlbumRow, SharedAlbumSet,
};

/// The line type and feed kind of a photo row.
pub const KIND_PHOTO: &str = "photo.v2";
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
    /// True to ask for a full resync (the contract's default is false).
    #[serde(default)]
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

/// How a photo file carries HDR, as the server read it (`none` when it does not).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum HdrKind {
    /// Standard dynamic range.
    #[serde(rename = "none")]
    Sdr,
    /// An SDR picture with a gain map (Apple, Ultra HDR, ISO 21496-1).
    GainMap,
    /// A PQ transfer characteristic (HDR10 stills).
    Pq,
    /// An HLG transfer characteristic.
    Hlg,
}

impl HdrKind {
    /// The word stored and sent.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sdr => "none",
            Self::GainMap => "gain_map",
            Self::Pq => "pq",
            Self::Hlg => "hlg",
        }
    }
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

/// One photo the person may see (the feed's `photo.v2` data).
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
    /// `none`, or how the file carries HDR; null until the server has read the file.
    pub hdr_kind: Option<HdrKind>,
    /// Names the bytes of the photo's files; a changed value means the files were replaced, so the
    /// cached ones are stale. Null until the server has read the file.
    pub content_etag: Option<String>,
}

/// One album (the feed's `album.v1` data).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

/// The data of `photo.delete.v2`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoGone {
    /// The photo that left the phone's view.
    pub image_id: String,
}

/// The data of `album.delete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AlbumGone {
    /// The album that left the phone's view.
    pub album_id: String,
}

/// The data of `album_member.delete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AlbumMemberGone {
    /// The album.
    pub album_id: String,
    /// The photo removed from it.
    pub image_id: String,
}

/// The data of `sync.reset.v1`. The reason is a word the app stores and shows, never branches on
/// (`requested`, `ahead`, `pruned`, `kind_changed` today), so a new reason cannot stop the feed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ResetData {
    /// Why the store must be cleared.
    pub reason: String,
}

/// The data of `sync.complete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct CompleteData {
    /// The horizon every kind reached.
    pub horizon: String,
    /// One checkpoint per requested kind, at the horizon, in the order requested.
    pub acks: Vec<String>,
}

/// One line of the feed, tagged by `type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(tag = "type")]
pub enum SyncLine {
    /// A photo to store.
    #[serde(rename = "photo.v2")]
    Photo {
        /// The row.
        data: PhotoRow,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// A photo to remove.
    #[serde(rename = "photo.delete.v2")]
    PhotoDelete {
        /// What to remove.
        data: PhotoGone,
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
        data: AlbumGone,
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
        data: AlbumMemberGone,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// A shared album to store (read-only).
    #[serde(rename = "shared_album.v1")]
    SharedAlbum {
        /// The row.
        data: SharedAlbumRow,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// A shared album to remove.
    #[serde(rename = "shared_album.delete.v1")]
    SharedAlbumDelete {
        /// What to remove.
        data: SharedAlbumGone,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// A photo of a shared album to store.
    #[serde(rename = "shared_album_member.v1")]
    SharedAlbumMember {
        /// The row.
        data: SharedAlbumMemberRow,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// A photo to take out of a shared album.
    #[serde(rename = "shared_album_member.delete.v1")]
    SharedAlbumMemberDelete {
        /// What to remove.
        data: SharedAlbumMemberGone,
        /// Where this line sits in the feed.
        ack: String,
    },
    /// Every share readable now, sent first on a stream that asks for a shared kind; it carries no
    /// ack, being a snapshot and not a position.
    #[serde(rename = "shared_album.set.v1")]
    SharedAlbumSnapshot {
        /// The shares.
        data: SharedAlbumSet,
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
        /// The checkpoint of the first requested kind at the horizon.
        ack: String,
    },
}

/// One local resource the phone asks the library about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CheckItem {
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
    pub items: Vec<CheckItem>,
}

/// Whether the library holds an image id (a plan, never a proof).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BackupPresence {
    /// The library holds it.
    Present,
    /// The library does not hold it.
    Absent,
}

/// The library's answer for one checked item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CheckResult {
    /// The reference the phone sent.
    #[serde(rename = "ref")]
    pub item_ref: String,
    /// Present or absent.
    pub state: BackupPresence,
}

/// The answer of `POST .../phone/backup/check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BackupCheckAnswer {
    /// One result per item sent.
    pub items: Vec<CheckResult>,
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
pub enum VerifyResult {
    /// The photo exists, its SHA-256 equals and the stored file is there.
    Kept,
    /// The library has no such photo.
    Missing,
    /// The library has a photo of that id with other bytes.
    Different,
    /// The photo exists but its file is not stored: the server could not store it, and says why in
    /// `reason`.
    NotStored,
    /// The server holds the bytes safely and has not finished with them: do not upload again, do
    /// not delete anything, ask again after `recheck_after_s`.
    Processing,
}

/// The library's answer for one verified item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VerifyOutcome {
    /// The reference the phone sent.
    #[serde(rename = "ref")]
    pub item_ref: String,
    /// What was found.
    pub result: VerifyResult,
    /// The served sentence for `not_stored`, and for `processing` while the server is held up (its
    /// photo engine is down, its database busy); otherwise null.
    pub reason: Option<String>,
}

/// The answer of `POST .../phone/backup/verify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VerifyAnswer {
    /// One result per item sent.
    pub items: Vec<VerifyOutcome>,
    /// Seconds to wait before verifying again; null when no item is `processing`.
    pub recheck_after_s: Option<u32>,
}

/// The platform a device runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    /// An iPhone.
    Ios,
    /// An Android phone.
    Android,
}

/// Where a backup pass stands on the phone, as the device report tells the server.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum PassState {
    /// Nothing is being sent and nothing was deferred.
    #[default]
    Idle,
    /// A pass runs, or uploads are in flight.
    Running,
    /// Work waits and nothing is sending: the system deferred it.
    Deferred,
}

/// One switch the app reports about itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum SettingValue {
    /// An on/off switch.
    Flag(bool),
    /// A number.
    Number(i64),
    /// A short word.
    Word(String),
}

/// What `GET .../phone/config` serves once the phone is connected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneConfig {
    /// Where uploads go; never the request's own host.
    pub upload_base_url: String,
    /// The largest file the server takes, in bytes.
    pub upload_max_bytes: u64,
    /// The most items one check call may carry.
    pub check_max_items: u32,
    /// The most items one verify call may carry.
    pub verify_max_items: u32,
    /// The feed kinds served (a free word list: the app asks for the kinds it knows).
    pub feed_kinds: Vec<String>,
    /// Marks of one kind in a feed page.
    pub page_size: u32,
    /// The default size cap of the picture cache, in bytes.
    pub cache_cap_default_bytes: u64,
    /// The served sentence of each refusal code the app shows.
    pub refusals: BTreeMap<String, String>,
    /// Whether the server keeps what a phone read in its photos; false: the app reads nothing.
    pub hints: bool,
    /// The kinds of reading the library keeps now: the app reads and sends only these.
    pub hint_kinds: Vec<crate::wire_hints::HintKind>,
    /// Whether the server takes title drafts from phones; false: the app drafts nothing.
    pub title_drafts: bool,
}

/// What `GET .../phone/connect` serves for the QR code.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneConnect {
    /// The server's public address.
    pub server_url: String,
    /// The library slug.
    pub library: String,
    /// The base64 SHA-256 of the public key of the certificate the web app serves; present while the
    /// install uses its own certificate authority, so the app trusts exactly this key for this server.
    pub pin: Option<String>,
}

/// The answer of the web page's device-connect call: where the page sends the person.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeviceConnectAnswer {
    /// The app's URL with the one-time code.
    pub redirect: String,
}

/// What the web page posts to `POST /curation/account/devices/connect` (the app builds the query
/// of the connect page from the same fields, so it holds the type).
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeviceConnectRequest {
    /// The device's name.
    pub device_name: String,
    /// The platform.
    pub platform: Platform,
    /// Base64url of the SHA-256 of the code verifier (RFC 7636, S256).
    pub challenge: String,
    /// The app's own value, returned as it was.
    pub state: String,
    /// The library slug.
    pub project: String,
}

/// What the app posts to `POST /curation/auth/device/token`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeviceTokenRequest {
    /// The one-time code from the redirect.
    pub code: String,
    /// The verifier whose SHA-256 is the challenge (RFC 7636 section 4.1).
    pub code_verifier: String,
}

/// What the app posts to `POST /curation/auth/device/pairing/preview`: the code read from the QR code
/// the signed-in computer shows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DevicePairingCode {
    /// The code read from the QR code.
    pub code: String,
}

/// What the phone shows before it asks to join: whose account and which library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DevicePairingPreview {
    /// The account's display name, or its email when it has none.
    pub account: String,
    /// The library's display name.
    pub library: String,
    /// The library slug.
    pub project: String,
}

/// What the app posts to `POST /curation/auth/device/pairing/claim`: it names itself and binds its
/// PKCE challenge (RFC 7636, S256); the computer then approves or turns it away.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DevicePairingClaim {
    /// The code read from the QR code.
    pub code: String,
    /// The device's name, shown on the computer.
    pub device_name: String,
    /// The platform.
    pub platform: Platform,
    /// Base64url of the SHA-256 of the app's code verifier.
    pub challenge: String,
}

/// What the app reports with `PUT .../phone/devices/{device_id}` after a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeviceReport {
    /// The device's name.
    pub name: String,
    /// The platform.
    pub platform: Platform,
    /// The operating system's version.
    pub os_version: String,
    /// The app's version.
    pub app_version: String,
    /// Resources the server holds, verified.
    pub backed_up: u32,
    /// Resources still to upload.
    pub waiting: u32,
    /// Resources whose upload keeps failing.
    pub failed: u32,
    /// When the last run finished (UTC).
    #[serde(default)]
    pub last_backup_at: Option<String>,
    /// The last error, at most 500 characters.
    #[serde(default)]
    pub last_error: Option<String>,
    /// The switches the app reports.
    #[serde(default)]
    pub settings: BTreeMap<String, SettingValue>,
    /// Uploads the phone's own session carries now.
    #[serde(default)]
    pub in_flight: u32,
    /// Files handed to the session in the round under way: "N of M" is `pass_total - in_flight` of
    /// `pass_total`.
    #[serde(default)]
    pub pass_total: u32,
    /// Where the pass stands.
    #[serde(default)]
    pub pass_state: PassState,
    /// When the round under way started (UTC).
    #[serde(default)]
    pub pass_started_at: Option<String>,
}

/// One phone of the library, as the server lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneDevice {
    /// The device's id.
    pub device_id: String,
    /// The device's name.
    pub name: String,
    /// The platform.
    pub platform: Platform,
    /// The operating system's version.
    pub os_version: String,
    /// The app's version.
    pub app_version: String,
    /// When the device was first seen (UTC).
    pub created_at: String,
    /// When the device last called (UTC).
    pub last_seen_at: String,
    /// When the last run finished (UTC).
    pub last_backup_at: Option<String>,
    /// Resources the server holds, verified.
    pub backed_up: u32,
    /// Resources still to upload.
    pub waiting: u32,
    /// Resources whose upload keeps failing.
    pub failed: u32,
    /// Uploads of this device the server holds and is still working on (queued, waiting for their
    /// original, or being processed), counted by the server.
    pub processing: u32,
    /// The latest sentence that says why that work is held up; null when it is moving.
    pub processing_note: Option<String>,
    /// Uploads of this device the server could not store, counted by the server.
    pub not_stored: u32,
    /// The latest sentence that says why a file was not stored.
    pub not_stored_note: Option<String>,
    /// The last error.
    pub last_error: Option<String>,
    /// The switches the app reported.
    pub settings: BTreeMap<String, SettingValue>,
    /// The state word (`backed_up`, `processing`, `waiting`, `failing`, `not_seen`); shown, never
    /// branched on.
    pub state: String,
    /// The served words of the state.
    pub state_label: String,
    /// The phone's pass as it last reported it (`idle`, `running`, `deferred`); shown, never branched on.
    pub pass_state: String,
    /// Uploads of the running pass not finished yet.
    pub in_flight: u32,
    /// The resources the running pass was asked to send.
    pub pass_total: u32,
    /// When the running pass began.
    pub pass_started_at: Option<String>,
}

/// The sentences the Phones page and its two dialogs show beyond a phone's own state words.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneScreenWords {
    /// What forgetting a phone does, shown in the forget question.
    pub forget_body: String,
    /// The line above the connect code.
    pub connect_help: String,
    /// The line under the code, for typing it in the app.
    pub connect_copy_help: String,
}

/// What `GET .../phone/devices` answers.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneDevices {
    /// The page's devices, most recently seen first.
    pub devices: Vec<PhoneDevice>,
    /// The sentences the Phones page shows; the page decides none of them.
    pub words: PhoneScreenWords,
    /// Seconds the feed is held back by a transaction left open on the server; 0 when none.
    pub feed_lag_s: u32,
    /// Served when the feed is held back.
    pub feed_sentence: Option<String>,
    /// Pass as `cursor` for the next page.
    pub next_cursor: Option<String>,
    /// The count of devices.
    pub total: i64,
    /// The count stopped at its cap.
    #[serde(default)]
    pub total_capped: bool,
    /// The count was not computed.
    #[serde(default)]
    pub total_unknown: bool,
}

/// What the front's `adopt_upload` takes: the server's internal hand-off, never sent by a phone.
/// Named as `AdoptRequest` of `src/schemas/curation/phone.py`, which is not in a generated
/// contract (it is outside `WIRE_MODELS`), so the contract test does not compare it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdoptRequest {
    /// The library's key.
    pub project_key: i64,
    /// The finished upload's path.
    pub path: String,
    /// The SHA-256 the sender declared.
    pub expect_sha256: String,
}

/// What the front's `adopt_upload` answers (see [`AdoptRequest`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdoptAnswer {
    /// Where the file now is in the landing folder.
    pub landing_key: String,
    /// The SHA-256 the front computed.
    pub sha256: String,
    /// The imohash the front computed.
    pub imohash: String,
    /// The size in bytes.
    pub size: u64,
}

/// The most items one import batch carries (`MAX_IMPORT_ITEMS` of `library_tidy.py`).
pub const MAX_IMPORT_ITEMS: usize = 500;

/// One photo of a `phone` import batch: what PhotoKit knows beyond the file. A field left out was
/// not in the source and is never compared or written by the server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ImportItem {
    /// What the item describes (`photo` here).
    #[serde(default = "photo_subject")]
    pub subject_kind: String,
    /// The source's own id: `"<device_id>/<local ref>"`.
    pub source_ref: String,
    /// The image id of the uploaded original.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_id: Option<String>,
    /// Album title or name (not used for a photo).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The wall clock of the photo, ISO date-time, no zone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taken_local: Option<String>,
    /// The UTC offset of `taken_local` in minutes, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_minutes: Option<i32>,
    /// The instant in UTC, with `Z`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taken_utc: Option<String>,
    /// Album `source_ref`s the photo is in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub albums: Option<Vec<String>>,
    /// Whether the person marked it a favourite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub favourite: Option<bool>,
    /// Whether the person archived it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archived: Option<bool>,
    /// The caption.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Latitude in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    /// Longitude in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    /// Altitude in metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub altitude_m: Option<f64>,
    /// The source guessed the position.
    #[serde(default)]
    pub place_is_estimate: bool,
}

fn photo_subject() -> String {
    "photo".to_owned()
}

/// What the phone posts to `POST .../imports/phone/batch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ImportBatchRequest {
    /// The photos (at most [`MAX_IMPORT_ITEMS`]).
    pub items: Vec<ImportItem>,
}

/// What one batch did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ImportBatchResult {
    /// Items in the batch.
    pub n_items: u32,
    /// Items with at least one claim written.
    pub written: u32,
    /// Items whose values were already imported.
    pub unchanged: u32,
    /// Items where a person's change on the server stands.
    pub kept_person_change: u32,
    /// Items refused.
    pub refused: u32,
    /// Photos whose time was written with no time zone.
    pub no_zone: u32,
    /// One served sentence per refused item.
    pub refusals: Vec<String>,
    /// The operation, null when none was written.
    pub op_id: Option<String>,
    /// The served summary.
    pub sentence: String,
}

/// The feed kinds this version of the app reads, in the order it wants them (albums after the
/// photos they hold).
pub const APP_KINDS: [&str; 5] = [
    KIND_PHOTO,
    KIND_ALBUM,
    KIND_ALBUM_MEMBER,
    KIND_SHARED_ALBUM,
    KIND_SHARED_ALBUM_MEMBER,
];
