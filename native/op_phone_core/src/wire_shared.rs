//! The rows of the albums other people share with this person (chapter 17, `INTERFACE.md` section 8),
//! named and shaped as the models of `src/schemas/curation/phone_shared.py`.
//!
//! A shared row carries only what the share's `details` choice lets out: a field the choice
//! withholds is null, never a placeholder. The phone shows these albums read-only and keeps them
//! in tables of their own, apart from the person's own albums.

use serde::{Deserialize, Serialize};

/// The feed kind of a shared album row.
pub const KIND_SHARED_ALBUM: &str = "shared_album.v1";
/// The feed kind of a shared album member row.
pub const KIND_SHARED_ALBUM_MEMBER: &str = "shared_album_member.v1";

/// How much of a photo's own details the owner lets out of a share.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ShareDetails {
    /// Date, place and file name.
    Keep,
    /// Date and the place down to the town.
    Coarse,
    /// Date, no place.
    Drop,
    /// No date, no place, no file name.
    Strip,
}

impl ShareDetails {
    /// The word stored and sent.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Coarse => "coarse",
            Self::Drop => "drop",
            Self::Strip => "strip",
        }
    }

    /// The choice of a stored word.
    #[must_use]
    pub fn from_word(word: &str) -> Option<Self> {
        [Self::Keep, Self::Coarse, Self::Drop, Self::Strip]
            .into_iter()
            .find(|choice| choice.as_str() == word)
    }
}

/// One album of another library that the person may read now (the feed's `shared_album.v1` data).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct SharedAlbumRow {
    /// The share; the shared picture routes take it.
    pub share_id: String,
    /// The album's wire id.
    pub album_id: String,
    /// The album's name.
    pub name: String,
    /// The photo that covers it.
    pub cover_image_id: Option<String>,
    /// How many photos of it are shared now.
    pub count: i64,
    /// The sort word the album is ordered by.
    pub sort: String,
    /// The sharer's name as the share shows it.
    pub shared_by: Option<String>,
    /// The share's details choice.
    pub details: ShareDetails,
    /// False: the app offers no download of an original.
    pub allow_download: bool,
    /// When the row last changed on the server.
    pub updated: String,
}

/// One photo of a shared album (the feed's `shared_album_member.v1` data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct SharedAlbumMemberRow {
    /// The share.
    pub share_id: String,
    /// The album.
    pub album_id: String,
    /// The photo.
    pub image_id: String,
    /// Where the photo sits in a manual album.
    pub position: f64,
    /// Width over height after rotation.
    pub aspect: f64,
    /// The ThumbHash placeholder.
    pub thumbhash: Option<String>,
    /// Capture time on the wall clock; null for `strip`.
    pub taken_local: Option<String>,
    /// Capture time in UTC; null for `strip` or an unknown zone.
    pub taken_utc: Option<String>,
    /// The served place name; null for `drop` and `strip`.
    pub place: Option<String>,
    /// The file name; set only for `keep`.
    pub file_name: Option<String>,
    /// The served alt text of the fields the choice allows.
    pub alt: String,
}

/// The data of `shared_album.delete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct SharedAlbumGone {
    /// The share.
    pub share_id: String,
    /// The album that left the person's view.
    pub album_id: String,
}

/// The data of `shared_album_member.delete.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct SharedAlbumMemberGone {
    /// The share.
    pub share_id: String,
    /// The album.
    pub album_id: String,
    /// The photo taken out of it.
    pub image_id: String,
}

/// The data of `shared_album.set.v1`: every share readable now. The phone drops every shared album,
/// member and cached file of a share that is not in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct SharedAlbumSet {
    /// The shares.
    pub share_ids: Vec<String>,
}
