//! The albums other people share with the person, read-only: the shared albums, their photos and
//! their pictures. They come from the same feed as the person's own library but live in tables of
//! their own, so nothing here can change or delete a shared photo; the change signal of
//! [`crate::Browse`] reports them as album changes.

use std::sync::Arc;

use op_phone_core::cache::Variant;
use op_phone_core::store::browse::Page;
use op_phone_core::store::{Reader, shared};
use op_phone_core::wire_shared::{SharedAlbumMemberRow, SharedAlbumRow};

use crate::records::PictureKind;
use crate::{CancelToken, PhoneError, Shared};

/// How much of a photo's own details the owner lets out of a share.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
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

impl From<op_phone_core::wire_shared::ShareDetails> for ShareDetails {
    fn from(details: op_phone_core::wire_shared::ShareDetails) -> Self {
        use op_phone_core::wire_shared::ShareDetails as Core;
        match details {
            Core::Keep => Self::Keep,
            Core::Coarse => Self::Coarse,
            Core::Drop => Self::Drop,
            Core::Strip => Self::Strip,
        }
    }
}

/// One album of another library that the person may read now.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SharedAlbum {
    /// The share; every shared call takes it.
    pub share_id: String,
    /// The album's id.
    pub album_id: String,
    /// The album's name.
    pub name: String,
    /// The photo that covers it.
    pub cover_image_id: Option<String>,
    /// How many of its photos are shared now.
    pub count: i64,
    /// How its photos are ordered: `position`, `taken_asc` or `taken_desc`.
    pub sort: String,
    /// The sharer's name as the share shows it.
    pub shared_by: Option<String>,
    /// What the share lets out of each photo's details.
    pub details: ShareDetails,
    /// False: the app offers no download of an original.
    pub allow_download: bool,
    /// When the row last changed.
    pub updated: String,
}

impl From<SharedAlbumRow> for SharedAlbum {
    fn from(row: SharedAlbumRow) -> Self {
        Self {
            share_id: row.share_id,
            album_id: row.album_id,
            name: row.name,
            cover_image_id: row.cover_image_id,
            count: row.count,
            sort: row.sort,
            shared_by: row.shared_by,
            details: row.details.into(),
            allow_download: row.allow_download,
            updated: row.updated,
        }
    }
}

/// One photo of a shared album, with the fields the share lets out and no others.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct SharedPhoto {
    /// The share; the picture call takes it.
    pub share_id: String,
    /// The album.
    pub album_id: String,
    /// The photo's id.
    pub image_id: String,
    /// Where the photo sits in a manual album.
    pub position: f64,
    /// Width over height after rotation.
    pub aspect: f64,
    /// The ThumbHash placeholder; decode it with `decode_thumbhash`.
    pub thumbhash: Option<String>,
    /// Capture time on the wall clock; `None` when the share withholds dates.
    pub taken_local: Option<String>,
    /// Capture time in UTC.
    pub taken_utc: Option<String>,
    /// The served place name; `None` when the share withholds places.
    pub place: Option<String>,
    /// The file name; set only when the share keeps details.
    pub file_name: Option<String>,
    /// The served alt text.
    pub alt: String,
}

impl From<SharedAlbumMemberRow> for SharedPhoto {
    fn from(row: SharedAlbumMemberRow) -> Self {
        Self {
            share_id: row.share_id,
            album_id: row.album_id,
            image_id: row.image_id,
            position: row.position,
            aspect: row.aspect,
            thumbhash: row.thumbhash,
            taken_local: row.taken_local,
            taken_utc: row.taken_utc,
            place: row.place,
            file_name: row.file_name,
            alt: row.alt,
        }
    }
}

/// A page of shared albums; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SharedAlbumPage {
    /// The albums, by name.
    pub albums: Vec<SharedAlbum>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<SharedAlbumRow>> for SharedAlbumPage {
    fn from(page: Page<SharedAlbumRow>) -> Self {
        Self {
            albums: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// A page of the photos of a shared album.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct SharedPhotoPage {
    /// The photos, in the album's own order.
    pub photos: Vec<SharedPhoto>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<SharedAlbumMemberRow>> for SharedPhotoPage {
    fn from(page: Page<SharedAlbumMemberRow>) -> Self {
        Self {
            photos: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// The shared albums as pages from the phone's own copy, and their pictures.
#[derive(uniffi::Object)]
pub struct SharedAlbums {
    shared: Arc<Shared>,
}

impl SharedAlbums {
    pub(crate) fn new(shared: Arc<Shared>) -> Arc<Self> {
        Arc::new(Self { shared })
    }

    fn read<T>(
        &self,
        read: impl FnOnce(&Reader) -> Result<T, op_phone_core::store::StoreError>,
    ) -> Result<T, PhoneError> {
        let reader = self
            .shared
            .reader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(read(&reader)?)
    }
}

#[uniffi::export]
impl SharedAlbums {
    /// A page of the shared albums by name. `limit` is held between 1 and 500; `after` is the
    /// `next` of the page before.
    pub fn albums_page(
        &self,
        after: Option<String>,
        limit: u32,
    ) -> Result<SharedAlbumPage, PhoneError> {
        Ok(self
            .read(|r| shared::albums_page(r.conn(), after.as_deref(), limit))?
            .into())
    }

    /// One shared album, `None` when it is not in the phone's copy.
    pub fn album(
        &self,
        share_id: String,
        album_id: String,
    ) -> Result<Option<SharedAlbum>, PhoneError> {
        Ok(self
            .read(|r| shared::get_album(r.conn(), &share_id, &album_id))?
            .map(Into::into))
    }

    /// A page of a shared album's photos in the album's own sort.
    pub fn album_page(
        &self,
        share_id: String,
        album_id: String,
        after: Option<String>,
        limit: u32,
    ) -> Result<SharedPhotoPage, PhoneError> {
        Ok(self
            .read(|r| shared::album_page(r.conn(), &share_id, &album_id, after.as_deref(), limit))?
            .into())
    }
}

#[uniffi::export(async_runtime = "tokio")]
impl SharedAlbums {
    /// The file of a shared photo's picture: cached, or fetched through the share, stored and
    /// returned. A photo the owner withdrew is a `Refused` error with the served sentence.
    pub async fn picture(
        &self,
        share_id: String,
        image_id: String,
        kind: PictureKind,
        cancel: Arc<CancelToken>,
    ) -> Result<String, PhoneError> {
        let variant = match kind {
            PictureKind::Thumbnail => Variant::Thumbnail,
            PictureKind::Preview => Variant::Preview,
        };
        let path = self
            .shared
            .client
            .shared_picture(
                &self.shared.cache,
                variant,
                &share_id,
                &image_id,
                &cancel.inner,
            )
            .await?;
        Ok(path.to_string_lossy().into_owned())
    }
}
