//! The browse object: the library copy as pages, and the change signal.

use std::sync::Arc;

use op_phone_core::client::download::Progress;

use op_phone_core::changes::{Observer, StoreChange as CoreChange};
use op_phone_core::store::{Reader, albums, browse, photos};

use crate::browse_records::{
    Album, AlbumPage, CellCover, MediaPart, MediaRequest, MonthCount, OriginalFile, Photo,
    PhotoInfo, PhotoPage, Placeholder, StoreChange, StoreObserver, TransferListener,
};
use crate::{CancelToken, PhoneError, Shared};

/// What the screens read: months, the timeline, favourites, albums and their photos, from the phone's
/// own copy through a read-only connection, so a read never waits for the sync engine.
#[derive(uniffi::Object)]
pub struct Browse {
    shared: Arc<Shared>,
}

impl Browse {
    pub(crate) fn new(shared: Arc<Shared>) -> Arc<Self> {
        Arc::new(Self { shared })
    }

    fn read<T>(
        &self,
        read: impl FnOnce(&Reader) -> Result<T, op_phone_core::store::StoreError>,
    ) -> Result<T, PhoneError> {
        let reader: std::sync::MutexGuard<'_, Reader> = self
            .shared
            .reader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(read(&reader)?)
    }
}

#[uniffi::export]
impl Browse {
    /// The months of the timeline with their photo counts, newest first; the undated photos are the
    /// last entry, with month `""`.
    pub fn months(&self) -> Result<Vec<MonthCount>, PhoneError> {
        Ok(self
            .read(|r| browse::months(r.conn()))?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// A page of the timeline photos of `month` (`YYYY-MM`, or `""` for the undated), newest first.
    /// `limit` is held between 1 and 500; `after` is the `next` of the page before.
    pub fn timeline_page(
        &self,
        month: String,
        after: Option<String>,
        limit: u32,
    ) -> Result<PhotoPage, PhoneError> {
        Ok(self
            .read(|r| browse::timeline_page(r.conn(), &month, after.as_deref(), limit))?
            .into())
    }

    /// A page of the favourites, newest first.
    pub fn favourites_page(
        &self,
        after: Option<String>,
        limit: u32,
    ) -> Result<PhotoPage, PhoneError> {
        Ok(self
            .read(|r| browse::favourites_page(r.conn(), after.as_deref(), limit))?
            .into())
    }

    /// A page of the albums by name.
    pub fn albums_page(&self, after: Option<String>, limit: u32) -> Result<AlbumPage, PhoneError> {
        Ok(self
            .read(|r| browse::albums_page(r.conn(), after.as_deref(), limit))?
            .into())
    }

    /// One album, `None` when it is not in the phone's copy.
    pub fn album(&self, album_id: String) -> Result<Option<Album>, PhoneError> {
        Ok(self
            .read(|r| albums::get_album(r.conn(), &album_id))?
            .map(Into::into))
    }

    /// A page of an album's photos in the album's own sort.
    pub fn album_page(
        &self,
        album_id: String,
        after: Option<String>,
        limit: u32,
    ) -> Result<PhotoPage, PhoneError> {
        Ok(self
            .read(|r| browse::album_page(r.conn(), &album_id, after.as_deref(), limit))?
            .into())
    }

    /// One photo, `None` when it is not in the phone's copy.
    pub fn photo(&self, image_id: String) -> Result<Option<Photo>, PhoneError> {
        Ok(self
            .read(|r| photos::get(r.conn(), &image_id))?
            .map(Into::into))
    }

    /// What a media player needs to play a part of a photo itself: the absolute URL and the headers
    /// (the bearer). Built, not called. `Gone` when the photo is not in the phone's copy.
    pub fn media_request(
        &self,
        image_id: String,
        part: MediaPart,
    ) -> Result<MediaRequest, PhoneError> {
        Ok(self
            .shared
            .photos
            .media_request(&image_id, part.into())?
            .into())
    }

    /// The store's change counter: it goes up with every change the observer is told of. A screen
    /// that appears later compares it with the one it last read.
    pub fn version(&self) -> u64 {
        self.shared.changes.version()
    }

    /// Replace the observer (`None` removes it). It is told of each change on the thread that made
    /// it; see [`StoreObserver`].
    pub fn set_observer(&self, observer: Option<Arc<dyn StoreObserver>>) {
        let adapted: Option<Observer> = observer.map(|observer| {
            let adapted: Observer = Arc::new(move |change: &CoreChange| {
                observer.store_changed(StoreChange::from(change));
            });
            adapted
        });
        self.shared.changes.set_observer(adapted);
    }
}

#[uniffi::export(async_runtime = "tokio")]
impl Browse {
    /// What the info sheet shows of one photo, from the server. `Gone` (with no request made) when
    /// the photo is not in the phone's copy.
    pub async fn detail(
        &self,
        image_id: String,
        cancel: Arc<CancelToken>,
    ) -> Result<PhotoInfo, PhoneError> {
        Ok(self
            .shared
            .photos
            .detail(&image_id, &cancel.inner)
            .await?
            .into())
    }

    /// What to draw over the thumbnails of the photos of the cells on screen, one answer per distinct id in
    /// the order first given. The core asks the server in batches and keeps a settled answer while the photo's
    /// row is unchanged and the answer is young; it never fails: a photo the phone does not hold, an id the
    /// server leaves out and a call that failed are all `redact_pending` (the whole picture is covered), and
    /// are asked again next time.
    pub async fn covers(&self, image_ids: Vec<String>, cancel: Arc<CancelToken>) -> Vec<CellCover> {
        self.shared
            .photos
            .covers(&image_ids, &cancel.inner)
            .await
            .into_iter()
            .map(Into::into)
            .collect()
    }

    /// A stored original or a member of a Live Photo as a file: from the originals cache, else
    /// downloaded (a cut or cancelled download continues from the bytes already on the phone) and
    /// kept there. `listener` hears the progress. A second call for the same photo and part while
    /// one runs is `Failed`; `Gone` (with no request made) when the photo is not in the phone's copy.
    pub async fn original(
        &self,
        image_id: String,
        part: MediaPart,
        listener: Option<Arc<dyn TransferListener>>,
        cancel: Arc<CancelToken>,
    ) -> Result<OriginalFile, PhoneError> {
        let progress: Option<Progress> = listener.map(|listener| {
            let progress: Progress = Arc::new(move |done, total| listener.progress(done, total));
            progress
        });
        Ok(self
            .shared
            .photos
            .original(&image_id, part.into(), progress, &cancel.inner)
            .await?
            .into())
    }

    /// Set a photo's favourite flag: the server first, then the phone's copy (which tells the
    /// observer). Answers the photo as stored after the write. `Gone` (with no request made) when
    /// the photo is not in the phone's copy; a failed call changes nothing.
    pub async fn set_favourite(
        &self,
        image_id: String,
        favourite: bool,
        cancel: Arc<CancelToken>,
    ) -> Result<Photo, PhoneError> {
        Ok(self
            .shared
            .photos
            .set_favourite(&image_id, favourite, &cancel.inner)
            .await?
            .into())
    }
}

/// Decode a photo's `thumbhash` (the base64 text of `Photo.thumbhash`) to pixels for the tile's
/// placeholder. Text that is not a ThumbHash is a `Failed` error; the tile then shows its plain
/// background.
#[uniffi::export]
pub fn decode_thumbhash(thumbhash: String) -> Result<Placeholder, PhoneError> {
    let decoded =
        op_phone_core::placeholder::decode(&thumbhash).map_err(|e| PhoneError::Failed {
            message: e.to_string(),
        })?;
    Ok(Placeholder {
        width: decoded.width,
        height: decoded.height,
        rgba: decoded.rgba,
    })
}
