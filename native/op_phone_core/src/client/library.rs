//! A photo's detail and the favourite act (`GET {L}/photos/{image_id}`, `POST
//! {L}/photos/annotations`), and the rule that goes with them: the core only asks about photos its
//! own copy holds, and it writes the favourite to its copy after the server's answer, never before.

use std::sync::{Arc, Mutex, MutexGuard};

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::changes::Changes;
use crate::store::{Reader, Store, StoreError, photos};
use crate::wire::{
    AnnotationSet, AnnotationsRequest, LibraryOpResponse, LibrarySelection, PhotoDetail, PhotoRow,
};

/// Why a photo call failed.
#[derive(Debug, thiserror::Error)]
pub enum LibraryError {
    /// The photo is not, or no longer, in the phone's copy; nothing was asked of the server.
    #[error("the photo {image_id} is not in this phone's library")]
    Gone {
        /// The photo asked for.
        image_id: String,
    },
    /// The call failed.
    #[error(transparent)]
    Client(#[from] ClientError),
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

impl From<crate::cancel::Cancelled> for LibraryError {
    fn from(_: crate::cancel::Cancelled) -> Self {
        Self::Client(ClientError::Cancelled)
    }
}

impl ApiClient {
    /// One photo with its provenance.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn detail(
        &self,
        image_id: &str,
        cancel: &CancelToken,
    ) -> Result<PhotoDetail, ClientError> {
        let none: Option<&()> = None;
        self.call(Route::PhotoDetail(image_id), none, cancel).await
    }

    /// Set one photo's favourite flag. The server leaves a photo already at the asked value
    /// alone, so a repeat changes nothing more than the first call did.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn annotate_favourite(
        &self,
        image_id: &str,
        favourite: bool,
        cancel: &CancelToken,
    ) -> Result<LibraryOpResponse, ClientError> {
        let request = AnnotationsRequest {
            selection: LibrarySelection {
                image_ids: Some(vec![image_id.to_owned()]),
            },
            set: AnnotationSet {
                favourite: Some(favourite),
            },
            dry_run: false,
        };
        self.call(Route::Annotate, Some(&request), cancel).await
    }
}

/// The photo calls of one open core: the client, the store (to write the favourite), the reader (to
/// ask whether a photo is held without waiting for the sync engine) and the change signal.
#[derive(Debug, Clone)]
pub struct PhotoCalls {
    client: ApiClient,
    store: Arc<Mutex<Store>>,
    reader: Arc<Mutex<Reader>>,
    changes: Arc<Changes>,
}

impl PhotoCalls {
    /// The photo calls over these parts.
    #[must_use]
    pub fn new(
        client: ApiClient,
        store: Arc<Mutex<Store>>,
        reader: Arc<Mutex<Reader>>,
        changes: Arc<Changes>,
    ) -> Self {
        Self {
            client,
            store,
            reader,
            changes,
        }
    }

    fn reader(&self) -> MutexGuard<'_, Reader> {
        self.reader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The photo's row from the phone's copy, or [`LibraryError::Gone`].
    ///
    /// # Errors
    ///
    /// [`LibraryError::Gone`], or a store failure.
    pub fn require(&self, image_id: &str) -> Result<PhotoRow, LibraryError> {
        photos::get(self.reader().conn(), image_id)?.ok_or_else(|| LibraryError::Gone {
            image_id: image_id.to_owned(),
        })
    }

    /// One photo's detail.
    ///
    /// # Errors
    ///
    /// [`LibraryError::Gone`] before any request when the photo is not held; else the call's error.
    pub async fn detail(
        &self,
        image_id: &str,
        cancel: &CancelToken,
    ) -> Result<PhotoDetail, LibraryError> {
        self.require(image_id)?;
        Ok(self.client.detail(image_id, cancel).await?)
    }

    /// Set a photo's favourite flag: the server first, then the phone's copy, which tells the
    /// observer. A failed call changes nothing. Answers the row as stored after the write.
    ///
    /// # Errors
    ///
    /// [`LibraryError::Gone`] before any request when the photo is not held (and after the answer
    /// when it was withdrawn meanwhile); else the call's or the store's error.
    pub async fn set_favourite(
        &self,
        image_id: &str,
        favourite: bool,
        cancel: &CancelToken,
    ) -> Result<PhotoRow, LibraryError> {
        self.require(image_id)?;
        self.client
            .annotate_favourite(image_id, favourite, cancel)
            .await?;
        let changed = {
            let mut store = self
                .store
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            store.write::<_, StoreError>(|tx| photos::set_favourite(tx, image_id, favourite))?
        };
        if changed {
            self.changes.publish(true, false, false, Vec::new());
        }
        self.require(image_id)
    }
}
