//! A photo's detail and the favourite act (`GET {L}/photos/{image_id}`, `POST
//! {L}/photos/annotations`), and the rule that goes with them: the core only asks about photos its
//! own copy holds, and it writes the favourite to its copy after the server's answer, never before.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use super::covers::{COVER_BATCH, Cover, CoverCache};
use super::download::{MediaPart, Progress};
use super::{ApiClient, CancelToken, ClientError, Request, Route, Transport};
use crate::cache::{Cache, CacheError};
use crate::changes::Changes;
use crate::store::{Reader, Store, StoreError, photos};
use crate::wire::PhotoRow;
use crate::wire_detail::{
    AnnotationSet, AnnotationsRequest, LibraryOpResponse, LibrarySelection, PhotoDetail,
    TrashRequest,
};

/// The most photos one trash or restore call names. The server writes up to 200 photos inside the
/// request (`INLINE_MAX_PHOTOS`) and starts a job for more, whose answer is not final; a call this
/// size is always final.
pub const TRASH_CHUNK: usize = 200;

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
    /// The originals cache failed.
    #[error(transparent)]
    Cache(#[from] CacheError),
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

    /// Move photos to the library's trash (restorable), [`TRASH_CHUNK`] at a time. Answers how many
    /// photos the server changed: a photo already in the trash is not counted.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; [`ClientError::Protocol`] when the server answered a job, which means the
    /// count is not final.
    pub async fn trash(
        &self,
        image_ids: &[String],
        cancel: &CancelToken,
    ) -> Result<u32, ClientError> {
        self.act_on(Route::Trash, image_ids, cancel).await
    }

    /// Move photos out of the library's trash, [`TRASH_CHUNK`] at a time; the undo of [`Self::trash`].
    ///
    /// # Errors
    ///
    /// As [`Self::trash`].
    pub async fn restore(
        &self,
        image_ids: &[String],
        cancel: &CancelToken,
    ) -> Result<u32, ClientError> {
        self.act_on(Route::Restore, image_ids, cancel).await
    }

    async fn act_on(
        &self,
        route: Route<'_>,
        image_ids: &[String],
        cancel: &CancelToken,
    ) -> Result<u32, ClientError> {
        let mut changed = 0_u32;
        for chunk in image_ids.chunks(TRASH_CHUNK) {
            let request = TrashRequest {
                selection: LibrarySelection {
                    image_ids: Some(chunk.to_vec()),
                },
                dry_run: false,
            };
            let answer: LibraryOpResponse = self.call(route, Some(&request), cancel).await?;
            if answer.job_id.is_some() {
                return Err(ClientError::Protocol(
                    "the server started a job for a call within its inline limit".into(),
                ));
            }
            changed = changed.saturating_add(answer.n_photos);
        }
        Ok(changed)
    }
}

/// A stored original or member as a file on the phone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginalFile {
    /// The file.
    pub path: PathBuf,
    /// Its size in bytes.
    pub size_bytes: u64,
    /// The `Content-Type` the server gave, when it is still known.
    pub content_type: Option<String>,
}

/// What a media player needs to make the call itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaRequest {
    /// The absolute URL (a `file://` URL for the stub).
    pub url: String,
    /// The headers to send (`authorization`), none for the stub.
    pub headers: Vec<(String, String)>,
}

/// The photo calls of one open core: the client, the store (to write the favourite), the reader (to
/// ask whether a photo is held without waiting for the sync engine), the change signal and the
/// originals cache.
#[derive(Debug, Clone)]
pub struct PhotoCalls {
    client: ApiClient,
    store: Arc<Mutex<Store>>,
    reader: Arc<Mutex<Reader>>,
    changes: Arc<Changes>,
    originals: Arc<Cache>,
    downloading: Arc<Mutex<HashSet<(String, MediaPart)>>>,
    covers: Arc<Mutex<CoverCache>>,
}

/// Held while one download of a photo's part runs; a second one for the same part is refused.
struct Downloading {
    key: (String, MediaPart),
    set: Arc<Mutex<HashSet<(String, MediaPart)>>>,
}

impl Drop for Downloading {
    fn drop(&mut self) {
        self.set
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.key);
    }
}

impl PhotoCalls {
    /// The photo calls over these parts.
    #[must_use]
    pub fn new(
        client: ApiClient,
        store: Arc<Mutex<Store>>,
        reader: Arc<Mutex<Reader>>,
        changes: Arc<Changes>,
        originals: Arc<Cache>,
    ) -> Self {
        Self {
            client,
            store,
            reader,
            changes,
            originals,
            downloading: Arc::default(),
            covers: Arc::default(),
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
        let row = self.require(image_id)?;
        let detail = self.client.detail(image_id, cancel).await?;
        self.note_detail(image_id, &row.updated, &detail);
        Ok(detail)
    }

    /// What to draw over the thumbnails of `image_ids`, one answer per distinct id in the order first
    /// given. The photos the core holds are asked in calls of at most [`COVER_BATCH`]; a settled
    /// answer for an unchanged row is kept for a short while and not asked again (`CoverCache`).
    ///
    /// It never fails: a photo the core does not hold (nothing is asked for it), an id the server
    /// leaves out and every photo of a call that failed are [`Cover::whole`], and such answers are not
    /// kept, so the next ask tries again.
    pub async fn covers(&self, image_ids: &[String], cancel: &CancelToken) -> Vec<(String, Cover)> {
        let mut distinct: Vec<&String> = Vec::new();
        for id in image_ids {
            if !distinct.contains(&id) {
                distinct.push(id);
            }
        }
        let now = Instant::now();
        let mut answers: HashMap<&String, Cover> = HashMap::new();
        let mut to_ask: Vec<(&String, String)> = Vec::new();
        for id in &distinct {
            let Ok(Some(row)) = photos::get(self.reader().conn(), id) else {
                answers.insert(id, Cover::whole());
                continue;
            };
            let kept = self.kept_covers().fresh(id, &row.updated, now);
            match kept {
                Some(cover) => {
                    answers.insert(id, cover);
                }
                None => to_ask.push((id, row.updated)),
            }
        }
        for chunk in to_ask.chunks(COVER_BATCH) {
            let asked: Vec<String> = chunk.iter().map(|(id, _)| (*id).clone()).collect();
            let served = self.client.covers(&asked, cancel).await.ok();
            let now = Instant::now();
            for (id, updated) in chunk {
                let cover = served
                    .as_ref()
                    .and_then(|answer| answer.items.iter().find(|item| item.image_id == **id))
                    .map_or_else(Cover::whole, |item| Cover::from(item.clone()));
                self.kept_covers().keep(id, updated, cover.clone(), now);
                answers.insert(id, cover);
            }
        }
        distinct
            .into_iter()
            .map(|id| {
                let cover = answers.remove(id).unwrap_or_else(Cover::whole);
                (id.clone(), cover)
            })
            .collect()
    }

    fn kept_covers(&self) -> MutexGuard<'_, CoverCache> {
        self.covers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The viewer drew from this detail: when it names other boxes than the grids hold for the photo,
    /// the grids are told to read again, and the detail's answer is the one kept.
    fn note_detail(&self, image_id: &str, updated: &str, detail: &PhotoDetail) {
        let disagrees =
            self.kept_covers()
                .observe(image_id, updated, Cover::from(detail), Instant::now());
        if disagrees {
            self.changes.publish(true, false, false, Vec::new());
        }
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

    fn begin(&self, image_id: &str, part: MediaPart) -> Result<Downloading, LibraryError> {
        let key = (image_id.to_owned(), part);
        let fresh = self
            .downloading
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.clone());
        if !fresh {
            return Err(ClientError::Protocol(format!(
                "the {part:?} file of {image_id} is already downloading"
            ))
            .into());
        }
        Ok(Downloading {
            key,
            set: Arc::clone(&self.downloading),
        })
    }

    /// The stored original, or a member of a Live Photo, as a file: from the originals cache, else
    /// downloaded (a `Range` request continues a half file) and kept there.
    ///
    /// A second call for the same photo and part while one runs is refused; a cancel keeps the
    /// half file for the next call; a photo the feed withdraws meanwhile is removed again and the
    /// call ends [`LibraryError::Gone`].
    ///
    /// # Errors
    ///
    /// [`LibraryError::Gone`] before any request when the photo is not held; else the call's error.
    pub async fn original(
        &self,
        image_id: &str,
        part: MediaPart,
        progress: Option<Progress>,
        cancel: &CancelToken,
    ) -> Result<OriginalFile, LibraryError> {
        self.require(image_id)?;
        let variant = part.variant();
        if let Some(path) = self.originals.get(variant, image_id)? {
            let size_bytes = tokio::fs::metadata(&path)
                .await
                .map_err(CacheError::from)?
                .len();
            return Ok(OriginalFile {
                path,
                size_bytes,
                content_type: self.originals.content_type(variant, image_id),
            });
        }
        let _running = self.begin(image_id, part)?;
        let partial = self.originals.partial_path(variant, image_id)?;
        let fetched = self
            .client
            .download(part.route(image_id), &partial, progress.as_ref(), cancel)
            .await?;
        let path =
            self.originals
                .adopt(variant, image_id, &partial, fetched.content_type.as_deref())?;
        if let Err(gone) = self.require(image_id) {
            self.originals.remove_photo(image_id)?;
            return Err(gone);
        }
        Ok(OriginalFile {
            path,
            size_bytes: fetched.size,
            content_type: fetched.content_type,
        })
    }

    /// What a media player needs to play a part of a photo itself: the route's absolute URL and the
    /// bearer header, built by the same request builder as every call. The stub has no server, so it
    /// writes its bytes to the originals cache and answers a `file://` URL with no headers.
    ///
    /// # Errors
    ///
    /// [`LibraryError::Gone`] when the photo is not held; a refusal when nobody is signed in.
    pub fn media_request(
        &self,
        image_id: &str,
        part: MediaPart,
    ) -> Result<MediaRequest, LibraryError> {
        self.require(image_id)?;
        let request = Request {
            route: part.route(image_id),
            body: None,
            range_from: None,
        };
        match self.client.transport() {
            Transport::Http(http) => {
                let secret = self.client.credential().get().ok_or_else(|| {
                    ClientError::Protocol("nobody is signed in, so there is no key to send".into())
                })?;
                let (url, headers) = http
                    .describe(&request, &self.client.path(&request.route), Some(&secret))
                    .map_err(|e| ClientError::Protocol(e.0))?;
                Ok(MediaRequest { url, headers })
            }
            Transport::Stub(stub) => {
                let answer = stub.send(&request).map_err(|e| ClientError::Offline(e.0))?;
                if answer.status >= 400 {
                    return Err(ClientError::Protocol(format!(
                        "the stub refused the media request ({})",
                        answer.status
                    ))
                    .into());
                }
                let variant = part.variant();
                let path = match self.originals.get(variant, image_id)? {
                    Some(path) => path,
                    None => self
                        .originals
                        .put(variant, image_id, &answer.body)?
                        .ok_or_else(|| ClientError::Protocol("the stub file was refused".into()))?,
                };
                let url = reqwest::Url::from_file_path(&path)
                    .map_err(|()| ClientError::Protocol("the file has no URL".into()))?;
                Ok(MediaRequest {
                    url: url.to_string(),
                    headers: Vec::new(),
                })
            }
        }
    }
}
