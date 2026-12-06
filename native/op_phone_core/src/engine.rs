//! The sync engine: stream the feed, store each page, then ack it (`INTERFACE.md` section 5).
//!
//! A stream is read chunk by chunk into whole lines ([`LineSplitter`]); every page of lines is
//! applied to the store in one transaction ([`apply_page`]) and only then are the checkpoints it
//! moved posted to the server, so the server never believes the phone holds what it does not. A
//! stream cut by the network, even inside a line, is opened again: the server starts it from the
//! last ack it was given, and the half line is dropped. A `sync.reset.v1` empties the store and
//! the picture cache, drops the server's checkpoints and starts again, once per run.

use std::sync::{Arc, Mutex};

use crate::cache::Cache;
use crate::cancel::Cancelled;
use crate::changes::Changes;
use crate::client::{ApiClient, CancelToken, ClientError};
use crate::feed::{FeedError, LineSplitter, PageOutcome, apply_page};
use crate::store::{Store, StoreError};

/// Lines applied in one transaction.
pub const PAGE_LINES: usize = 500;
/// Cut streams tolerated in one run before the run fails as offline.
pub const MAX_CUTS: u32 = 5;

/// Why a run failed.
#[derive(Debug, thiserror::Error)]
pub enum SyncError {
    /// A call failed.
    #[error(transparent)]
    Client(#[from] ClientError),
    /// The feed's lines or acks were not understood.
    #[error(transparent)]
    Feed(#[from] FeedError),
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The server asked for a second reset in one run.
    #[error("the server asked for a second reset in one run")]
    ResetLoop,
}

impl From<Cancelled> for SyncError {
    fn from(_: Cancelled) -> Self {
        Self::Client(ClientError::Cancelled)
    }
}

/// What one run did.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SyncReport {
    /// Lines applied.
    pub lines: u64,
    /// Pages stored.
    pub pages: u32,
    /// Photos the feed withdrew.
    pub withdrawn: u64,
    /// Whether the store was cleared by a reset.
    pub reset: bool,
    /// How many cut streams were opened again.
    pub resumed: u32,
    /// The horizon the stream completed at; `None` when the run did not reach the end.
    pub horizon: Option<String>,
}

/// The engine of one device's store.
#[derive(Debug, Clone)]
pub struct SyncEngine {
    store: Arc<Mutex<Store>>,
    client: ApiClient,
    caches: Vec<Arc<Cache>>,
    changes: Arc<Changes>,
    kinds: Vec<String>,
}

impl SyncEngine {
    /// An engine syncing `kinds` (the served `feed_kinds` the app knows, in its order). `caches` are
    /// the file caches (pictures, originals) whose files of a withdrawn photo go with it.
    #[must_use]
    pub fn new(
        store: Arc<Mutex<Store>>,
        client: ApiClient,
        caches: Vec<Arc<Cache>>,
        changes: Arc<Changes>,
        kinds: Vec<String>,
    ) -> Self {
        Self {
            store,
            client,
            caches,
            changes,
            kinds,
        }
    }

    /// Read the feed to its end.
    ///
    /// # Errors
    ///
    /// [`SyncError`]; what was stored before the error stays stored and acked.
    pub async fn sync(&self, cancel: &CancelToken) -> Result<SyncReport, SyncError> {
        let mut report = SyncReport::default();
        let mut cuts = 0;
        let mut reset_asked = false;
        'streams: loop {
            let mut stream = self.client.open_feed(&self.kinds, false, cancel).await?;
            let mut splitter = LineSplitter::new();
            let mut pending: Vec<String> = Vec::new();
            loop {
                let chunk = match cancel.run(stream.next_chunk()).await? {
                    Ok(Some(chunk)) => chunk,
                    // The end of the body, or a connection that broke: both leave a stream that is
                    // opened again below unless it completed.
                    Ok(None) | Err(_) => break,
                };
                pending.extend(splitter.push(&chunk)?);
                while pending.len() >= PAGE_LINES {
                    let page: Vec<String> = pending.drain(..PAGE_LINES).collect();
                    if self.apply(&page, &mut report, cancel).await? {
                        reset_asked = self.reset_once(reset_asked)?;
                        continue 'streams;
                    }
                }
            }
            splitter.discard_partial();
            if !pending.is_empty() {
                let page = std::mem::take(&mut pending);
                if self.apply(&page, &mut report, cancel).await? {
                    reset_asked = self.reset_once(reset_asked)?;
                    continue 'streams;
                }
            }
            if report.horizon.is_some() {
                return Ok(report);
            }
            cuts += 1;
            report.resumed += 1;
            if cuts > MAX_CUTS {
                return Err(ClientError::Offline("the feed keeps being cut".into()).into());
            }
            cancel
                .run(tokio::time::sleep(self.client.retry().wait(cuts, None)))
                .await?;
        }
    }

    /// Apply one page and post its checkpoints. Returns whether the page was a reset (the store
    /// and the cache are then empty and the server's checkpoints dropped).
    async fn apply(
        &self,
        page: &[String],
        report: &mut SyncReport,
        cancel: &CancelToken,
    ) -> Result<bool, SyncError> {
        let outcome: PageOutcome = {
            let mut store = self
                .store
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            apply_page(&mut store, page)?
        };
        report.lines += page.len() as u64;
        report.pages += 1;
        report.withdrawn += outcome.withdrawn.len() as u64;
        for image_id in &outcome.withdrawn {
            self.drop_files(image_id);
        }
        for image_id in &outcome.refreshed {
            self.drop_files(image_id);
        }
        for image_id in &outcome.shared_withdrawn {
            self.drop_files(image_id);
        }
        if outcome.reset {
            report.reset = true;
            self.clear_files()?;
            // The store lock is released and the files are gone: the observer may read both.
            self.changes.publish(true, true, true, Vec::new());
            self.client.drop_checkpoints(&self.kinds, cancel).await?;
            return Ok(true);
        }
        if outcome.photos || outcome.albums || outcome.shared {
            self.changes.publish(
                outcome.photos,
                outcome.albums || outcome.shared,
                false,
                outcome.withdrawn,
            );
        }
        if outcome.horizon.is_some() {
            report.horizon.clone_from(&outcome.horizon);
        }
        self.client.post_acks(&outcome.acks, cancel).await?;
        Ok(false)
    }

    /// A reset was applied: allowed once per run, so a server that keeps asking cannot loop the app.
    fn reset_once(&self, already: bool) -> Result<bool, SyncError> {
        if already {
            return Err(SyncError::ResetLoop);
        }
        Ok(true)
    }

    fn drop_files(&self, image_id: &str) {
        // A file that cannot be removed is never shown again (the row is gone); the folder is the
        // system's to empty, so a failure here is not the run's.
        for cache in &self.caches {
            let _ = cache.remove_photo(image_id);
        }
    }

    fn clear_files(&self) -> Result<(), SyncError> {
        for cache in &self.caches {
            cache.clear().map_err(cache_failed)?;
        }
        Ok(())
    }

    /// Forget everything synced and ask the server to start this device again.
    ///
    /// # Errors
    ///
    /// [`SyncError`].
    pub async fn reset(&self, cancel: &CancelToken) -> Result<(), SyncError> {
        {
            let mut store = self
                .store
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            store.write(|tx| crate::store::clear_synced(tx))?;
        }
        self.clear_files()?;
        self.changes.publish(true, true, true, Vec::new());
        self.client.drop_checkpoints(&self.kinds, cancel).await?;
        Ok(())
    }
}

fn cache_failed(error: crate::cache::CacheError) -> SyncError {
    SyncError::Client(ClientError::Protocol(error.to_string()))
}
