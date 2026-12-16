//! The feed decoder: JSON lines in, store writes and acks out.
//!
//! The server streams one `SyncLine` per line (`INTERFACE.md` section 5). [`LineSplitter`] cuts the
//! byte stream into whole lines (a line cut by the connection waits for the rest); [`apply_page`]
//! applies a page of lines to the store in one SQLite transaction together with the checkpoints,
//! so a crash leaves either the whole page and its checkpoints or neither, and returns the acks
//! to post once the transaction has committed. Applying a page twice changes nothing: rows are
//! upserts and a checkpoint only moves forward.

use std::collections::BTreeSet;

use crate::ack::{Ack, AckError};
use crate::store::{Store, StoreError, albums, assets, checkpoints, clear_synced, photos, shared};
use crate::wire::SyncLine;

/// Why a page was refused (nothing of it was stored).
#[derive(Debug, thiserror::Error)]
pub enum FeedError {
    /// A line is not a `SyncLine` (this includes a line type the app does not know).
    #[error("feed line {index} is not understood: {source}")]
    Line {
        /// Which line of the page (from 0).
        index: usize,
        /// What serde said.
        source: serde_json::Error,
    },
    /// The bytes of the stream are not UTF-8.
    #[error("the feed is not UTF-8")]
    NotUtf8,
    /// An ack text is malformed.
    #[error(transparent)]
    Ack(#[from] AckError),
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

impl From<rusqlite::Error> for FeedError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Store(error.into())
    }
}

/// Cuts a stream of bytes into lines, keeping the unfinished end.
#[derive(Debug, Default)]
pub struct LineSplitter {
    pending: Vec<u8>,
}

impl LineSplitter {
    /// An empty splitter.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add bytes; returns the whole, non-empty lines they complete (without the newline).
    ///
    /// # Errors
    ///
    /// [`FeedError::NotUtf8`] when a line is not UTF-8.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, FeedError> {
        self.pending.extend_from_slice(bytes);
        let mut lines = Vec::new();
        while let Some(end) = self.pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=end).collect();
            let text = std::str::from_utf8(&line[..end]).map_err(|_| FeedError::NotUtf8)?;
            let text = text.trim_end_matches('\r');
            if !text.is_empty() {
                lines.push(text.to_owned());
            }
        }
        Ok(lines)
    }

    /// Whether a line is half received (the stream was cut inside it).
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_partial_line(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Drop the half-received line (the stream starts again from the last ack).
    pub fn discard_partial(&mut self) {
        self.pending.clear();
    }
}

/// What a page changed.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per kind of change a page can make; the app reads each on its own"
)]
pub struct PageOutcome {
    /// The checkpoint now stored for each kind the page touched, to post to `.../phone/sync/ack`.
    pub acks: Vec<Ack>,
    /// Photos the feed withdrew: the cache drops their files.
    pub withdrawn: Vec<String>,
    /// Photos whose stored `content_etag` changed: the cache drops their files and fetches them
    /// again on the next open; the row, albums and local identity stay.
    pub refreshed: Vec<String>,
    /// True when the page held `sync.reset.v1`: the store was emptied and the cache drops everything.
    pub reset: bool,
    /// The horizon of a `sync.complete.v1` in the page.
    pub horizon: Option<String>,
    /// Any photo row was upserted or deleted.
    pub photos: bool,
    /// Any album row or membership was upserted or deleted (a photo's delete line also removes its
    /// memberships).
    pub albums: bool,
    /// Any shared album or shared photo was stored or removed.
    pub shared: bool,
    /// Photos no shared album holds any more: the cache drops their pictures.
    pub shared_withdrawn: Vec<String>,
}

/// Apply a page of lines in one transaction.
///
/// # Errors
///
/// [`FeedError`] for a line or an ack that is not understood, or a store failure; the page is then
/// not stored at all.
pub fn apply_page<S: AsRef<str>>(store: &mut Store, lines: &[S]) -> Result<PageOutcome, FeedError> {
    let parsed = lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            serde_json::from_str::<SyncLine>(line.as_ref())
                .map_err(|source| FeedError::Line { index, source })
        })
        .collect::<Result<Vec<_>, _>>()?;
    store.write(|tx| {
        let mut outcome = PageOutcome::default();
        let mut touched = BTreeSet::new();
        let mut left_shares: Vec<String> = Vec::new();
        for line in &parsed {
            let mut acks: Vec<&str> = Vec::new();
            match line {
                SyncLine::Photo { data, ack } => {
                    if let Some(stored) = photos::content_etag(tx, &data.image_id)?
                        && data.content_etag.as_ref() != Some(&stored)
                    {
                        outcome.refreshed.push(data.image_id.clone());
                    }
                    photos::upsert(tx, data)?;
                    outcome.photos = true;
                    acks.push(ack);
                }
                SyncLine::PhotoDelete { data, ack } => {
                    photos::delete(tx, &data.image_id)?;
                    albums::delete_members_of_photo(tx, &data.image_id)?;
                    assets::mark_server_deleted(tx, &data.image_id)?;
                    outcome.withdrawn.push(data.image_id.clone());
                    outcome.photos = true;
                    outcome.albums = true;
                    acks.push(ack);
                }
                SyncLine::Album { data, ack } => {
                    albums::upsert_album(tx, data)?;
                    outcome.albums = true;
                    acks.push(ack);
                }
                SyncLine::AlbumDelete { data, ack } => {
                    albums::delete_album(tx, &data.album_id)?;
                    outcome.albums = true;
                    acks.push(ack);
                }
                SyncLine::AlbumMember { data, ack } => {
                    albums::upsert_member(tx, data)?;
                    outcome.albums = true;
                    acks.push(ack);
                }
                SyncLine::AlbumMemberDelete { data, ack } => {
                    albums::delete_member(tx, &data.album_id, &data.image_id)?;
                    outcome.albums = true;
                    acks.push(ack);
                }
                SyncLine::SharedAlbum { .. }
                | SyncLine::SharedAlbumDelete { .. }
                | SyncLine::SharedAlbumMember { .. }
                | SyncLine::SharedAlbumMemberDelete { .. }
                | SyncLine::SharedAlbumSnapshot { .. } => {
                    outcome.shared = true;
                    acks.extend(apply_shared(tx, line, &mut left_shares)?);
                }
                SyncLine::Reset { .. } => {
                    clear_synced(tx)?;
                    outcome = PageOutcome {
                        reset: true,
                        ..PageOutcome::default()
                    };
                    touched.clear();
                    left_shares.clear();
                }
                SyncLine::Complete { data, ack } => {
                    outcome.horizon = Some(data.horizon.clone());
                    acks.push(ack);
                    acks.extend(data.acks.iter().map(String::as_str));
                }
            }
            for text in acks {
                let stored = checkpoints::advance(tx, &Ack::parse(text)?)?;
                touched.insert(stored.kind);
            }
        }
        for kind in touched {
            outcome.acks.extend(checkpoints::get(tx, &kind)?);
        }
        outcome.shared_withdrawn = shared::unreferenced(tx, &left_shares)?;
        Ok(outcome)
    })
}

/// Apply a shared-album line; returns the ack the line carries (the snapshot carries none).
/// `left` collects the photos a removal may have left unheld by every shared album.
fn apply_shared<'a>(
    tx: &rusqlite::Transaction<'_>,
    line: &'a SyncLine,
    left: &mut Vec<String>,
) -> Result<Option<&'a str>, StoreError> {
    Ok(match line {
        SyncLine::SharedAlbum { data, ack } => {
            shared::upsert_album(tx, data)?;
            Some(ack.as_str())
        }
        SyncLine::SharedAlbumDelete { data, ack } => {
            left.extend(shared::delete_album(tx, &data.share_id, &data.album_id)?);
            Some(ack.as_str())
        }
        SyncLine::SharedAlbumMember { data, ack } => {
            shared::upsert_member(tx, data)?;
            Some(ack.as_str())
        }
        SyncLine::SharedAlbumMemberDelete { data, ack } => {
            shared::delete_member(tx, &data.share_id, &data.album_id, &data.image_id)?;
            left.push(data.image_id.clone());
            Some(ack.as_str())
        }
        SyncLine::SharedAlbumSnapshot { data } => {
            left.extend(shared::keep_shares(tx, &data.share_ids)?);
            None
        }
        // The caller sends shared lines only.
        _ => None,
    })
}
