//! What every photo-path call does with its list of keys: the bound on the list, the parse of
//! each key, concurrent work in input order and the count of the call (`INTERFACE.md`
//! section 3).
//!
//! A call answers 200 with one entry per key, in input order; a key that fails is an entry with
//! an `error`, never a failed call. Items run concurrently, at most
//! [`AppState::blocking_limit`] of a call, and at most that many in the whole process (the
//! semaphore of the state), because their file work runs on tokio's blocking pool
//! ([`on_blocking`]), which this keeps from filling with one big call.

use std::future::Future;
use std::path::{Path, PathBuf};

use axum::Json;
use futures_util::StreamExt;
use futures_util::stream;
use op_media::exiftool::{Busy, ExifToolError};
use op_storage::keys::StorageKey;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use uuid::Uuid;

use crate::errors::ApiError;
use crate::metrics::CallOutcome;
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

/// The most keys one call takes; one more is a 422.
pub const MAX_ITEMS: usize = 512;

/// The name of a call, for its metric, and the field its error entries echo the key in.
#[derive(Debug, Clone, Copy)]
pub struct Call {
    name: &'static str,
    key_field: &'static str,
}

impl Call {
    /// A call named `name` whose error entries carry the key as `key`.
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            key_field: "key",
        }
    }

    /// The same call, its error entries carrying the key as `field` (`keep` names it `from`).
    #[must_use]
    pub const fn echoing(self, field: &'static str) -> Self {
        Self {
            key_field: field,
            ..self
        }
    }
}

/// Run `work` for every key of `keys` and answer the call.
///
/// A key that [`StorageKey::parse`] refuses is a `bad_key` entry and `work` is not called for it.
/// `work` gets the parsed key and answers the entry's object (`Ok`) or an [`ItemError`]; the
/// call counts once in `photo_path_calls_total{call,outcome}`.
///
/// # Errors
///
/// A 422 [`ApiError`] when `keys` holds more than [`MAX_ITEMS`] keys.
pub async fn run_items<T, F, Fut>(
    state: &AppState,
    call: Call,
    keys: &[String],
    work: F,
) -> Result<Json<ItemResults>, ApiError>
where
    T: Serialize,
    F: Fn(StorageKey) -> Fut,
    Fut: Future<Output = Result<T, ItemError>>,
{
    if keys.len() > MAX_ITEMS {
        state
            .metrics
            .photo_path_call(call.name, CallOutcome::Rejected);
        return Err(too_many(keys.len()));
    }
    let work = &work;
    let entries: Vec<(Value, bool)> = stream::iter(keys.iter().cloned())
        .map(|raw| async move { one(state, call, &raw, work).await })
        .buffered(state.blocking_limit)
        .collect()
        .await;
    let failed = entries.iter().any(|(_, failed)| *failed);
    state.metrics.photo_path_call(
        call.name,
        if failed {
            CallOutcome::ItemErrors
        } else {
            CallOutcome::Ok
        },
    );
    Ok(Json(ItemResults {
        results: entries.into_iter().map(|(entry, _)| entry).collect(),
    }))
}

/// One call's turn at the ExifTool pool: at most as many of its reads at once as the pool has
/// processes.
///
/// The pool admits `pool_size + OP_EXIFTOOL_MAX_WAITING` reads and refuses the next with `busy`
/// (its back pressure on callers). A call of up to [`MAX_ITEMS`] keys must not refuse itself, so
/// its items wait here for a turn instead of all reaching the pool at once; a second caller's
/// reads still meet the pool's own limit. Hashing and the other file work of an item are not
/// held to it.
#[derive(Debug)]
pub struct PoolReads(Semaphore);

impl PoolReads {
    /// The turns of one call.
    #[must_use]
    pub fn for_call(state: &AppState) -> Self {
        Self(Semaphore::new(state.exiftool.pool_size()))
    }

    /// Wait for a turn, then run `read` (a future not yet polled).
    ///
    /// # Errors
    ///
    /// [`ExifToolError::Closed`] when the turns were closed, else the error of `read`.
    pub async fn read<T>(
        &self,
        read: impl Future<Output = Result<T, ExifToolError>>,
    ) -> Result<T, ExifToolError> {
        let _turn = self.0.acquire().await.map_err(|_| ExifToolError::Closed)?;
        read.await
    }
}

/// The item error of an ExifTool read that did not answer: `busy` under load, `unavailable` for
/// every other outage (logged as `what` failing).
#[must_use]
pub fn pool_failure(error: &ExifToolError, what: &str) -> ItemError {
    match error {
        ExifToolError::Busy(Busy::QueueFull | Busy::WaitedTooLong) => {
            ItemError::new(ErrorKind::Failed, "busy")
        }
        error => {
            tracing::warn!(%error, "{what} failed");
            ItemError::new(ErrorKind::Failed, "unavailable")
        }
    }
}

/// An empty folder for one item's files, under the host's temporary folder; the caller removes it
/// with [`remove_scratch`].
///
/// # Errors
///
/// [`ErrorKind::Failed`] when the folder cannot be made.
pub async fn scratch_dir() -> Result<PathBuf, ItemError> {
    let dir = std::env::temp_dir().join(format!("op-photo-path-{}", Uuid::new_v4()));
    let made = dir.clone();
    on_blocking(move || std::fs::create_dir(&made))
        .await?
        .map_err(|e| ItemError::new(ErrorKind::Failed, format!("no scratch folder: {e}")))?;
    Ok(dir)
}

/// Remove a folder [`scratch_dir`] made; a folder that stays is logged, never an item's failure.
pub async fn remove_scratch(dir: PathBuf) {
    let gone = on_blocking(move || remove_all(&dir)).await;
    if let Err(error) = gone {
        tracing::warn!(detail = %error.detail, "scratch folder was not removed");
    }
}

fn remove_all(dir: &Path) {
    if let Err(error) = std::fs::remove_dir_all(dir) {
        tracing::warn!(%error, "scratch folder was not removed");
    }
}

/// Run file work on tokio's blocking pool and wait for it. A panic in it is a `failed` item, not
/// a failed call.
///
/// # Errors
///
/// [`ErrorKind::Failed`] when the blocking task panicked or was cancelled.
pub async fn on_blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, ItemError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| ItemError::new(ErrorKind::Failed, format!("file work did not finish: {e}")))
}

async fn one<T, F, Fut>(state: &AppState, call: Call, raw: &str, work: &F) -> (Value, bool)
where
    T: Serialize,
    F: Fn(StorageKey) -> Fut,
    Fut: Future<Output = Result<T, ItemError>>,
{
    let outcome = match StorageKey::parse(raw) {
        Err(e) => Err(ItemError::from(e)),
        Ok(key) => match state.blocking.acquire().await {
            Err(_) => Err(ItemError::new(ErrorKind::Failed, "the front is stopping")),
            Ok(_permit) => work(key).await,
        },
    };
    match outcome.and_then(|value| {
        serde_json::to_value(value)
            .map_err(|e| ItemError::new(ErrorKind::Failed, format!("answer not encodable: {e}")))
    }) {
        Ok(entry) => (entry, false),
        Err(error) => (error_entry(call, raw, &error), true),
    }
}

fn error_entry(call: Call, raw: &str, error: &ItemError) -> Value {
    json!({ call.key_field: raw, "error": error })
}

fn too_many(count: usize) -> ApiError {
    body_field_refusal(
        "keys",
        None,
        format!("at most {MAX_ITEMS} keys per call, got {count}"),
        "too_long",
    )
}
