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

use axum::Json;
use futures_util::StreamExt;
use futures_util::stream;
use op_storage::keys::StorageKey;
use serde::Serialize;
use serde_json::{Value, json};

use crate::errors::{ApiError, Loc, ValidationIssue};
use crate::metrics::CallOutcome;
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults};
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
    ApiError::validation(&[ValidationIssue {
        loc: vec![Loc::Field("body".into()), Loc::Field("keys".into())],
        msg: format!("at most {MAX_ITEMS} keys per call, got {count}"),
        kind: "too_long".into(),
    }])
}
