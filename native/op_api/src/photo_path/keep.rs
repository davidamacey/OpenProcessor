//! `POST /internal/photo-path/v1/keep` (`INTERFACE.md` section 3.3): keep a project's uploads in
//! the durable store under their content key.
//!
//! The store's own code does the work ([`op_storage::durable::Durable::make_durable`]): on the compose store, whose
//! `landing` folder is inside it, keeping is a hard link and never a copy. This module only
//! reads the landing key, checks it belongs to the project, and turns the store's answer into
//! the call's entry.

use std::fmt::Display;
use std::io;
use std::path::PathBuf;
use std::str::FromStr;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use object_store::ObjectStoreExt;
use op_local_file::{KeyError, check_original};
use op_storage::error::StorageError;
use op_storage::keys::{ContentHash, ProjectId, Root, StorageKey};
use op_storage::landing::{LandedPhoto, Landing};
use op_storage::local::LocalRoots;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::errors::ApiError;
use crate::photo_path::items::{Call, on_blocking, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults};
use crate::state::AppState;

/// The route of the call, merged into [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/keep", post(keep))
}

/// The body of the call: the project the files go to and the keys to keep.
#[derive(Debug, Deserialize)]
struct KeepRequest {
    project_key: i64,
    keys: Vec<String>,
}

/// One kept file. `key` is the Rust key of the object, `created` is `false` when the same
/// content was already there.
#[derive(Debug, Serialize)]
struct Kept {
    from: String,
    key: String,
    size: u64,
    created: bool,
}

async fn keep(
    State(state): State<AppState>,
    Json(request): Json<KeepRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    let project = ProjectId(request.project_key);
    let call = Call::new("keep").echoing("from");
    run_items(&state, call, &request.keys, |key| {
        keep_one(&state, project, key)
    })
    .await
}

async fn keep_one(
    state: &AppState,
    project: ProjectId,
    key: StorageKey,
) -> Result<Kept, ItemError> {
    match key.root() {
        Root::Landing => keep_landed(state, project, &key).await,
        Root::Projects => copy_original(state, project, &key).await,
        _ => Err(ItemError::new(
            ErrorKind::BadKey,
            format!("{key} is neither a landing key nor the key of a kept original"),
        )),
    }
}

/// The parts of `landing/<project>/<sha256>.<upload id>.<index>`.
struct LandingName {
    project: i64,
    sha256: ContentHash,
}

impl LandingName {
    fn parse(key: &StorageKey) -> Result<Self, ItemError> {
        let bad = || {
            ItemError::new(
                ErrorKind::BadKey,
                format!("{key} is not landing/<project>/<sha256>.<upload id>.<index>"),
            )
        };
        let mut segments = key.segments();
        let (Some(project), Some(name), None) = (segments.next(), segments.next(), segments.next())
        else {
            return Err(bad());
        };
        let mut parts = name.split('.');
        let (Some(hash), Some(upload), Some(index), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(bad());
        };
        let upload_is_canonical =
            Uuid::parse_str(upload).is_ok_and(|id| id.hyphenated().to_string() == upload);
        match (
            decimal::<i64>(project),
            parse_hash(hash),
            decimal::<u32>(index),
        ) {
            (Some(project), Some(sha256), Some(_)) if upload_is_canonical => {
                Ok(Self { project, sha256 })
            }
            _ => Err(bad()),
        }
    }
}

/// `text` as a number written the one way `to_string` writes it: digits only, no sign, no
/// leading zero.
fn decimal<T: FromStr + Display>(text: &str) -> Option<T> {
    let number: T = text.parse().ok()?;
    (text.bytes().all(|b| b.is_ascii_digit()) && number.to_string() == text).then_some(number)
}

/// 64 lower-case hex characters. Every character is checked first because
/// `u8::from_str_radix` also accepts a leading `+`.
fn parse_hash(text: &str) -> Option<ContentHash> {
    if text.len() != 64 || !text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut bytes = [0_u8; 32];
    for (slot, pair) in bytes.iter_mut().zip(text.as_bytes().chunks(2)) {
        *slot = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(ContentHash(bytes))
}

/// Where a landing key's file stands.
enum Landed {
    Present { path: PathBuf, size: u64 },
    Gone,
}

fn is_missing(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

fn locate(roots: &LocalRoots, key: &StorageKey) -> Result<Landed, ItemError> {
    let path = match roots.resolve(key) {
        Ok(path) => path,
        Err(KeyError::Unresolvable { source, .. }) if is_missing(&source) => {
            return Ok(Landed::Gone);
        }
        Err(e) => return Err(e.into()),
    };
    match std::fs::metadata(&path) {
        Ok(meta) if meta.is_file() => Ok(Landed::Present {
            path,
            size: meta.len(),
        }),
        Ok(_) => Err(ItemError::new(
            ErrorKind::NotReadable,
            format!("{key} is not a file"),
        )),
        Err(e) if is_missing(&e) => Ok(Landed::Gone),
        Err(e) => Err(ItemError::new(
            ErrorKind::NotReadable,
            format!("{key}: {e}"),
        )),
    }
}

async fn keep_landed(
    state: &AppState,
    project: ProjectId,
    key: &StorageKey,
) -> Result<Kept, ItemError> {
    let name = LandingName::parse(key)?;
    if name.project != project.0 {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            format!("{key} belongs to project {}, not {project}", name.project),
        ));
    }
    let roots = std::sync::Arc::clone(&state.roots);
    let located = {
        let key = key.clone();
        on_blocking(move || locate(&roots, &key)).await??
    };
    let Landed::Present { path, size } = located else {
        return already_kept(state, key, StorageKey::original(project, &name.sha256)).await;
    };
    let photo = LandedPhoto {
        project,
        key: key.clone(),
        path,
        size,
        sha256: name.sha256,
    };
    let object = state
        .durable
        .make_durable(&photo)
        .await
        .map_err(store_error)?;
    Landing::new(&state.roots)
        .remove(&photo)
        .await
        .map_err(|e| ItemError::new(ErrorKind::Failed, e.to_string()))?;
    Ok(Kept {
        from: key.to_string(),
        key: object.key.to_string(),
        size: object.size,
        created: object.created,
    })
}

/// A repeated call: the landing file is gone, so the object under the content key is the answer.
async fn already_kept(
    state: &AppState,
    from: &StorageKey,
    target: StorageKey,
) -> Result<Kept, ItemError> {
    match state.durable.store().head(target.as_path()).await {
        Ok(meta) => Ok(Kept {
            from: from.to_string(),
            key: target.to_string(),
            size: meta.size,
            created: false,
        }),
        Err(object_store::Error::NotFound { .. }) => Err(ItemError::new(
            ErrorKind::NotFound,
            format!("{from} is not in the landing folder and {target} is not in the store"),
        )),
        Err(e) => Err(ItemError::new(
            ErrorKind::Failed,
            format!("head of {target}: {e}"),
        )),
    }
}

/// What the store's refusal means to the caller.
fn store_error(error: StorageError) -> ItemError {
    let kind = match &error {
        StorageError::SizeMismatch { .. } => ErrorKind::Conflict,
        StorageError::Io { source, .. } if is_missing(source) => ErrorKind::NotFound,
        StorageError::Io { .. } => ErrorKind::NotReadable,
        StorageError::NotFound { .. } => ErrorKind::NotFound,
        StorageError::Store {
            source: object_store::Error::NotFound { .. },
            ..
        } => ErrorKind::NotFound,
        _ => ErrorKind::Failed,
    };
    ItemError::new(kind, error.to_string())
}

/// Another project's kept original, for a project combine: the store's `copy_if_not_exists`
/// (on a local store a hard link), then both sizes must agree.
async fn copy_original(
    state: &AppState,
    project: ProjectId,
    from: &StorageKey,
) -> Result<Kept, ItemError> {
    let source_project = check_original(from.as_str())?;
    if source_project == project.0 {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            format!("{from} is an original of project {project} itself"),
        ));
    }
    let hash =
        from.segments().last().and_then(parse_hash).ok_or_else(|| {
            ItemError::new(ErrorKind::BadKey, format!("{from} has no content hash"))
        })?;
    let to = StorageKey::original(project, &hash);
    let store = state.durable.store();
    let created = match store.copy_if_not_exists(from.as_path(), to.as_path()).await {
        Ok(()) => true,
        Err(object_store::Error::AlreadyExists { .. }) => false,
        Err(object_store::Error::NotFound { .. }) => return Err(missing_source(from)),
        Err(e) => {
            return Err(ItemError::new(
                ErrorKind::Failed,
                format!("copying {from} to {to}: {e}"),
            ));
        }
    };
    let size_of = |key: &StorageKey| {
        let key = key.clone();
        async move {
            store
                .head(key.as_path())
                .await
                .map(|meta| meta.size)
                .map_err(|e| match e {
                    object_store::Error::NotFound { .. } if key == *from => missing_source(from),
                    e => ItemError::new(ErrorKind::Failed, format!("head of {key}: {e}")),
                })
        }
    };
    let (source_size, size) = (size_of(from).await?, size_of(&to).await?);
    if source_size != size {
        return Err(ItemError::new(
            ErrorKind::Conflict,
            format!("{to} holds {size} bytes, {from} holds {source_size}"),
        ));
    }
    Ok(Kept {
        from: from.to_string(),
        key: to.to_string(),
        size,
        created,
    })
}

fn missing_source(from: &StorageKey) -> ItemError {
    ItemError::new(ErrorKind::NotFound, format!("{from} is not in the store"))
}
