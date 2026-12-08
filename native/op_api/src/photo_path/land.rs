//! The fetch of object-store photos into the landing folder (`INTERFACE.md` section 3.4).
//!
//! Python names objects of the person's buckets; Rust downloads each allowed one once, streaming
//! it into the landing folder while the SHA-256 is computed, and answers the landing key with both
//! hashes. The settings and their meaning are the `OP_S3_*` ones the Python fetch read before.
//!
//! An object of the store's own bucket is a direct upload waiting under `incoming/`: it is fetched
//! through [`op_storage::incoming::fetch`] without the allow list, and any other key of that bucket
//! is refused.
//!
//! Two bounds hold the load: at most `OP_S3_FETCH_WORKERS` objects are in work at once in the
//! whole process, and the megabytes of the objects being downloaded never pass
//! `OP_S3_INFLIGHT_MB` (an object waits for its share before its first byte, and keeps it until
//! its answer is made; one bigger than the whole share runs alone).
//!
//! Items are not storage keys, so this call does its own item loop instead of
//! [`crate::photo_path::items::run_items`]: the same rules (at most 512 per call, a failed item is
//! an entry with `error`, answers in input order, one count in `photo_path_calls_total`).

use std::sync::Arc;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt;
use futures_util::stream::FuturesOrdered;
use op_config::Env;
use op_media::imohash::hash_file;
use op_storage::durable::Durable;
use op_storage::error::StorageError;
use op_storage::incoming;
use op_storage::keys::ProjectId;
use op_storage::landing::{LandedPart, Landing};
use op_storage::source_objects::{Allowlist, ObjectBody, SourceConfig, SourceError, SourceObjects};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use uuid::Uuid;

use crate::errors::ApiError;
use crate::metrics::CallOutcome;
use crate::photo_path::fingerprint::sha256_of;
use crate::photo_path::items::{MAX_ITEMS, on_blocking};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::settings::{SettingsError, positive};
use crate::state::AppState;

/// Buckets and key prefixes that may be read, as `bucket[/prefix],...`; empty means S3 is off.
pub const S3_ALLOWED: &str = "OP_S3_ALLOWED";
/// An S3-compatible server; unset is Amazon S3.
pub const S3_ENDPOINT_URL: &str = "OP_S3_ENDPOINT_URL";
/// The region of the buckets.
pub const S3_REGION: &str = "OP_S3_REGION";
/// Address buckets as `endpoint/bucket/key`.
pub const S3_PATH_STYLE: &str = "OP_S3_PATH_STYLE";
/// The largest object that is fetched, in MiB.
pub const S3_MAX_OBJECT_MB: &str = "OP_S3_MAX_OBJECT_MB";
/// The MiB of objects that may be downloading at once.
pub const S3_INFLIGHT_MB: &str = "OP_S3_INFLIGHT_MB";
/// Objects fetched at once in this process.
pub const S3_FETCH_WORKERS: &str = "OP_S3_FETCH_WORKERS";

const DEFAULT_MAX_OBJECT_MB: u64 = 256;
const DEFAULT_INFLIGHT_MB: u64 = 256;
const DEFAULT_FETCH_WORKERS: u64 = 8;
const MIB: u64 = 1024 * 1024;
const CALL: &str = "land";
/// Where a direct upload waits in the store's own bucket.
const INCOMING_PREFIX: &str = "incoming/";
/// The path of the call on the internal listener.
pub const PATH: &str = "/internal/photo-path/v1/land";

/// The settings of the fetch (`OP_S3_*`). Credentials are not here: the client reads the
/// process's `AWS_*` variables itself, so printing the settings shows none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LandSettings {
    /// The buckets, endpoint, region and addressing.
    pub source: SourceConfig,
    /// The largest object, in MiB.
    pub max_object_mb: u64,
    /// The MiB that may be downloading at once.
    pub inflight_mb: u32,
    /// Objects in work at once.
    pub fetch_workers: usize,
}

impl LandSettings {
    /// Read the settings.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] naming the variable that is refused: a number that does not parse or is
    /// zero, a flag that is not one of `1 true yes on 0 false no off`.
    pub fn from_env(env: &Env) -> Result<Self, SettingsError> {
        let text = |key: &str| -> Result<Option<String>, SettingsError> {
            Ok(Some(env.get(key, String::new())?).filter(|value| !value.trim().is_empty()))
        };
        let inflight = positive(env, S3_INFLIGHT_MB, DEFAULT_INFLIGHT_MB)?;
        let workers = positive(env, S3_FETCH_WORKERS, DEFAULT_FETCH_WORKERS)?;
        let max_mb = positive(env, S3_MAX_OBJECT_MB, DEFAULT_MAX_OBJECT_MB)?;
        if max_mb.checked_mul(MIB).is_none() {
            return Err(too_large(S3_MAX_OBJECT_MB));
        }
        Ok(Self {
            source: SourceConfig {
                allowed: Allowlist::parse(&env.get(S3_ALLOWED, String::new())?),
                endpoint_url: text(S3_ENDPOINT_URL)?,
                region: text(S3_REGION)?,
                path_style: flag(env, S3_PATH_STYLE)?,
            },
            max_object_mb: max_mb,
            inflight_mb: u32::try_from(inflight).map_err(|_| too_large(S3_INFLIGHT_MB))?,
            fetch_workers: usize::try_from(workers).map_err(|_| too_large(S3_FETCH_WORKERS))?,
        })
    }
}

fn too_large(key: &'static str) -> SettingsError {
    SettingsError::Invalid {
        key,
        reason: "too large".into(),
    }
}

/// The flag spellings Python's `env_bool` accepts.
fn flag(env: &Env, key: &'static str) -> Result<bool, SettingsError> {
    match env.get(key, String::new())?.to_lowercase().as_str() {
        "" | "0" | "false" | "no" | "off" => Ok(false),
        "1" | "true" | "yes" | "on" => Ok(true),
        other => Err(SettingsError::Invalid {
            key,
            reason: format!(
                "not a boolean (use 1, true, yes, on, 0, false, no or off), got {other:?}"
            ),
        }),
    }
}

/// What the fetch shares between requests: the buckets' client and the two bounds.
#[derive(Debug, Clone)]
pub struct LandState {
    sources: Arc<SourceObjects>,
    max_object_mb: u64,
    inflight: Arc<Semaphore>,
    inflight_units: u32,
    workers: Arc<Semaphore>,
}

impl LandState {
    /// The state for `settings`, reading the buckets through `object_store`.
    #[must_use]
    pub fn new(settings: &LandSettings) -> Self {
        Self::with_sources(settings, SourceObjects::new(settings.source.clone()))
    }

    /// The state for `settings` over a client the caller built (tests).
    #[must_use]
    pub fn with_sources(settings: &LandSettings, sources: SourceObjects) -> Self {
        Self {
            sources: Arc::new(sources),
            max_object_mb: settings.max_object_mb,
            inflight: Arc::new(Semaphore::new(settings.inflight_mb as usize)),
            inflight_units: settings.inflight_mb,
            workers: Arc::new(Semaphore::new(settings.fetch_workers)),
        }
    }

    fn max_object_bytes(&self) -> u64 {
        self.max_object_mb * MIB
    }

    fn refuse_large(&self, size: u64) -> Result<(), ItemError> {
        if size > self.max_object_bytes() {
            Err(ItemError::new(
                ErrorKind::TooLarge,
                format!(
                    "{size} bytes exceeds OP_S3_MAX_OBJECT_MB ({})",
                    self.max_object_mb
                ),
            ))
        } else {
            Ok(())
        }
    }

    /// Wait for the megabytes of an object of `size` bytes (at least one, at most the whole
    /// share, so an object bigger than the share still runs, alone). Waiters are served in
    /// order.
    async fn hold_inflight(&self, size: u64) -> Result<OwnedSemaphorePermit, ItemError> {
        let units = u32::try_from(size.div_ceil(MIB).max(1))
            .unwrap_or(u32::MAX)
            .min(self.inflight_units);
        Arc::clone(&self.inflight)
            .acquire_many_owned(units)
            .await
            .map_err(|_| stopping())
    }
}

fn stopping() -> ItemError {
    ItemError::new(ErrorKind::Failed, "the front is stopping")
}

/// The route of the call, merged into the router of [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route(PATH, post(land))
}

#[derive(Debug, Deserialize)]
struct LandRequest {
    project_key: i64,
    objects: Vec<ObjectRef>,
}

/// An object version: the fields of Python's `ObjectRef`. An empty `etag` means "no check".
#[derive(Debug, Deserialize)]
struct ObjectRef {
    bucket: String,
    key: String,
    #[serde(default)]
    etag: String,
    #[serde(default)]
    version_id: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Serialize)]
struct Landed {
    bucket: String,
    key: String,
    etag: String,
    version_id: Option<String>,
    landing_key: String,
    extension: String,
    size: u64,
    imohash: String,
    sha256: String,
}

/// What every item of one call shares.
struct LandCall<'a> {
    land: &'a LandState,
    /// The durable store: its own bucket's `incoming/` prefix is read without the allow list.
    durable: &'a Durable,
    landing: Landing,
    project: ProjectId,
    upload: Uuid,
}

async fn land(
    State(state): State<AppState>,
    Json(request): Json<LandRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    if let Some(refused) = refusal(&request) {
        state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
        return Err(refused);
    }
    let call = LandCall {
        land: &state.land,
        durable: &state.durable,
        landing: Landing::new(&state.roots),
        project: ProjectId(request.project_key),
        upload: Uuid::new_v4(),
    };
    let call = &call;
    let entries = land_all(call, &request.objects).await;
    let failed = entries.iter().any(|(_, failed)| *failed);
    state.metrics.photo_path_call(
        CALL,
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

/// All items of a call, at once (the bounds are the semaphores of [`LandState`]), answers in
/// input order.
async fn land_all(call: &LandCall<'_>, objects: &[ObjectRef]) -> Vec<(Value, bool)> {
    let mut pending = FuturesOrdered::new();
    for (index, object) in objects.iter().enumerate() {
        pending.push_back(entry(call, index, object));
    }
    pending.collect().await
}

/// One entry of the answer, and whether it is an error.
async fn entry(call: &LandCall<'_>, index: usize, object: &ObjectRef) -> (Value, bool) {
    let index = u32::try_from(index).unwrap_or(u32::MAX);
    match land_one(call, index, object).await {
        Ok(landed) => (serde_json::to_value(landed).unwrap_or(Value::Null), false),
        Err(error) => (
            json!({"bucket": object.bucket, "key": object.key, "error": error}),
            true,
        ),
    }
}

fn refusal(request: &LandRequest) -> Option<ApiError> {
    if request.project_key < 1 {
        return Some(body_field_refusal(
            "project_key",
            None,
            "must be at least 1",
            "greater_than_equal",
        ));
    }
    (request.objects.len() > MAX_ITEMS).then(|| {
        body_field_refusal(
            "objects",
            None,
            format!(
                "at most {MAX_ITEMS} objects per call, got {}",
                request.objects.len()
            ),
            "too_long",
        )
    })
}

/// Fetch one object. Whatever fails, no landing file is left behind by this function (a part cut
/// off by a client that hangs up is the reconcile tick's, as for an upload).
async fn land_one(
    call: &LandCall<'_>,
    index: u32,
    object: &ObjectRef,
) -> Result<Landed, ItemError> {
    let sources = &call.land.sources;
    let (bucket, key) = (object.bucket.as_str(), object.key.as_str());
    if call.durable.bucket() == Some(bucket) {
        return land_own_bucket(call, index, object).await;
    }
    let version = object.version_id.as_deref().filter(|v| !v.is_empty());
    sources.check(bucket, key).map_err(item_error)?;
    let _worker = call.land.workers.acquire().await.map_err(|_| stopping())?;
    let declared = match object.size {
        Some(size) => size,
        None => {
            sources
                .head(bucket, key, version)
                .await
                .map_err(item_error)?
                .size
        }
    };
    call.land.refuse_large(declared)?;
    let _held = call.land.hold_inflight(declared).await?;
    let (info, body) = sources
        .open(bucket, key, version)
        .await
        .map_err(item_error)?;
    call.land.refuse_large(info.size)?;
    let part = write_part(call, index, body, info.size).await?;
    let (landing_key, imohash, sha256, size) = name_and_hash(call, part).await?;
    Ok(Landed {
        bucket: object.bucket.clone(),
        key: object.key.clone(),
        etag: info
            .etag
            .unwrap_or_else(|| object.etag.trim_matches('"').to_owned()),
        version_id: info.version_id.or_else(|| version.map(str::to_owned)),
        landing_key,
        extension: extension_of(key),
        size,
        imohash,
        sha256,
    })
}

/// The store's own bucket holds the photos of a direct upload under `incoming/`; nothing else of it
/// is read by this call. No allow list applies (the bucket is the deployment's, not the person's),
/// and the size limit and the in-flight bound are the ones of any other object.
async fn land_own_bucket(
    call: &LandCall<'_>,
    index: u32,
    object: &ObjectRef,
) -> Result<Landed, ItemError> {
    let key = object.key.as_str();
    if !key.starts_with(INCOMING_PREFIX) {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            format!("the store's own bucket is read only under {INCOMING_PREFIX}"),
        ));
    }
    let _worker = call.land.workers.acquire().await.map_err(|_| stopping())?;
    // Without a declared size the whole limit is held: the fetch's own `head` is the only
    // other source and it is not shared with this bound.
    let declared = object.size.unwrap_or_else(|| call.land.max_object_bytes());
    call.land.refuse_large(declared)?;
    let _held = call.land.hold_inflight(declared).await?;
    let fetched = incoming::fetch(
        call.durable,
        key,
        call.land.max_object_bytes(),
        &call.landing,
    )
    .await
    .map_err(|e| incoming_error(&e))?;
    let path = fetched.path().to_path_buf();
    let hashed = on_blocking({
        let path = path.clone();
        move || sha256_of(&path)
    })
    .await
    .and_then(|hashed| hashed);
    let (size, sha256) = match hashed {
        Ok(hashed) => hashed,
        Err(e) => {
            if let Err(remove) = fetched.remove().await {
                tracing::warn!(error = %remove, "a fetched incoming file could not be removed");
            }
            return Err(e);
        }
    };
    let part = LandedPart {
        upload_id: call.upload,
        index,
        path: path.clone(),
        size,
        sha256,
    };
    let named = name_and_hash(call, part).await;
    if let Some(folder) = path.parent() {
        // `fetch` made a folder of its own for the file; it is empty now.
        let _ = tokio::fs::remove_dir(folder).await;
    }
    let (landing_key, imohash, sha256, size) = named?;
    Ok(Landed {
        bucket: object.bucket.clone(),
        key: object.key.clone(),
        etag: object.etag.trim_matches('"').to_owned(),
        version_id: object.version_id.clone().filter(|v| !v.is_empty()),
        landing_key,
        extension: extension_of(key),
        size,
        imohash,
        sha256,
    })
}

/// The item error of a failed `incoming::fetch`. A refusal for size is `too_large`, as for any
/// other object; every other refusal (a key of another form) is `not_allowed`.
fn incoming_error(error: &StorageError) -> ItemError {
    let kind = match error {
        StorageError::NotFound { .. } => ErrorKind::NotFound,
        StorageError::Refused { reason, .. } if reason.starts_with("larger than") => {
            ErrorKind::TooLarge
        }
        StorageError::Refused { .. } => ErrorKind::NotAllowed,
        _ => ErrorKind::Failed,
    };
    ItemError::new(kind, error.to_string())
}

/// Stream the body into one part file, hashing as it goes; a failure or an object bigger than the
/// limit removes the part.
async fn write_part(
    call: &LandCall<'_>,
    index: u32,
    mut body: ObjectBody,
    expected: u64,
) -> Result<LandedPart, ItemError> {
    let mut part = call.landing.begin_part(call.upload, index);
    let mut total = 0_u64;
    while let Some(chunk) = body.next().await {
        let failure = match chunk {
            Err(e) => item_error(e),
            Ok(bytes) => {
                total += bytes.len() as u64;
                if let Err(e) = call.land.refuse_large(total) {
                    e
                } else {
                    match part.write(&bytes).await {
                        Ok(()) => continue,
                        Err(e) => ItemError::new(ErrorKind::Failed, e.to_string()),
                    }
                }
            }
        };
        if let Err(e) = part.discard().await {
            tracing::warn!(error = %e, "a half-fetched landing part could not be removed");
        }
        return Err(failure);
    }
    let landed = part
        .finish()
        .await
        .map_err(|e| ItemError::new(ErrorKind::Failed, e.to_string()))?;
    if landed.size != expected {
        forget_file(&landed.path).await;
        return Err(ItemError::new(
            ErrorKind::Failed,
            format!("the object is {expected} bytes but {} arrived", landed.size),
        ));
    }
    Ok(landed)
}

/// Give the part its content name and take the duplicate hash of the landed file.
async fn name_and_hash(
    call: &LandCall<'_>,
    part: LandedPart,
) -> Result<(String, String, String, u64), ItemError> {
    name_by_content_and_hash(&call.landing, call.project, part).await
}

/// Give the part its content name under `project` and take the duplicate hash of the landed file; the
/// one tail of every call that lands a file (`land`, `land_copy`).
///
/// # Errors
///
/// [`ErrorKind::Failed`] when the part cannot be named or the landed file cannot be hashed; no file
/// of the part is left behind.
pub(crate) async fn name_by_content_and_hash(
    landing: &Landing,
    project: ProjectId,
    part: LandedPart,
) -> Result<(String, String, String, u64), ItemError> {
    let part_path = part.path.clone();
    let photo = match landing.name_by_content(project, part).await {
        Ok(photo) => photo,
        Err(e) => {
            forget_file(&part_path).await;
            return Err(ItemError::new(ErrorKind::Failed, e.to_string()));
        }
    };
    match hash_file(&photo.path).await {
        Ok(imohash) => Ok((
            photo.key.as_str().to_owned(),
            imohash.to_hex(),
            photo.sha256.to_string(),
            photo.size,
        )),
        Err(e) => {
            if let Err(remove) = landing.remove(&photo).await {
                tracing::warn!(error = %remove, "a landed photo could not be removed");
            }
            Err(ItemError::new(
                ErrorKind::Failed,
                format!("the landed file cannot be hashed: {e}"),
            ))
        }
    }
}

async fn forget_file(path: &std::path::Path) {
    if let Err(e) = tokio::fs::remove_file(path).await
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(error = %e, "a landing file could not be removed");
    }
}

/// The error value of an item for each failure of the client, with the Python kind it stands for:
/// `gone` is `not_found`, `forbidden` and the allow list are `not_allowed`, `fetch_error` is
/// `failed`.
fn item_error(error: SourceError) -> ItemError {
    let kind = match &error {
        SourceError::NotConfigured | SourceError::NotAllowed { .. } | SourceError::Forbidden(_) => {
            ErrorKind::NotAllowed
        }
        SourceError::BadKey { .. } => ErrorKind::BadKey,
        SourceError::Gone(_) => ErrorKind::NotFound,
        SourceError::Failed(_) => ErrorKind::Failed,
    };
    ItemError::new(kind, error.to_string())
}

/// The extension of the object's file name, lower case with its dot; empty when it has none.
fn extension_of(key: &str) -> String {
    let name = key.rsplit('/').next().unwrap_or(key);
    name.rfind('.')
        .map_or_else(String::new, |dot| name[dot..].to_lowercase())
}

#[cfg(test)]
mod tests {
    use futures_util::future::poll_immediate;

    use super::*;

    fn settings(pairs: &[(&str, &str)]) -> Result<LandSettings, SettingsError> {
        LandSettings::from_env(&Env::from_pairs(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned())),
        ))
    }

    fn state(inflight_mb: u32) -> LandState {
        let mut s = settings(&[]).unwrap();
        s.inflight_mb = inflight_mb;
        LandState::new(&s)
    }

    #[test]
    fn the_defaults_are_the_python_ones_and_s3_is_off() {
        let s = settings(&[]).unwrap();
        assert!(s.source.allowed.is_empty());
        assert_eq!(
            (s.max_object_mb, s.inflight_mb, s.fetch_workers),
            (256, 256, 8)
        );
        assert_eq!(s.source.endpoint_url, None);
        assert!(!s.source.path_style);
    }

    #[test]
    fn every_setting_is_read_under_its_name() {
        let s = settings(&[
            (S3_ALLOWED, "b/p/"),
            (S3_ENDPOINT_URL, "http://minio:9000"),
            (S3_REGION, "eu-west-1"),
            (S3_PATH_STYLE, "Yes"),
            (S3_MAX_OBJECT_MB, "3"),
            (S3_INFLIGHT_MB, "4"),
            (S3_FETCH_WORKERS, "5"),
        ])
        .unwrap();
        assert!(s.source.allowed.allows("b", "p/x.jpg"));
        assert_eq!(s.source.endpoint_url.as_deref(), Some("http://minio:9000"));
        assert_eq!(s.source.region.as_deref(), Some("eu-west-1"));
        assert!(s.source.path_style);
        assert_eq!((s.max_object_mb, s.inflight_mb, s.fetch_workers), (3, 4, 5));
    }

    #[test]
    fn a_bad_value_names_the_variable() {
        for (key, value) in [
            (S3_MAX_OBJECT_MB, "0"),
            (S3_INFLIGHT_MB, "x"),
            (S3_FETCH_WORKERS, "0"),
            (S3_PATH_STYLE, "maybe"),
        ] {
            let message = settings(&[(key, value)]).unwrap_err().to_string();
            assert!(message.contains(key), "{message}");
        }
    }

    #[test]
    fn the_extension_is_the_last_dot_of_the_file_name_in_lower_case() {
        assert_eq!(extension_of("a/b/X.JPG"), ".jpg");
        assert_eq!(extension_of("a.b/photo"), "");
        assert_eq!(extension_of("p.tar.HEIC"), ".heic");
        assert_eq!(extension_of("plain"), "");
    }

    #[tokio::test]
    async fn a_second_object_waits_while_the_first_holds_the_megabytes() {
        let land = state(2);
        let first = land.hold_inflight(2 * MIB).await.unwrap();
        let mut second = Box::pin(land.hold_inflight(MIB));
        assert!(poll_immediate(&mut second).await.is_none(), "must wait");
        drop(first);
        assert!(poll_immediate(&mut second).await.is_some(), "must run now");
    }

    #[tokio::test]
    async fn an_object_bigger_than_the_whole_share_runs_alone_and_does_not_hang() {
        let land = state(2);
        let big = poll_immediate(land.hold_inflight(10 * MIB)).await;
        let big = big.expect("clamped to the share").unwrap();
        let mut next = Box::pin(land.hold_inflight(1));
        assert!(poll_immediate(&mut next).await.is_none());
        drop(big);
        assert!(poll_immediate(&mut next).await.is_some());
    }

    #[test]
    fn a_failed_incoming_fetch_has_the_kind_of_its_cause() {
        let refused = |reason| StorageError::Refused {
            key: "k".into(),
            reason,
        };
        // The size reason is the one `incoming::fetch` gives; the kind is told by its wording.
        let size_reason = "larger than the size allowed for an upload";
        let kind = |e: StorageError| incoming_error(&e).kind;
        assert_eq!(kind(refused(size_reason)), ErrorKind::TooLarge);
        assert_eq!(
            kind(refused("not a direct upload's key")),
            ErrorKind::NotAllowed
        );
        assert_eq!(
            kind(StorageError::NotFound { key: "k".into() }),
            ErrorKind::NotFound
        );
    }

    #[test]
    fn the_refusals_have_the_kinds_the_card_names() {
        let kind = |e: SourceError| item_error(e).kind;
        assert_eq!(kind(SourceError::Gone("x".into())), ErrorKind::NotFound);
        assert_eq!(
            kind(SourceError::Forbidden("x".into())),
            ErrorKind::NotAllowed
        );
        assert_eq!(kind(SourceError::NotConfigured), ErrorKind::NotAllowed);
        assert_eq!(kind(SourceError::Failed("x".into())), ErrorKind::Failed);
    }
}
