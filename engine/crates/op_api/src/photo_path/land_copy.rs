//! `POST /internal/photo-path/v1/land_copy`: a photo of one library landed in another library's
//! landing folder (`INTERFACE.md` section 8 of chapter 15, lane L-CP).
//!
//! Python names, for each photo, a kept original or a source file of the library the person owns,
//! the library the copy goes to and the SHA-256 the photo's record holds. Rust streams the file into
//! the landing folder while it hashes the same bytes, refuses a file whose bytes are not the
//! recorded ones, gives the landed file its content name and answers the landing key with both
//! hashes, in the shape of `land`'s answer. The landed file is then committed as any upload is.
//!
//! Only three kinds of key are read: `source/...`, the key of a kept original
//! (`projects/<key>/originals/<xx>/<sha256>`) and the kept still of a video frame
//! (`projects/<key>/derived/video/<id>/stills/<ms>.jpg`, which a send of a video to a labeling project
//! lands). A landing key, any other derived file or any other root is refused, and the file is opened without following a symbolic link (`O_NOFOLLOW`), so a link
//! put in a source folder after the key was resolved cannot lead the read out of it.
//!
//! Items are keys with more than a key to carry, so this call does its own item loop like
//! [`crate::photo_path::land`]: the same rules (at most 512 per call, a failed item is an entry
//! with `error`, answers in input order, one count in `photo_path_calls_total`), and the item's
//! turn of the process-wide `blocking` permits that [`crate::photo_path::items::run_items`] takes.

use std::fs::File;
use std::future::Future;
use std::io::Read;
use std::ops::Deref;
use std::path::Path;

use axum::body::Bytes;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt;
use futures_util::stream::FuturesOrdered;
use op_local_file::{check_original, check_video_still};
use op_storage::keys::{ProjectId, Root, StorageKey};
use op_storage::landing::{LandedPart, Landing};
use rustix::fs::{Mode, OFlags};
use rustix::io::Errno;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::errors::ApiError;
use crate::metrics::CallOutcome;
use crate::photo_path::fingerprint::file_of;
use crate::photo_path::items::{MAX_ITEMS, on_blocking};
use crate::photo_path::land::name_by_content_and_hash;
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

const CALL: &str = "land_copy";
/// The path of the call on the internal listener.
pub const PATH: &str = "/internal/photo-path/v1/land_copy";
/// The file is read, hashed and written in blocks of this many bytes.
const COPY_BLOCK: usize = 1024 * 1024;
/// The length of a SHA-256 in lower-case hex.
const SHA256_HEX: usize = 64;

/// The route of the call, merged into [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route(PATH, post(land_copy))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CopyRequest {
    items: Vec<CopyItem>,
}

/// One photo: where to read it, which library's landing folder it goes to, and the SHA-256 its
/// record holds (lower-case hex).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CopyItem {
    key: String,
    project_key: i64,
    sha256: String,
}

#[derive(Debug, Serialize)]
struct Copied {
    key: String,
    landing_key: String,
    size: u64,
    imohash: String,
    sha256: String,
}

async fn land_copy(
    State(state): State<AppState>,
    Json(request): Json<CopyRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    if let Some(refused) = refusal(&request) {
        state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
        return Err(refused);
    }
    let landing = Landing::new(&state.roots);
    let resolve = |key: StorageKey| {
        let state = &state;
        async move { file_of(state, key).await }
    };
    let entries = copy_batch(&landing, &state.blocking, &request.items, resolve).await;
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

/// The 422 of a body that breaks a rule: more than [`MAX_ITEMS`] items, a project key below 1 or a
/// SHA-256 that is not 64 lower-case hex characters.
fn refusal(request: &CopyRequest) -> Option<ApiError> {
    if request.items.len() > MAX_ITEMS {
        return Some(body_field_refusal(
            "items",
            None,
            format!(
                "at most {MAX_ITEMS} items per call, got {}",
                request.items.len()
            ),
            "too_long",
        ));
    }
    request.items.iter().enumerate().find_map(|(at, item)| {
        if item.project_key < 1 {
            Some(body_field_refusal(
                "items",
                Some(at),
                "project_key must be at least 1",
                "greater_than_equal",
            ))
        } else if !is_sha256_hex(&item.sha256) {
            Some(body_field_refusal(
                "items",
                Some(at),
                "sha256 must be 64 lower-case hex characters",
                "string_pattern_mismatch",
            ))
        } else {
            None
        }
    })
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == SHA256_HEX && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// All items at once, each holding one of `permits` while it works (the process-wide bound), answers
/// in input order. `resolve` finds the file of a key; a key that is not copyable never reaches it.
async fn copy_batch<R, Fut, L>(
    landing: &Landing,
    permits: &tokio::sync::Semaphore,
    items: &[CopyItem],
    resolve: R,
) -> Vec<(Value, bool)>
where
    R: Fn(StorageKey) -> Fut,
    Fut: Future<Output = Result<L, ItemError>>,
    L: Deref<Target = Path>,
{
    let upload = Uuid::new_v4();
    let resolve = &resolve;
    let mut pending = FuturesOrdered::new();
    for (index, item) in items.iter().enumerate() {
        pending.push_back(async move {
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            let outcome = match permits.acquire().await {
                Err(_) => Err(ItemError::new(ErrorKind::Failed, "the front is stopping")),
                Ok(_turn) => copy_item(landing, upload, index, item, resolve).await,
            };
            match outcome {
                Ok(copied) => (serde_json::to_value(copied).unwrap_or(Value::Null), false),
                Err(error) => (json!({"key": item.key, "error": error}), true),
            }
        });
    }
    pending.collect().await
}

/// The key of a copy: a source file, a kept original or the kept still of a video frame, nothing
/// else.
///
/// # Errors
///
/// [`ErrorKind::NotAllowed`] for a landing key or a key of any other root, [`ErrorKind::BadKey`]
/// for a key under `projects/` that is neither the key of a kept original nor that of a kept video
/// still.
fn check_copyable(key: &StorageKey) -> Result<(), ItemError> {
    match key.root() {
        Root::Source => Ok(()),
        Root::Projects => check_original(key.as_str())
            .or_else(|original_error| check_video_still(key.as_str()).map_err(|_| original_error))
            .map(|_| ())
            .map_err(ItemError::from),
        _ => Err(ItemError::new(
            ErrorKind::NotAllowed,
            format!("{key} is neither a source file nor a kept original"),
        )),
    }
}

async fn copy_item<R, Fut, L>(
    landing: &Landing,
    upload: Uuid,
    index: u32,
    item: &CopyItem,
    resolve: &R,
) -> Result<Copied, ItemError>
where
    R: Fn(StorageKey) -> Fut,
    Fut: Future<Output = Result<L, ItemError>>,
    L: Deref<Target = Path>,
{
    let key = StorageKey::parse(&item.key).map_err(ItemError::from)?;
    check_copyable(&key)?;
    let file = resolve(key).await?;
    let path = file.to_path_buf();
    let part = stream_into_part(landing, upload, index, &path).await?;
    drop(file);
    if part.sha256.to_string() != item.sha256 {
        forget_file(&part.path).await;
        return Err(ItemError::new(
            ErrorKind::DigestMismatch,
            "the file's bytes are not the ones the photo's record holds",
        ));
    }
    name_by_content_and_hash(landing, ProjectId(item.project_key), part)
        .await
        .map(|(landing_key, imohash, sha256, size)| Copied {
            key: item.key.clone(),
            landing_key,
            size,
            imohash,
            sha256,
        })
}

/// The errno of a refused open: a symbolic link in the last place is `not_allowed`.
fn open_error(errno: Errno) -> ItemError {
    let kind = match errno {
        Errno::LOOP => ErrorKind::NotAllowed,
        Errno::NOENT | Errno::NOTDIR => ErrorKind::NotFound,
        _ => ErrorKind::NotReadable,
    };
    ItemError::new(kind, std::io::Error::from(errno).to_string())
}

/// Open `path` for reading without following a symbolic link in its last place (`open(2)` with
/// `O_NOFOLLOW`, <https://docs.rs/rustix/1.1.6/rustix/fs/fn.open.html>); only a regular file is read.
fn open_regular(path: &Path) -> Result<File, ItemError> {
    let fd = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(open_error)?;
    let file = File::from(fd);
    let meta = file
        .metadata()
        .map_err(|e| ItemError::new(ErrorKind::NotReadable, e.to_string()))?;
    if meta.is_file() {
        Ok(file)
    } else {
        Err(ItemError::new(ErrorKind::NotReadable, "not a regular file"))
    }
}

/// The next block of `file` (shorter than [`COPY_BLOCK`] only at its end), read on the blocking
/// pool; the file comes back with it.
async fn read_block(mut file: File) -> Result<(File, Vec<u8>), ItemError> {
    on_blocking(move || {
        let mut block = vec![0_u8; COPY_BLOCK];
        let mut filled = 0;
        while filled < block.len() {
            match file.read(&mut block[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(ItemError::new(ErrorKind::NotReadable, e.to_string())),
            }
        }
        block.truncate(filled);
        Ok((file, block))
    })
    .await?
}

/// Stream the file at `path` into one landing part, hashing the bytes as they are written. A
/// failure removes the part.
async fn stream_into_part(
    landing: &Landing,
    upload: Uuid,
    index: u32,
    path: &Path,
) -> Result<LandedPart, ItemError> {
    let opened = path.to_path_buf();
    let mut file = on_blocking(move || open_regular(&opened)).await??;
    let mut part = landing.begin_part(upload, index);
    loop {
        let (back, block) = match read_block(file).await {
            Ok(read) => read,
            Err(e) => return Err(discard(part, e).await),
        };
        file = back;
        if block.is_empty() {
            break;
        }
        if let Err(e) = part.write(&Bytes::from(block)).await {
            return Err(discard(part, ItemError::new(ErrorKind::Failed, e.to_string())).await);
        }
    }
    match part.finish().await {
        Ok(landed) => Ok(landed),
        Err(e) => Err(ItemError::new(ErrorKind::Failed, e.to_string())),
    }
}

async fn discard(part: op_storage::landing::PartWriter, error: ItemError) -> ItemError {
    if let Err(e) = part.discard().await {
        tracing::warn!(error = %e, "a half-copied landing part could not be removed");
    }
    error
}

async fn forget_file(path: &Path) {
    if let Err(e) = tokio::fs::remove_file(path).await
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(error = %e, "a landing file could not be removed");
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use op_local_file::imohash::hash_reader;
    use op_storage::hash::Sha256Stream;
    use op_storage::local::LocalRoots;
    use tokio::sync::Semaphore;

    use super::*;

    struct World {
        _dir: tempfile::TempDir,
        landing: Landing,
        sources: std::path::PathBuf,
    }

    fn world() -> World {
        let dir = tempfile::tempdir().unwrap();
        let landing = dir.path().join("landing");
        let sources = dir.path().join("sources");
        std::fs::create_dir(&landing).unwrap();
        std::fs::create_dir(&sources).unwrap();
        let roots = LocalRoots::new(&landing, &sources).unwrap();
        World {
            landing: Landing::new(&roots),
            sources: roots.sources,
            _dir: dir,
        }
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        let mut stream = Sha256Stream::new();
        stream.update(bytes);
        stream.finish().to_string()
    }

    fn item(key: &str, project_key: i64, bytes: &[u8]) -> CopyItem {
        CopyItem {
            key: key.to_owned(),
            project_key,
            sha256: sha256_hex(bytes),
        }
    }

    fn plain(path: std::path::PathBuf) -> std::path::PathBuf {
        path
    }

    fn key(raw: &str) -> StorageKey {
        StorageKey::parse(raw).unwrap()
    }

    fn some_bytes(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    const STILL: &str =
        "projects/7/derived/video/0123456789abcdef0123456789abcdef/stills/000012500.jpg";
    const ORIGINAL: &str =
        "projects/7/originals/ba/ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn only_a_source_file_a_kept_original_or_a_kept_video_still_is_copyable() {
        assert!(check_copyable(&key("source/photos/a.jpg")).is_ok());
        assert!(check_copyable(&key(ORIGINAL)).is_ok());
        assert!(check_copyable(&key(STILL)).is_ok());
        let sha = "e3a02ff8de5544a2d2b2070d89c2fadfdfadb36e2ab1542c654258d9517b9361";
        let landing = format!("landing/7/{sha}.4e7b8c1a-0d3f-4b5e-9a62-1c0b7d9f2e44.0");
        assert_eq!(
            check_copyable(&key(&landing)).unwrap_err().kind,
            ErrorKind::NotAllowed
        );
        assert_eq!(
            check_copyable(&key("models/yolo/model.plan"))
                .unwrap_err()
                .kind,
            ErrorKind::NotAllowed
        );
        // under projects/, but a derived file that is neither an original nor a video still
        for derived in [
            "projects/7/derived/crops/x/y_a.jpg",
            "projects/7/derived/thumbs/0123456789abcdef0123456789abcdef/grid_360.jpg",
            "projects/7/derived/video/0123456789abcdef0123456789abcdef/stills/12500.jpg",
            "projects/7/derived/video/0123456789abcdef0123456789abcdef/storyboard/0.jpg",
        ] {
            assert_eq!(
                check_copyable(&key(derived)).unwrap_err().kind,
                ErrorKind::BadKey,
                "{derived}"
            );
        }
        assert_eq!(
            check_copyable(&key("projects/7/originals/ba/short"))
                .unwrap_err()
                .kind,
            ErrorKind::BadKey
        );
    }

    #[test]
    fn a_body_is_refused_for_a_small_project_key_a_bad_hash_or_too_many_items() {
        let ok = || item("source/a.jpg", 3, b"x");
        let body = |items| CopyRequest { items };
        assert!(refusal(&body(vec![ok()])).is_none());
        let mut low = ok();
        low.project_key = 0;
        assert!(refusal(&body(vec![low])).is_some());
        let mut upper = ok();
        upper.sha256 = upper.sha256.to_uppercase();
        assert!(refusal(&body(vec![upper])).is_some());
        let mut short = ok();
        short.sha256.pop();
        assert!(refusal(&body(vec![short])).is_some());
        assert!(refusal(&body((0..=MAX_ITEMS).map(|_| ok()).collect())).is_some());
        assert!(refusal(&body((0..MAX_ITEMS).map(|_| ok()).collect())).is_none());
    }

    #[tokio::test]
    async fn the_landed_copy_has_the_sources_bytes_and_both_hashes() {
        let world = world();
        let bytes = some_bytes(2_500_000);
        let path = world.sources.join("a.jpg");
        std::fs::write(&path, &bytes).unwrap();
        let upload = Uuid::new_v4();
        let copied = copy_item(
            &world.landing,
            upload,
            0,
            &item("source/a.jpg", 9, &bytes),
            &|_key| async { Ok(plain(path.clone())) },
        )
        .await
        .unwrap();
        assert_eq!(copied.sha256, sha256_hex(&bytes));
        assert_eq!(copied.size, bytes.len() as u64);
        assert_eq!(
            copied.imohash,
            hash_reader(&mut std::io::Cursor::new(&bytes))
                .unwrap()
                .to_hex()
        );
        assert!(copied.landing_key.starts_with("landing/9/"), "{copied:?}");
        let landed = world
            .landing
            .root()
            .join(copied.landing_key.trim_start_matches("landing/"));
        assert_eq!(std::fs::read(landed).unwrap(), bytes);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "the source is untouched"
        );
    }

    #[tokio::test]
    async fn a_file_whose_bytes_are_not_the_recorded_ones_is_refused_and_leaves_nothing() {
        let world = world();
        let path = world.sources.join("a.jpg");
        std::fs::write(&path, b"edited since").unwrap();
        let error = copy_item(
            &world.landing,
            Uuid::new_v4(),
            0,
            &item("source/a.jpg", 9, b"the recorded bytes"),
            &|_key| async { Ok(plain(path.clone())) },
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::DigestMismatch);
        assert!(files_under(world.landing.root()).is_empty());
    }

    #[tokio::test]
    async fn a_symbolic_link_is_not_followed() {
        let world = world();
        let target = world.sources.join("real.jpg");
        std::fs::write(&target, b"bytes").unwrap();
        let link = world.sources.join("link.jpg");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let error = copy_item(
            &world.landing,
            Uuid::new_v4(),
            0,
            &item("source/link.jpg", 9, b"bytes"),
            &|_key| async { Ok(plain(link.clone())) },
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::NotAllowed);
        assert!(files_under(world.landing.root()).is_empty());
    }

    #[tokio::test]
    async fn a_folder_is_not_a_regular_file() {
        let world = world();
        let folder = world.sources.join("dir");
        std::fs::create_dir(&folder).unwrap();
        let error = copy_item(
            &world.landing,
            Uuid::new_v4(),
            0,
            &item("source/dir", 9, b""),
            &|_key| async { Ok(plain(folder.clone())) },
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::NotReadable);
    }

    #[tokio::test]
    async fn answers_keep_the_input_order_and_a_failed_item_is_an_entry_with_an_error() {
        let world = world();
        let first = some_bytes(3_000_000);
        let third = b"third".to_vec();
        std::fs::write(world.sources.join("one.jpg"), &first).unwrap();
        std::fs::write(world.sources.join("three.jpg"), &third).unwrap();
        let items = vec![
            item("source/one.jpg", 4, &first),
            item("landing/4/refused", 4, b"x"),
            item("source/three.jpg", 4, &third),
            item("source/missing.jpg", 4, b"x"),
        ];
        let sources = world.sources.clone();
        // the first item is the slowest: an answer list in completion order would put it last
        let resolve = move |key: StorageKey| {
            let sources = sources.clone();
            async move {
                let name = key.as_str().trim_start_matches("source/").to_owned();
                if name == "one.jpg" {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
                let path = sources.join(name);
                if path.exists() {
                    Ok(plain(path))
                } else {
                    Err(ItemError::new(ErrorKind::NotFound, "no such file"))
                }
            }
        };
        let permits = Semaphore::new(4);
        let entries = copy_batch(&world.landing, &permits, &items, resolve).await;
        let keys: Vec<&str> = entries
            .iter()
            .map(|(entry, _)| entry["key"].as_str().unwrap())
            .collect();
        assert_eq!(
            keys,
            [
                "source/one.jpg",
                "landing/4/refused",
                "source/three.jpg",
                "source/missing.jpg"
            ]
        );
        let failed: Vec<bool> = entries.iter().map(|(_, failed)| *failed).collect();
        assert_eq!(failed, [false, true, false, true]);
        assert_eq!(entries[1].0["error"]["kind"], "not_allowed");
        assert_eq!(entries[3].0["error"]["kind"], "not_found");
        assert_eq!(entries[0].0["sha256"], sha256_hex(&first));
        assert_eq!(entries[2].0["sha256"], sha256_hex(&third));
    }

    fn files_under(root: &Path) -> Vec<std::path::PathBuf> {
        let mut found = Vec::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else {
                    found.push(path);
                }
            }
        }
        found
    }
}
