//! `POST /internal/photo-path/v1/adopt_upload`: take one finished phone upload into the landing
//! folder and read it once (`chapters/16_lanes/INTERFACE.md` sections 7 and 10).
//!
//! The upload service (tusd) has the last byte of a phone's file in its own folder, the upload
//! folder `OP_PHONE_UPLOAD_ROOT`, which is on the same volume as the landing folder. Python names
//! the file and the SHA-256 the phone declared; this call
//!
//! 1. refuses a path that is not a plain file under the upload folder (a `..`, a symbolic link
//!    anywhere on the way, another folder, a directory), before the file is opened;
//! 2. moves it into the landing folder by `rename(2)` ([`Landing::adopt_part`]; across file
//!    systems the rename fails and the call is refused `cross_device`, never a copy);
//! 3. reads it once for the SHA-256 on tokio's blocking pool and takes the duplicate hash
//!    (`imohash`), the same two functions every other photo-path call uses;
//! 4. removes the landed file and answers `digest_mismatch` when the SHA-256 is not the declared
//!    one, else gives it its content name and answers the landing key, both hashes and, for a file
//!    that opens as a video, the extension the library lists that kind under.
//!
//! The landing name carries no extension and a phone sends no file name, so the file's first bytes
//! are the only evidence of what it is: a video is told from a photo by its container's first box
//! ([`op_media::tracks::Container::of_head`]), the same family the library's own video reader
//! maps, and the Python side routes it to the video registration instead of the photo engine.
//!
//! One item per call, so a refusal is the whole call's: a 409 `{"detail": {"error": <code>,
//! "message": <text>}}`, which the Python client reads as `PhotoPathRefusedError`; an
//! unexpected failure is a 500 with the same shape. Whatever fails after the move leaves no
//! landing file.

use std::fs;
use std::path::{Component, Path, PathBuf};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use http::StatusCode;
use op_config::Env;
use op_media::imohash::hash_file;
use op_media::tracks::{Container, HEAD_BYTES};
use op_storage::keys::ProjectId;
use op_storage::landing::{LandedPart, Landing};
use uuid::Uuid;

use crate::errors::ApiError;
use crate::metrics::CallOutcome;
use crate::photo_path::fingerprint::sha256_of;
use crate::photo_path::items::on_blocking;
use crate::photo_path::wire::{ErrorKind, ItemError, body_field_refusal};
use crate::settings::SettingsError;
use crate::state::AppState;

/// The folder the upload service writes finished uploads to.
pub const UPLOAD_ROOT: &str = "OP_PHONE_UPLOAD_ROOT";
/// Where [`UPLOAD_ROOT`] points when it is not set: beside the landing folder in the store volume.
pub const DEFAULT_UPLOAD_ROOT: &str = "/data/store/phone-uploads";
/// The path of the call on the internal listener.
pub const PATH: &str = "/internal/photo-path/v1/adopt_upload";
const CALL: &str = "adopt_upload";
/// The longest path the request takes (the Python model's bound).
const MAX_PATH_CHARS: usize = 1024;

/// The settings of the call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdoptSettings {
    /// The upload folder, an absolute path.
    pub upload_root: PathBuf,
}

impl AdoptSettings {
    /// Read the settings.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] naming [`UPLOAD_ROOT`] when it is empty or not an absolute path.
    pub fn from_env(env: &Env) -> Result<Self, SettingsError> {
        let root: String = env.get(UPLOAD_ROOT, DEFAULT_UPLOAD_ROOT.to_owned())?;
        let upload_root = PathBuf::from(root.trim());
        if !upload_root.is_absolute() {
            return Err(SettingsError::Invalid {
                key: UPLOAD_ROOT,
                reason: format!("must be an absolute path, got {root:?}"),
            });
        }
        Ok(Self { upload_root })
    }
}

/// The route of the call, merged into [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route(PATH, post(handler))
}

use serde::{Deserialize, Serialize};

/// The body of the call: one finished upload, the project it belongs to and the SHA-256 the phone
/// declared for the whole file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdoptRequest {
    /// The project's integer key (at least 1).
    pub project_key: i64,
    /// Where the upload service left the file: an absolute path under the upload folder.
    pub path: String,
    /// The SHA-256 of the file as the phone declared it, 64 lower-case hex digits.
    pub expect_sha256: String,
}

/// What the front found in the file it took: its landing key, both hashes and whether it is a video.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdoptAnswer {
    /// The landing key of the moved file, `landing/<project>/<sha256>.<upload>.<index>`.
    pub landing_key: String,
    /// Its SHA-256, 64 lower-case hex digits.
    pub sha256: String,
    /// Its duplicate hash (`imohash`), 32 lower-case hex digits.
    pub imohash: String,
    /// Its size in bytes.
    pub size: u64,
    /// The extension (`.mp4`, `.mov`, `.3gp`) of a file whose first bytes open a video container;
    /// `null` for anything else, which the photo engine reads by its content.
    pub video_extension: Option<String>,
}

async fn handler(
    State(state): State<AppState>,
    Json(request): Json<AdoptRequest>,
) -> Result<Json<AdoptAnswer>, ApiError> {
    if let Some(refused) = refusal(&request) {
        state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
        return Err(refused);
    }
    // The same bound as every item of an internal call: file work runs on the blocking pool.
    let Ok(_permit) = state.blocking.acquire().await else {
        return Err(
            ApiError::detail(StatusCode::SERVICE_UNAVAILABLE, "the front is stopping")
                .with_retry_after(1),
        );
    };
    let landing = Landing::new(&state.roots);
    let adopted = adopt(&state.adopt, &landing, &request, Uuid::new_v4()).await;
    state.metrics.photo_path_call(
        CALL,
        if adopted.is_ok() {
            CallOutcome::Ok
        } else {
            CallOutcome::ItemErrors
        },
    );
    adopted.map(Json).map_err(refused)
}

/// The 422 of a body that breaks the rules of the Python model (`AdoptRequest`).
fn refusal(request: &AdoptRequest) -> Option<ApiError> {
    if request.project_key < 1 {
        return Some(body_field_refusal(
            "project_key",
            None,
            "must be at least 1",
            "greater_than_equal",
        ));
    }
    let chars = request.path.chars().count();
    if chars == 0 || chars > MAX_PATH_CHARS {
        return Some(body_field_refusal(
            "path",
            None,
            format!("must be 1 to {MAX_PATH_CHARS} characters, got {chars}"),
            if chars == 0 {
                "string_too_short"
            } else {
                "string_too_long"
            },
        ));
    }
    let digest = &request.expect_sha256;
    let lower_hex = digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    (!lower_hex).then(|| {
        body_field_refusal(
            "expect_sha256",
            None,
            "must be 64 lower-case hex digits",
            "string_pattern_mismatch",
        )
    })
}

/// The answer of a refused or failed call: a 409 with the item's code for a refusal the caller can
/// act on, a 500 for a failure of the host's own (an unreadable file, a full disk).
fn refused(error: ItemError) -> ApiError {
    let status = match error.kind {
        ErrorKind::Failed | ErrorKind::NotReadable => StatusCode::INTERNAL_SERVER_ERROR,
        _ => StatusCode::CONFLICT,
    };
    let code = serde_json::to_value(error.kind)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| "failed".to_owned());
    ApiError::coded(status, &code, error.detail)
}

/// Move the upload into landing, read it once and keep it only when its SHA-256 is the declared
/// one. Nothing is left in the landing folder by a call that fails; the upload file is left where
/// it was only when it was refused before the move (or the move failed).
async fn adopt(
    settings: &AdoptSettings,
    landing: &Landing,
    request: &AdoptRequest,
    upload: Uuid,
) -> Result<AdoptAnswer, ItemError> {
    let source = {
        let (root, path) = (settings.upload_root.clone(), request.path.clone());
        on_blocking(move || plain_file_under(&root, &path)).await??
    };
    let part_path = landing
        .adopt_part(upload, 0, &source)
        .await
        .map_err(|e| move_error(&e))?;
    let outcome = keep_if_declared(landing, request, upload, &part_path).await;
    if outcome.is_err() {
        discard(landing, &part_path).await;
    } else if let Some(folder) = part_path.parent() {
        // The part's own name is gone; its upload folder is empty.
        let _ = tokio::fs::remove_dir(folder).await;
    }
    outcome
}

/// Hash the adopted part, compare, and give it its content name. The caller removes the part when
/// this fails.
async fn keep_if_declared(
    landing: &Landing,
    request: &AdoptRequest,
    upload: Uuid,
    part_path: &Path,
) -> Result<AdoptAnswer, ItemError> {
    let hashed = part_path.to_path_buf();
    let (size, sha256) = on_blocking(move || sha256_of_plain(&hashed)).await??;
    let sha256_hex = sha256.to_string();
    if sha256_hex != request.expect_sha256 {
        return Err(ItemError::new(
            ErrorKind::DigestMismatch,
            format!(
                "the upload's SHA-256 is {sha256_hex}, not the declared {}",
                request.expect_sha256
            ),
        ));
    }
    let imohash = hash_file(part_path)
        .await
        .map_err(|e| {
            ItemError::new(
                ErrorKind::Failed,
                format!("the upload cannot be hashed: {e}"),
            )
        })?
        .to_hex();
    let head_of = part_path.to_path_buf();
    let video_extension = on_blocking(move || head_of_file(&head_of))
        .await??
        .and_then(|head| Container::of_head(&head))
        .map(|container| container.extension().to_owned());
    let part = LandedPart {
        upload_id: upload,
        index: 0,
        path: part_path.to_path_buf(),
        size,
        sha256,
    };
    let photo = landing
        .name_by_content(ProjectId(request.project_key), part)
        .await
        .map_err(|e| ItemError::new(ErrorKind::Failed, e.to_string()))?;
    Ok(AdoptAnswer {
        landing_key: photo.key.as_str().to_owned(),
        sha256: sha256_hex,
        imohash,
        size,
        video_extension,
    })
}

/// The first [`HEAD_BYTES`] bytes of the plain file at `path` (fewer for a shorter file); `None`
/// for an empty one.
fn head_of_file(path: &Path) -> Result<Option<Vec<u8>>, ItemError> {
    use std::io::Read;

    let read = |e: std::io::Error| ItemError::new(ErrorKind::NotReadable, e.to_string());
    let mut head = Vec::with_capacity(HEAD_BYTES);
    fs::File::open(path)
        .map_err(read)?
        .take(HEAD_BYTES as u64)
        .read_to_end(&mut head)
        .map_err(read)?;
    Ok((!head.is_empty()).then_some(head))
}

async fn discard(landing: &Landing, part_path: &Path) {
    if let Err(e) = landing.discard_adopted(part_path).await {
        tracing::warn!(error = %e, "an adopted upload could not be removed from the landing folder");
    }
}

/// The item error of a failed move: a rename across file systems is `cross_device`, a file that
/// went away `not_found`.
fn move_error(error: &op_storage::error::StorageError) -> ItemError {
    use op_storage::error::StorageError;
    let kind = match error {
        StorageError::Io { source, .. } => match source.kind() {
            std::io::ErrorKind::CrossesDevices => ErrorKind::CrossDevice,
            std::io::ErrorKind::NotFound => ErrorKind::NotFound,
            _ => ErrorKind::Failed,
        },
        _ => ErrorKind::Failed,
    };
    ItemError::new(kind, error.to_string())
}

/// [`sha256_of`] for a file that was a plain file a moment ago: a link put in its place since is
/// refused, not followed.
fn sha256_of_plain(path: &Path) -> Result<(u64, op_storage::keys::ContentHash), ItemError> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| ItemError::new(ErrorKind::NotReadable, e.to_string()))?;
    if !meta.is_file() {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            "the upload is not a plain file",
        ));
    }
    sha256_of(path)
}

/// The upload file `path` names: absolute, under `root` (the configured folder, or the folder it
/// resolves to), with no `..` or `.` segment, no symbolic link on the way and a regular file at
/// the end. Only `lstat`-class calls are made: the file is not opened.
fn plain_file_under(root: &Path, path: &str) -> Result<PathBuf, ItemError> {
    let refuse = |why: &str| ItemError::new(ErrorKind::NotAllowed, format!("{path}: {why}"));
    let given = Path::new(path);
    if !given.is_absolute()
        || given
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(refuse("not an absolute path without . or .. segments"));
    }
    let real_root = root.canonicalize().map_err(|e| {
        ItemError::new(
            ErrorKind::Failed,
            format!("the upload folder {} is not usable: {e}", root.display()),
        )
    })?;
    if !given.starts_with(root) && !given.starts_with(&real_root) {
        return Err(refuse("not under the upload folder"));
    }
    let (Some(parent), Some(name)) = (given.parent(), given.file_name()) else {
        return Err(refuse("names no file"));
    };
    let real_parent = parent.canonicalize().map_err(|e| {
        let kind = match e.kind() {
            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory => ErrorKind::NotFound,
            _ => ErrorKind::NotReadable,
        };
        ItemError::new(kind, format!("{path}: {e}"))
    })?;
    if !real_parent.starts_with(&real_root) {
        return Err(refuse("resolves outside the upload folder"));
    }
    let file = real_parent.join(name);
    let meta = fs::symlink_metadata(&file).map_err(|e| {
        let kind = if e.kind() == std::io::ErrorKind::NotFound {
            ErrorKind::NotFound
        } else {
            ErrorKind::NotReadable
        };
        ItemError::new(kind, format!("{path}: {e}"))
    })?;
    if meta.file_type().is_symlink() {
        return Err(refuse("is a symbolic link"));
    }
    if !meta.is_file() {
        return Err(refuse("is not a regular file"));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const SHA256: &str = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";

    #[test]
    fn the_request_is_read_from_the_python_example() {
        let body = json!({
            "project_key": 7,
            "path": "/data/store/phone-uploads/12-0f3a9c1e",
            "expect_sha256": SHA256,
        });
        let request: AdoptRequest = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(request.project_key, 7);
        assert_eq!(request.path, "/data/store/phone-uploads/12-0f3a9c1e");
        assert_eq!(request.expect_sha256, SHA256);
        assert_eq!(serde_json::to_value(&request).unwrap(), body);
    }

    #[test]
    fn a_request_with_an_unknown_or_missing_field_is_refused() {
        let extra = json!({"project_key": 7, "path": "/p", "expect_sha256": SHA256, "more": 1});
        assert!(serde_json::from_value::<AdoptRequest>(extra).is_err());
        let missing = json!({"project_key": 7, "path": "/p"});
        assert!(serde_json::from_value::<AdoptRequest>(missing).is_err());
    }

    #[test]
    fn the_answer_has_the_five_fields_python_reads() {
        let answer = AdoptAnswer {
            landing_key: "landing/7/0f3a9c1e5b7d.jpg".into(),
            sha256: SHA256.into(),
            imohash: "1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c".into(),
            size: 3_481_920,
            video_extension: Some(".mp4".into()),
        };
        let value = serde_json::to_value(&answer).unwrap();
        assert_eq!(
            value,
            json!({
                "landing_key": "landing/7/0f3a9c1e5b7d.jpg",
                "sha256": SHA256,
                "imohash": "1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c",
                "size": 3_481_920,
                "video_extension": ".mp4",
            })
        );
        assert_eq!(
            serde_json::from_value::<AdoptAnswer>(value).unwrap(),
            answer
        );
    }

    // --- the call itself, on a landing folder and an upload folder of its own ---------------

    use std::os::unix::fs::{MetadataExt, symlink};

    use op_storage::local::LocalRoots;
    use tempfile::TempDir;

    /// The Python `hashlib.sha256` and `imohash.hashfileobject(..., hexdigest=True)` of
    /// `pattern(1_000)` and `pattern(300_000)` (above the 128 KiB sampling threshold).
    const SMALL: (usize, &str, &str) = (
        1_000,
        "867506a6e8cdbc30b97cb4a6740beb06916ba02da0208d97c1e82a27d60dca2f",
        "e807fd8a702f940bb1ea675cb27aac37",
    );
    const LARGE: (usize, &str, &str) = (
        300_000,
        "920ebedf1e6db874a37a6ba2f07c59e798df2059cbe3132596f758be650bc77e",
        "e0a71203fa25977997a82e534afe9530",
    );

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| ((i * 31 + i / 7) % 251) as u8).collect()
    }

    struct World {
        dir: TempDir,
        landing: Landing,
        settings: AdoptSettings,
    }

    impl World {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().canonicalize().unwrap();
            for sub in ["landing", "sources", "phone-uploads"] {
                fs::create_dir(base.join(sub)).unwrap();
            }
            let roots = LocalRoots::new(&base.join("landing"), &base.join("sources")).unwrap();
            Self {
                landing: Landing::new(&roots),
                settings: AdoptSettings {
                    upload_root: base.join("phone-uploads"),
                },
                dir,
            }
        }

        fn base(&self) -> PathBuf {
            self.dir.path().canonicalize().unwrap()
        }

        fn upload(&self, name: &str, data: &[u8]) -> PathBuf {
            let path = self.settings.upload_root.join(name);
            fs::write(&path, data).unwrap();
            path
        }

        fn request(path: &Path, sha: &str) -> AdoptRequest {
            AdoptRequest {
                project_key: 7,
                path: path.display().to_string(),
                expect_sha256: sha.to_owned(),
            }
        }

        async fn adopt(&self, path: &Path, sha: &str) -> Result<AdoptAnswer, ItemError> {
            adopt(
                &self.settings,
                &self.landing,
                &Self::request(path, sha),
                Uuid::from_u128(5),
            )
            .await
        }

        /// Every file and folder under the landing folder, relative to it.
        fn landing_tree(&self) -> Vec<String> {
            let root = self.landing.root();
            let mut found = Vec::new();
            let mut stack = vec![root.to_path_buf()];
            while let Some(dir) = stack.pop() {
                for entry in fs::read_dir(&dir).unwrap() {
                    let path = entry.unwrap().path();
                    found.push(path.strip_prefix(root).unwrap().display().to_string());
                    if path.is_dir() {
                        stack.push(path);
                    }
                }
            }
            found.sort();
            found
        }
    }

    #[tokio::test]
    async fn the_hashes_equal_the_python_ones_and_the_file_is_moved_into_landing() {
        for (len, sha256, imohash) in [SMALL, LARGE] {
            let world = World::new();
            let data = pattern(len);
            let path = world.upload("12-aaaa", &data);
            let inode = fs::metadata(&path).unwrap().ino();

            let answer = world.adopt(&path, sha256).await.unwrap();

            assert_eq!(answer.sha256, sha256, "{len} bytes");
            assert_eq!(answer.imohash, imohash, "{len} bytes");
            assert_eq!(answer.size, len as u64);
            assert_eq!(
                answer.landing_key,
                format!("landing/7/{sha256}.{}.0", Uuid::from_u128(5))
            );
            let landed = world.base().join(&answer.landing_key);
            assert_eq!(fs::read(&landed).unwrap(), data);
            assert_eq!(
                fs::metadata(&landed).unwrap().ino(),
                inode,
                "a rename, not a copy"
            );
            assert!(
                !path.exists(),
                "the upload file is gone from the upload folder"
            );
            // only the landed photo (and its project folder) is left
            assert_eq!(
                world.landing_tree(),
                [
                    "7".to_owned(),
                    format!("7/{sha256}.{}.0", Uuid::from_u128(5))
                ]
            );
        }
    }

    #[tokio::test]
    async fn a_file_that_opens_as_a_video_answers_its_extension_and_a_photo_answers_none() {
        let mut quicktime = b"\0\0\0\x14ftypqt  \0\0\0\0qt  ".to_vec();
        quicktime.extend(pattern(500));
        let mut heic = b"\0\0\0\x18ftypheic\0\0\0\0mif1heic".to_vec();
        heic.extend(pattern(500));
        let mut jpeg = vec![
            0xFF, 0xD8, 0xFF, 0xE0, 0, 0x10, b'J', b'F', b'I', b'F', 0, 1,
        ];
        jpeg.extend(pattern(500));
        for (name, data, want) in [
            ("12-mov", quicktime, Some(".mov")),
            ("12-heic", heic, None),
            ("12-jpeg", jpeg, None),
            ("12-tiny", b"abc".to_vec(), None),
        ] {
            let world = World::new();
            let path = world.upload(name, &data);
            let sha = sha256_of(&path).unwrap().1.to_string();

            let answer = world.adopt(&path, &sha).await.unwrap();

            assert_eq!(answer.video_extension.as_deref(), want, "{name}");
        }
    }

    #[tokio::test]
    async fn a_sha256_that_is_not_the_declared_one_leaves_no_landing_file() {
        let world = World::new();
        let path = world.upload("12-bbbb", &pattern(SMALL.0));
        let wrong = "0".repeat(64);

        let error = world.adopt(&path, &wrong).await.unwrap_err();

        assert_eq!(error.kind, ErrorKind::DigestMismatch);
        assert!(error.detail.contains(SMALL.1), "{}", error.detail);
        assert!(
            world.landing_tree().is_empty(),
            "{:?}",
            world.landing_tree()
        );
        assert!(
            !path.exists(),
            "the refused upload is removed, as the card says"
        );
    }

    /// Everything a path can be that is not a plain file under the upload folder.
    #[tokio::test]
    async fn a_path_that_is_not_a_plain_file_under_the_upload_folder_is_refused_and_nothing_moves()
    {
        let world = World::new();
        let sha = SMALL.1;
        let data = pattern(SMALL.0);
        let outside = world.base().join("elsewhere");
        fs::create_dir(&outside).unwrap();
        let stray = outside.join("stray");
        fs::write(&stray, &data).unwrap();
        let inside = world.upload("12-cccc", &data);
        let root = world.settings.upload_root.clone();
        let evil_sibling = world.base().join("phone-uploads-evil");
        fs::create_dir(&evil_sibling).unwrap();
        fs::write(evil_sibling.join("f"), &data).unwrap();
        symlink(&stray, root.join("link-out")).unwrap();
        symlink(&inside, root.join("link-in")).unwrap();
        symlink(&outside, root.join("dir-link")).unwrap();
        fs::create_dir(root.join("sub")).unwrap();

        let refused = [
            ("another folder", stray.clone(), ErrorKind::NotAllowed),
            (
                "a sibling that shares the prefix",
                evil_sibling.join("f"),
                ErrorKind::NotAllowed,
            ),
            (
                "a .. segment",
                root.join("sub/../../elsewhere/stray"),
                ErrorKind::NotAllowed,
            ),
            (
                "a .. segment that stays inside",
                root.join("sub/../12-cccc"),
                ErrorKind::NotAllowed,
            ),
            (
                "a relative path",
                PathBuf::from("12-cccc"),
                ErrorKind::NotAllowed,
            ),
            (
                "a link to a file outside",
                root.join("link-out"),
                ErrorKind::NotAllowed,
            ),
            (
                "a link to a file inside",
                root.join("link-in"),
                ErrorKind::NotAllowed,
            ),
            (
                "a file through a linked folder",
                root.join("dir-link/stray"),
                ErrorKind::NotAllowed,
            ),
            ("a folder", root.join("sub"), ErrorKind::NotAllowed),
            (
                "the upload folder itself",
                root.clone(),
                ErrorKind::NotAllowed,
            ),
            (
                "a file that is not there",
                root.join("12-none"),
                ErrorKind::NotFound,
            ),
        ];
        for (what, path, kind) in refused {
            let error = world.adopt(&path, sha).await.unwrap_err();
            assert_eq!(error.kind, kind, "{what}: {}", error.detail);
        }

        assert!(
            world.landing_tree().is_empty(),
            "{:?}",
            world.landing_tree()
        );
        for kept in [&stray, &inside, &evil_sibling.join("f")] {
            assert_eq!(fs::read(kept).unwrap(), data, "{} moved", kept.display());
        }
    }

    #[tokio::test]
    async fn the_upload_folder_may_be_named_through_a_link_that_resolves_to_it() {
        let world = World::new();
        let alias = world.base().join("alias");
        symlink(&world.settings.upload_root, &alias).unwrap();
        let settings = AdoptSettings {
            upload_root: alias.clone(),
        };
        let data = pattern(SMALL.0);
        world.upload("12-dddd", &data);

        for given in [
            alias.join("12-dddd"),
            world.settings.upload_root.join("12-dddd"),
        ] {
            world.upload("12-dddd", &data);
            let request = World::request(&given, SMALL.1);
            adopt(&settings, &world.landing, &request, Uuid::new_v4())
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn an_upload_folder_on_another_file_system_is_refused_as_cross_device() {
        let world = World::new();
        let other = tempfile::tempdir_in("/dev/shm").unwrap();
        let root = other.path().canonicalize().unwrap();
        let path = root.join("12-eeee");
        fs::write(&path, pattern(SMALL.0)).unwrap();
        assert_ne!(
            fs::metadata(&path).unwrap().dev(),
            fs::metadata(world.landing.root()).unwrap().dev(),
            "the test needs the temporary folder and /dev/shm on different file systems"
        );
        let settings = AdoptSettings { upload_root: root };

        let request = World::request(&path, SMALL.1);
        let error = adopt(&settings, &world.landing, &request, Uuid::new_v4())
            .await
            .unwrap_err();

        assert_eq!(error.kind, ErrorKind::CrossDevice, "{}", error.detail);
        assert!(path.exists(), "a refused move is not a copy and a delete");
        assert!(world.landing_tree().is_empty());
    }

    #[test]
    fn a_link_put_in_the_place_of_a_part_is_not_followed_when_it_is_hashed() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        fs::write(&target, b"bytes").unwrap();
        let link = dir.path().join("link");
        symlink(&target, &link).unwrap();
        assert_eq!(
            sha256_of_plain(&link).unwrap_err().kind,
            ErrorKind::NotAllowed
        );
        assert_eq!(sha256_of_plain(&target).unwrap().0, 5);
    }

    #[test]
    fn the_upload_folder_is_read_from_its_setting_and_must_be_absolute() {
        let from = |pairs: &[(&str, &str)]| {
            AdoptSettings::from_env(&Env::from_pairs(
                pairs
                    .iter()
                    .map(|(k, v)| ((*k).to_owned(), (*v).to_owned())),
            ))
        };
        assert_eq!(
            from(&[]).unwrap().upload_root,
            PathBuf::from("/data/store/phone-uploads")
        );
        assert_eq!(
            from(&[(UPLOAD_ROOT, "/srv/up")]).unwrap().upload_root,
            PathBuf::from("/srv/up")
        );
        for bad in ["", "uploads", "../up"] {
            let message = from(&[(UPLOAD_ROOT, bad)]).unwrap_err().to_string();
            assert!(message.contains(UPLOAD_ROOT), "{message}");
        }
    }

    #[test]
    fn a_body_that_breaks_the_python_rules_is_a_422_naming_the_field() {
        let request = |project_key, path: &str, sha: &str| AdoptRequest {
            project_key,
            path: path.to_owned(),
            expect_sha256: sha.to_owned(),
        };
        let good = SMALL.1;
        assert!(refusal(&request(7, "/p", good)).is_none());
        for (body, field) in [
            (request(0, "/p", good), "project_key"),
            (request(7, "", good), "path"),
            (request(7, &"x".repeat(1025), good), "path"),
            (request(7, "/p", &good.to_uppercase()), "expect_sha256"),
            (request(7, "/p", "ab"), "expect_sha256"),
        ] {
            let text = format!("{:?}", refusal(&body).expect(field));
            assert!(text.contains(field), "{field}: {text}");
        }
    }

    #[test]
    fn a_refusal_the_caller_can_act_on_is_a_409_and_a_host_failure_a_500() {
        let status = |kind| format!("{:?}", refused(ItemError::new(kind, "x")));
        for kind in [
            ErrorKind::DigestMismatch,
            ErrorKind::NotAllowed,
            ErrorKind::CrossDevice,
            ErrorKind::NotFound,
        ] {
            assert!(status(kind).contains("409"), "{kind:?}");
        }
        for kind in [ErrorKind::Failed, ErrorKind::NotReadable] {
            assert!(status(kind).contains("500"), "{kind:?}");
        }
        assert!(status(ErrorKind::DigestMismatch).contains("digest_mismatch"));
    }
}
