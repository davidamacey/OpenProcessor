//! `POST /internal/photo-path/v1/link_originals`: the readable tree of uploaded originals
//! (`readable/<project slug>/<path>` beside the store's `projects/` folder).
//!
//! Three forms, exactly one per call. `links` makes a hard link, one per `{key, path}` item, to a
//! kept original ([`std::fs::hard_link`], <https://doc.rust-lang.org/std/fs/fn.hard_link.html>; Linux
//! `link(2)`, <https://man7.org/linux/man-pages/man2/link.2.html>, refuses a link across file
//! systems with `EXDEV`). `remove` deletes link files by path and the folders they leave empty.
//! `remove_tree: true` deletes the project's whole tree (a project delete); a missing tree answers
//! `removed: false`, not an error. A store with no local folder (a bucket) has no tree at all, so
//! both removals answer `removed: false`: an erasure or a project delete after a move to a bucket
//! finds nothing left to remove.
//!
//! A link is the original's own inode, so the call never renames or moves an original and never
//! writes through a link. A link that already exists with the same inode is a no-op; any other file
//! at the path is refused, never overwritten. The shared inode is set read-only (mode 0444) so an
//! editor that writes in place through the tree fails instead of changing the content-addressed
//! original. Making links in a store with no local folder, or in a `readable/` folder on another
//! file system than `projects/`, refuses the whole call.

use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind as IoKind;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use http::StatusCode;
use op_local_file::check_original;
use op_storage::keys::ProjectId;
use op_storage::local::original_path;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::errors::ApiError;
use crate::metrics::CallOutcome;
use crate::photo_path::items::{Call, MAX_ITEMS, on_blocking, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

const CALL: &str = "link_originals";
/// The folder of the readable trees, beside the store's `projects/` folder.
const READABLE: &str = "readable";
const READ_ONLY: u32 = 0o444;
const MAX_SEGMENT_BYTES: usize = 255;
const MAX_DEPTH: usize = 16;

/// The route of the call, merged into [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route(
        "/internal/photo-path/v1/link_originals",
        post(link_originals),
    )
}

/// The body of the call. `links` and `remove` are both optional here so that a body with both, or
/// with neither, is a 422 of its own and not a parse failure.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LinkRequest {
    project_key: i64,
    slug: String,
    links: Option<Vec<Link>>,
    remove: Option<Vec<String>>,
    remove_tree: Option<bool>,
}

/// One link to make: the original's key and the path of the link under the project's tree.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Link {
    key: String,
    path: String,
}

#[derive(Debug, Serialize)]
struct Linked {
    key: String,
    /// `false` when the link was already there with the original's inode.
    linked: bool,
}

async fn link_originals(
    State(state): State<AppState>,
    Json(request): Json<LinkRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    let refuse = |error: ApiError| {
        state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
        Err(error)
    };
    if request.remove_tree == Some(true) && request.links.is_none() && request.remove.is_none() {
        return remove_tree(&state, &request.slug).await;
    }
    if let Err(detail) = check_segment(&request.slug) {
        return refuse(body_field_refusal("slug", None, detail, "value_error"));
    }
    let root = state.durable.local_root().map(Path::to_path_buf);
    let tree = root
        .as_ref()
        .map(|root| root.join(READABLE).join(&request.slug));
    match (request.links, request.remove, request.remove_tree) {
        (Some(links), None, None) => {
            let (Some(root), Some(tree)) = (root, tree) else {
                return refuse(ApiError::coded(
                    StatusCode::CONFLICT,
                    "store_not_local",
                    "the readable tree needs a store in a local folder, not a bucket",
                ));
            };
            link(&state, request.project_key, root, tree, links).await
        }
        (None, Some(paths), None) => {
            let tree = held_root(&state).map(|root| root.join(READABLE).join(&request.slug));
            remove(&state, tree, paths).await
        }
        _ => refuse(body_field_refusal(
            "links",
            None,
            "send exactly one of links, remove or remove_tree",
            "value_error",
        )),
    }
}

/// The folder a tree can be in: the local store, or the one a bucket store moved from, whose tree
/// is only ever removed.
fn held_root(state: &AppState) -> Option<PathBuf> {
    let durable = &state.durable;
    durable
        .local_root()
        .or_else(|| durable.former_root())
        .map(Path::to_path_buf)
}

/// Delete the project's whole tree: its link files and folders, never an original (a link is a
/// second name for the inode, and `remove_dir_all` does not follow a symbolic link).
async fn remove_tree(state: &AppState, slug: &str) -> Result<Json<ItemResults>, ApiError> {
    let Some(root) = held_root(state) else {
        state.metrics.photo_path_call(CALL, CallOutcome::Ok);
        return Ok(Json(ItemResults {
            results: vec![json!({"removed": false})],
        }));
    };
    if let Err(detail) = check_segment(slug) {
        state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
        return Err(body_field_refusal("slug", None, detail, "value_error"));
    }
    let tree = root.join(READABLE).join(slug);
    match on_blocking(move || remove_tree_at(&tree))
        .await
        .and_then(|r| r)
    {
        Ok(removed) => {
            state.metrics.photo_path_call(CALL, CallOutcome::Ok);
            Ok(Json(ItemResults {
                results: vec![json!({"removed": removed})],
            }))
        }
        Err(e) => {
            state
                .metrics
                .photo_path_call(CALL, CallOutcome::Unavailable);
            Err(ApiError::coded(
                StatusCode::SERVICE_UNAVAILABLE,
                "store_failed",
                format!(
                    "the store could not remove the tree, repeat the call: {}",
                    e.detail
                ),
            )
            .with_retry_after(1))
        }
    }
}

/// `Ok(false)` when there is no tree.
fn remove_tree_at(tree: &Path) -> Result<bool, ItemError> {
    match fs::remove_dir_all(tree) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == IoKind::NotFound => Ok(false),
        Err(e) => Err(io_failure("remove", tree, &e)),
    }
}

async fn link(
    state: &AppState,
    project_key: i64,
    root: PathBuf,
    tree: PathBuf,
    links: Vec<Link>,
) -> Result<Json<ItemResults>, ApiError> {
    let mut paths: HashMap<String, String> = HashMap::with_capacity(links.len());
    for (index, item) in links.iter().enumerate() {
        if paths.insert(item.key.clone(), item.path.clone()).is_some() {
            state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
            return Err(body_field_refusal(
                "links",
                Some(index),
                format!("{} is in the call twice", item.key),
                "value_error",
            ));
        }
    }
    let keys: Vec<String> = links.into_iter().map(|l| l.key).collect();
    let mount = {
        let (root, tree) = (root.clone(), tree.clone());
        on_blocking(move || one_mount(&root, &tree)).await
    };
    if let Err(refusal) = mount.and_then(|checked| checked) {
        state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
        return Err(ApiError::coded(
            StatusCode::CONFLICT,
            "store_not_one_mount",
            refusal.detail,
        ));
    }
    let project = ProjectId(project_key);
    run_items(state, Call::new(CALL), &keys, |key| {
        let path = paths.get(key.as_str()).cloned().unwrap_or_default();
        let (root, tree) = (root.clone(), tree.clone());
        async move {
            match check_original(key.as_str()) {
                Ok(owner) if owner == project.0 => {}
                Ok(owner) => {
                    return Err(ItemError::new(
                        ErrorKind::NotAllowed,
                        format!("{key} belongs to project {owner}, not {project}"),
                    ));
                }
                Err(e) => return Err(e.into()),
            }
            let name = key.to_string();
            let linked = on_blocking(move || link_one(&root, &tree, &name, &path)).await??;
            Ok(Linked {
                key: key.to_string(),
                linked,
            })
        }
    })
    .await
}

/// Delete link files; `tree` is `None` for a bucket that never was a local folder: it holds no link.
async fn remove(
    state: &AppState,
    tree: Option<PathBuf>,
    paths: Vec<String>,
) -> Result<Json<ItemResults>, ApiError> {
    if paths.len() > MAX_ITEMS {
        state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
        return Err(body_field_refusal(
            "remove",
            None,
            format!("at most {MAX_ITEMS} paths per call, got {}", paths.len()),
            "too_long",
        ));
    }
    let results = on_blocking(move || {
        paths
            .iter()
            .map(|path| {
                match tree
                    .as_deref()
                    .map_or(Ok(false), |tree| remove_one(tree, path))
                {
                    Ok(removed) => json!({"path": path, "removed": removed}),
                    Err(error) => json!({"path": path, "error": error}),
                }
            })
            .collect::<Vec<Value>>()
    })
    .await;
    match results {
        Ok(results) => {
            let failed = results.iter().any(|r| r.get("error").is_some());
            state.metrics.photo_path_call(
                CALL,
                if failed {
                    CallOutcome::ItemErrors
                } else {
                    CallOutcome::Ok
                },
            );
            Ok(Json(ItemResults { results }))
        }
        Err(e) => {
            state
                .metrics
                .photo_path_call(CALL, CallOutcome::Unavailable);
            Err(ApiError::coded(
                StatusCode::SERVICE_UNAVAILABLE,
                "store_failed",
                format!(
                    "the store could not remove the links, repeat the call: {}",
                    e.detail
                ),
            )
            .with_retry_after(1))
        }
    }
}

/// One path part: not empty, not `.` or `..`, no separator, backslash, NUL or control character,
/// no longer than a file system allows.
fn check_segment(part: &str) -> Result<(), String> {
    let bad = part.is_empty()
        || part == "."
        || part == ".."
        || part.len() > MAX_SEGMENT_BYTES
        || part
            .chars()
            .any(|c| c == '/' || c == '\\' || c.is_control());
    if bad {
        Err(format!("{part:?} is not a safe path part"))
    } else {
        Ok(())
    }
}

/// The parts of a relative link path: at most [`MAX_DEPTH`] safe parts, no absolute path.
fn parts_of(path: &str) -> Result<Vec<&str>, ItemError> {
    let parts: Vec<&str> = path.split('/').collect();
    let refused = |detail: String| ItemError::new(ErrorKind::BadKey, detail);
    if parts.len() > MAX_DEPTH {
        return Err(refused(format!(
            "{path:?} is deeper than {MAX_DEPTH} folders"
        )));
    }
    for part in &parts {
        check_segment(part).map_err(&refused)?;
    }
    Ok(parts)
}

fn io_failure(what: &str, path: &Path, error: &std::io::Error) -> ItemError {
    ItemError::new(
        ErrorKind::Failed,
        format!("{what} {}: {error}", path.display()),
    )
}

/// Refuse the call unless the tree and `projects/` are on one file system, because a hard link
/// cannot cross one. Makes the project's tree folder.
fn one_mount(root: &Path, tree: &Path) -> Result<(), ItemError> {
    fs::create_dir_all(tree).map_err(|e| io_failure("create", tree, &e))?;
    let projects = root.join("projects");
    let Ok(held) = fs::metadata(&projects) else {
        return Ok(());
    };
    let readable = fs::metadata(tree).map_err(|e| io_failure("stat", tree, &e))?;
    if held.dev() == readable.dev() {
        Ok(())
    } else {
        Err(ItemError::new(
            ErrorKind::Failed,
            "the readable tree is on another file system than the originals; a hard link cannot cross file systems",
        ))
    }
}

fn same_file(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino()
}

fn make_read_only(path: &Path) -> Result<(), ItemError> {
    fs::set_permissions(path, fs::Permissions::from_mode(READ_ONLY))
        .map_err(|e| io_failure("set read-only", path, &e))
}

/// Make one link; `Ok(false)` when it was already there.
fn link_one(root: &Path, tree: &Path, key: &str, path: &str) -> Result<bool, ItemError> {
    let parts = parts_of(path)?;
    let source = original_path(root, key).map_err(ItemError::from)?;
    let source_meta = fs::metadata(&source).map_err(|e| io_failure("stat", &source, &e))?;
    let destination = parts
        .iter()
        .fold(tree.to_path_buf(), |p, part| p.join(part));
    let parent = destination
        .parent()
        .ok_or_else(|| ItemError::new(ErrorKind::BadKey, "the path has no file name"))?;
    fs::create_dir_all(parent).map_err(|e| io_failure("create", parent, &e))?;
    let inside = fs::canonicalize(parent)
        .and_then(|p| fs::canonicalize(tree).map(|t| p.starts_with(t)))
        .map_err(|e| io_failure("resolve", parent, &e))?;
    if !inside {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            format!("{path} resolves outside the tree"),
        ));
    }
    let already = |destination: &Path| -> Result<bool, ItemError> {
        match fs::symlink_metadata(destination) {
            Ok(found) if found.is_file() && same_file(&found, &source_meta) => {
                make_read_only(destination)?;
                Ok(true)
            }
            Ok(_) => Err(ItemError::new(
                ErrorKind::Conflict,
                format!("another file is at {path}; it is never overwritten"),
            )),
            Err(e) if e.kind() == IoKind::NotFound => Ok(false),
            Err(e) => Err(io_failure("stat", destination, &e)),
        }
    };
    if already(&destination)? {
        return Ok(false);
    }
    match fs::hard_link(&source, &destination) {
        Ok(()) => {}
        Err(e) if e.kind() == IoKind::AlreadyExists => {
            return if already(&destination)? {
                Ok(false)
            } else {
                Err(ItemError::new(
                    ErrorKind::Conflict,
                    format!("another file is at {path}; it is never overwritten"),
                ))
            };
        }
        Err(e) if e.kind() == IoKind::CrossesDevices => {
            return Err(ItemError::new(
                ErrorKind::Failed,
                "a hard link cannot cross file systems",
            ));
        }
        Err(e) => return Err(io_failure("link", &destination, &e)),
    }
    make_read_only(&destination)?;
    Ok(true)
}

/// Delete one link file and the folders it leaves empty (up to the project's tree); `Ok(false)`
/// when there was nothing at the path. Only a regular file is removed.
fn remove_one(tree: &Path, path: &str) -> Result<bool, ItemError> {
    let parts = parts_of(path)?;
    let destination = parts
        .iter()
        .fold(tree.to_path_buf(), |p, part| p.join(part));
    match fs::symlink_metadata(&destination) {
        Err(e) if e.kind() == IoKind::NotFound => return Ok(false),
        Err(e) => return Err(io_failure("stat", &destination, &e)),
        Ok(found) if !found.is_file() => {
            return Err(ItemError::new(
                ErrorKind::Conflict,
                format!("{path} is not a file; only a link file is removed"),
            ));
        }
        Ok(_) => {}
    }
    fs::remove_file(&destination).map_err(|e| io_failure("remove", &destination, &e))?;
    let mut folder = destination.parent();
    while let Some(dir) = folder.filter(|d| *d != tree && d.starts_with(tree)) {
        if fs::remove_dir(dir).is_err() {
            break;
        }
        folder = dir.parent();
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::TempDir;

    use super::*;

    const KEY: &str =
        "projects/7/originals/ab/ab00000000000000000000000000000000000000000000000000000000000001";

    struct Store {
        _dir: TempDir,
        root: PathBuf,
        tree: PathBuf,
    }

    fn store() -> Store {
        let dir = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        let original = root.join(KEY);
        fs::create_dir_all(original.parent().unwrap()).unwrap();
        fs::write(&original, b"the original bytes").unwrap();
        let tree = root.join(READABLE).join("lib");
        one_mount(&root, &tree).unwrap();
        Store {
            _dir: dir,
            root,
            tree,
        }
    }

    /// The file's bytes: equal bytes are an equal hash, and the Python side's tests hash them.
    fn sha(path: &Path) -> Vec<u8> {
        fs::read(path).unwrap()
    }

    #[test]
    fn a_link_is_the_originals_inode_with_equal_bytes_and_a_second_call_writes_nothing() {
        let s = store();
        assert!(link_one(&s.root, &s.tree, KEY, "2024/2024-03-09/IMG.jpg").unwrap());
        let link = s.tree.join("2024/2024-03-09/IMG.jpg");
        let original = s.root.join(KEY);
        assert_eq!(sha(&link), sha(&original));
        let (a, b) = (
            fs::metadata(&link).unwrap(),
            fs::metadata(&original).unwrap(),
        );
        assert!(same_file(&a, &b), "one inode");
        assert_eq!(a.permissions().mode() & 0o777, READ_ONLY);
        assert!(!link_one(&s.root, &s.tree, KEY, "2024/2024-03-09/IMG.jpg").unwrap());
    }

    #[test]
    fn another_file_at_the_path_is_refused_and_left_as_it_was() {
        let s = store();
        let there = s.tree.join("a.jpg");
        fs::write(&there, b"mine").unwrap();
        let error = link_one(&s.root, &s.tree, KEY, "a.jpg").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Conflict);
        assert_eq!(fs::read(&there).unwrap(), b"mine");
    }

    #[test]
    fn a_path_that_leaves_the_tree_or_is_not_a_path_is_refused() {
        let s = store();
        for bad in [
            "../x.jpg",
            "a/../../x.jpg",
            "/abs.jpg",
            "a//b.jpg",
            "a\\b.jpg",
            "",
        ] {
            let error = link_one(&s.root, &s.tree, KEY, bad).unwrap_err();
            assert_eq!(error.kind, ErrorKind::BadKey, "{bad:?}");
        }
        assert!(!s.root.join("x.jpg").exists());
    }

    #[test]
    fn a_write_through_a_link_fails_and_the_original_keeps_its_hash() {
        let s = store();
        let original = s.root.join(KEY);
        let before = sha(&original);
        link_one(&s.root, &s.tree, KEY, "a.jpg").unwrap();
        let link = s.tree.join("a.jpg");
        let probe = s.root.join("probe");
        fs::write(&probe, b"x").unwrap();
        fs::set_permissions(&probe, fs::Permissions::from_mode(READ_ONLY)).unwrap();
        if fs::OpenOptions::new().write(true).open(&probe).is_ok() {
            // running as root: the kernel ignores the mode, so only the mode itself can be checked
            assert_eq!(
                fs::metadata(&link).unwrap().permissions().mode() & 0o777,
                READ_ONLY
            );
            return;
        }
        let write = fs::OpenOptions::new().write(true).open(&link);
        assert!(
            write.is_err(),
            "a read-only link cannot be opened for writing"
        );
        if let Ok(mut file) = write {
            file.write_all(b"changed").unwrap();
        }
        assert_eq!(sha(&original), before);
    }

    #[test]
    fn a_remove_deletes_the_link_and_its_empty_folders_and_never_the_original() {
        let s = store();
        link_one(&s.root, &s.tree, KEY, "2024/05/a.jpg").unwrap();
        link_one(&s.root, &s.tree, KEY, "2024/06/a.jpg").unwrap();
        assert!(remove_one(&s.tree, "2024/05/a.jpg").unwrap());
        assert!(!s.tree.join("2024/05").exists());
        assert!(s.tree.join("2024/06/a.jpg").exists());
        assert!(!remove_one(&s.tree, "2024/05/a.jpg").unwrap());
        assert!(s.tree.exists());
        assert_eq!(fs::read(s.root.join(KEY)).unwrap(), b"the original bytes");
    }

    #[test]
    fn a_tree_remove_deletes_the_whole_tree_and_touches_nothing_outside_it() {
        let s = store();
        link_one(&s.root, &s.tree, KEY, "2024/05/a.jpg").unwrap();
        link_one(&s.root, &s.tree, KEY, "b.jpg").unwrap();
        let other = s.root.join(READABLE).join("other");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("keep.jpg"), b"theirs").unwrap();
        assert!(remove_tree_at(&s.tree).unwrap());
        assert!(!s.tree.exists());
        assert_eq!(fs::read(other.join("keep.jpg")).unwrap(), b"theirs");
        assert_eq!(fs::read(s.root.join(KEY)).unwrap(), b"the original bytes");
        assert!(
            !remove_tree_at(&s.tree).unwrap(),
            "a missing tree is not an error"
        );
    }

    #[test]
    fn a_folder_is_never_removed_as_a_link() {
        let s = store();
        fs::create_dir_all(s.tree.join("d")).unwrap();
        assert_eq!(
            remove_one(&s.tree, "d").unwrap_err().kind,
            ErrorKind::Conflict
        );
    }

    #[test]
    fn a_key_that_is_not_there_is_not_found() {
        let s = store();
        let missing = "projects/7/originals/cd/cd00000000000000000000000000000000000000000000000000000000000002";
        assert_eq!(
            link_one(&s.root, &s.tree, missing, "a.jpg")
                .unwrap_err()
                .kind,
            ErrorKind::NotFound
        );
    }
}
