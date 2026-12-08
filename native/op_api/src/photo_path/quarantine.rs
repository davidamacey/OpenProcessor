//! `POST /internal/photo-path/v1/quarantine_files` and `.../quarantine_writable` (chapter 9, lane
//! L-QR): move a folder original into the hidden `.op-quarantine/` folder at the top of its own
//! source root, put it back, and ask whether a root can be written.
//!
//! A move is one no-replace rename inside one source root, never a copy and a delete: a rename
//! across mounts fails with `EXDEV` ([rename(2)](https://man7.org/linux/man-pages/man2/rename.2.html),
//! [`std::io::ErrorKind::CrossesDevices`]) and the file is refused with that reason. Nothing here
//! removes a file. The SHA-256 of the file is read before the rename and after it, and compared to
//! the one the caller expects; a different content refuses the file and moves nothing back.
//!
//! `rename` replaces an existing target, and the standard library has no no-replace rename, so the
//! move is `renameat2(..., RENAME_NOREPLACE)`
//! ([renameat2(2)](https://man7.org/linux/man-pages/man2/renameat2.2.html), through rustix's
//! `renameat_with` with `RenameFlags::NOREPLACE`): the kernel refuses an existing target with
//! `EEXIST` in the same step, which is answered `conflict`. A restore's target is the person's own
//! folder, where a sync tool may put the file back at any moment; no test-then-rename window is left
//! in which that file would be replaced.
//!
//! Keys are the ones of the other calls: `source/<root name>/<path>`. The quarantined path of
//! `source/<root>/<path>` for project `<slug>` is `source/<root>/.op-quarantine/<slug>/<path>`;
//! the Python side builds it, this call only checks that the pair is one such move inside one
//! root.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use http::StatusCode;
use op_local_file::{Root, canonical_dir, validate_key};
use op_storage::keys::StorageKey;
use serde::{Deserialize, Serialize};

use crate::errors::ApiError;
use crate::metrics::CallOutcome;
use crate::photo_path::fingerprint::sha256_of;
use crate::photo_path::items::{Call, MAX_ITEMS, on_blocking, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

/// The hidden folder at the top of a source root that holds the quarantined files.
pub const QUARANTINE_DIR: &str = ".op-quarantine";
/// The fewest key segments of a quarantined file: `source`, the root, the folder, the project
/// slug and a file name.
const QUARANTINED_MIN_SEGMENTS: usize = 5;
const WRITABLE_CALL: &str = "quarantine_writable";

/// The routes of both calls, merged into [`crate::photo_path::router`].
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/internal/photo-path/v1/quarantine_files", post(move_files))
        .route(
            "/internal/photo-path/v1/quarantine_writable",
            post(writable),
        )
}

/// One move of the call.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoveItem {
    /// The key of the file now; the entry of the answer is echoed under it.
    from: String,
    /// The key it is to have; one side of the pair is under `.op-quarantine/`, the other is not.
    to: String,
    /// The SHA-256 (lower-case hex) the content must have; without it the move only checks that
    /// the content did not change while it moved.
    #[serde(default)]
    sha256: Option<String>,
}

/// The body of `quarantine_files`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MovesBody {
    moves: Vec<MoveItem>,
}

/// The answer of one move.
#[derive(Debug, Serialize, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "`moved` is the wire name of the field"
)]
struct Moved {
    key: String,
    to: String,
    size: u64,
    sha256: String,
    /// `false`: the file was not at `from` but was already at `to` with the expected content (a
    /// move an earlier call finished), so nothing moved now.
    moved: bool,
}

async fn move_files(
    State(state): State<AppState>,
    Json(body): Json<MovesBody>,
) -> Result<Json<ItemResults>, ApiError> {
    let keys: Vec<String> = body.moves.iter().map(|m| m.from.clone()).collect();
    let by_from: std::collections::HashMap<String, MoveItem> = body
        .moves
        .into_iter()
        .map(|item| (item.from.clone(), item))
        .collect();
    let (by_from, roots) = (&by_from, &state.roots);
    run_items(&state, Call::new("quarantine_files"), &keys, |from| {
        let item = by_from.get(from.as_str()).cloned();
        let sources = roots.sources.clone();
        async move {
            let item =
                item.ok_or_else(|| ItemError::new(ErrorKind::BadKey, "no move for this key"))?;
            on_blocking(move || move_one(&sources, &from, &item)).await?
        }
    })
    .await
}

/// The body of `quarantine_writable`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WritableBody {
    /// Root names: the second segment of a `source/<root>/...` key.
    roots: Vec<String>,
}

/// One root's answer.
#[derive(Debug, Serialize, PartialEq, Eq)]
struct Writability {
    root: String,
    writable: bool,
    /// Why not, for a log or a served sentence; `null` when writable.
    detail: Option<String>,
}

async fn writable(
    State(state): State<AppState>,
    Json(body): Json<WritableBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if body.roots.len() > MAX_ITEMS {
        state
            .metrics
            .photo_path_call(WRITABLE_CALL, CallOutcome::Rejected);
        return Err(body_field_refusal(
            "roots",
            None,
            format!(
                "at most {MAX_ITEMS} roots per call, got {}",
                body.roots.len()
            ),
            "too_long",
        ));
    }
    let sources: Arc<PathBuf> = Arc::new(state.roots.sources.clone());
    let answers = tokio::task::spawn_blocking(move || {
        body.roots
            .into_iter()
            .map(|name| probe(&sources, &name))
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|e| {
        state
            .metrics
            .photo_path_call(WRITABLE_CALL, CallOutcome::Unavailable);
        ApiError::coded(
            StatusCode::SERVICE_UNAVAILABLE,
            "probe_failed",
            format!("the writability probe did not finish: {e}"),
        )
    })?;
    state
        .metrics
        .photo_path_call(WRITABLE_CALL, CallOutcome::Ok);
    Ok(Json(serde_json::json!({ "results": answers })))
}

/// Whether the front can create the quarantine folder at the top of root `name`; the folder is
/// the first thing a move needs, so this is the question the library setting asks. It creates
/// `.op-quarantine/` when it can, and changes nothing on a read-only mount.
fn probe(sources: &Path, name: &str) -> Writability {
    let refuse = |detail: String| Writability {
        root: name.to_owned(),
        writable: false,
        detail: Some(detail),
    };
    if validate_key(&format!("source/{name}")).is_err() || name.contains('/') {
        return refuse(format!("{name:?} is not a root name"));
    }
    let root = match root_dir(sources, name) {
        Ok(root) => root,
        Err(e) => return refuse(e.detail),
    };
    match ensure_dirs(&root, &[QUARANTINE_DIR]) {
        Ok(()) => Writability {
            root: name.to_owned(),
            writable: true,
            detail: None,
        },
        Err(e) => refuse(e.detail),
    }
}

/// Which way a move goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direction {
    /// From the folder into `.op-quarantine/`.
    In,
    /// From `.op-quarantine/` back to the folder.
    Out,
}

/// A checked pair: the canonical root folder and the two paths below it.
struct Plan {
    root: PathBuf,
    from: Vec<String>,
    to: Vec<String>,
}

fn is_quarantined(segments: &[&str]) -> bool {
    segments.get(2) == Some(&QUARANTINE_DIR)
}

/// Check that `from` and `to` are one `.op-quarantine` move inside one source root.
fn plan(sources: &Path, from: &StorageKey, to: &str) -> Result<Plan, ItemError> {
    let to_key = StorageKey::parse(to).map_err(ItemError::from)?;
    if from.root() != Root::Source || to_key.root() != Root::Source {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            "a quarantine move is between source keys",
        ));
    }
    let from_segments: Vec<&str> = from.as_str().split('/').collect();
    let to_segments: Vec<&str> = to_key.as_str().split('/').collect();
    if from_segments.get(1) != to_segments.get(1) {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            "a quarantine move stays inside one source root",
        ));
    }
    let direction = match (is_quarantined(&from_segments), is_quarantined(&to_segments)) {
        (false, true) => Direction::In,
        (true, false) => Direction::Out,
        _ => {
            return Err(ItemError::new(
                ErrorKind::NotAllowed,
                "a quarantine move goes between a folder and its .op-quarantine folder",
            ));
        }
    };
    let quarantined = if direction == Direction::In {
        &to_segments
    } else {
        &from_segments
    };
    if quarantined.len() < QUARANTINED_MIN_SEGMENTS {
        return Err(ItemError::new(
            ErrorKind::BadKey,
            "a quarantined key is .op-quarantine/<project slug>/<path>",
        ));
    }
    let name = from_segments.get(1).copied().unwrap_or_default();
    let owned = |segments: &[&str]| segments[2..].iter().map(|s| (*s).to_owned()).collect();
    Ok(Plan {
        root: root_dir(sources, name)?,
        from: owned(&from_segments),
        to: owned(&to_segments),
    })
}

/// The canonical folder of root `name`, inside the sources folder.
fn root_dir(sources: &Path, name: &str) -> Result<PathBuf, ItemError> {
    let root = canonical_dir(&sources.join(name)).map_err(|_| {
        ItemError::new(
            ErrorKind::NotFound,
            format!("the source root {name:?} is not mounted"),
        )
    })?;
    if root.starts_with(sources) {
        Ok(root)
    } else {
        Err(ItemError::new(
            ErrorKind::NotAllowed,
            format!("the source root {name:?} resolves outside the sources folder"),
        ))
    }
}

fn join(root: &Path, segments: &[String]) -> PathBuf {
    segments.iter().fold(root.to_path_buf(), |p, s| p.join(s))
}

/// The item error of an I/O failure while writing: a read-only mount or a refused permission is
/// `read_only`, a rename across mounts `cross_device`, a missing path `not_found`.
fn write_error(what: &str, e: &io::Error) -> ItemError {
    let kind = match e.kind() {
        io::ErrorKind::ReadOnlyFilesystem | io::ErrorKind::PermissionDenied => ErrorKind::ReadOnly,
        io::ErrorKind::CrossesDevices => ErrorKind::CrossDevice,
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => ErrorKind::NotFound,
        _ => ErrorKind::Failed,
    };
    ItemError::new(kind, format!("{what}: {e}"))
}

/// Create the folders `segments` below `root`, one at a time; a component that exists must be a
/// real folder, never a symlink (one could lead out of the root).
fn ensure_dirs<S: AsRef<str>>(root: &Path, segments: &[S]) -> Result<(), ItemError> {
    let mut path = root.to_path_buf();
    for segment in segments {
        path.push(segment.as_ref());
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => {
                return Err(ItemError::new(
                    ErrorKind::NotAllowed,
                    format!("{} is not a plain folder", path.display()),
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => match fs::create_dir(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(write_error(&format!("create {}", path.display()), &e)),
            },
            Err(e) => return Err(write_error(&format!("look at {}", path.display()), &e)),
        }
    }
    Ok(())
}

fn expected_hash(item: &MoveItem) -> Result<Option<&str>, ItemError> {
    match item.sha256.as_deref() {
        None => Ok(None),
        Some(h) if h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) => {
            Ok(Some(h))
        }
        Some(_) => Err(ItemError::new(
            ErrorKind::BadKey,
            "sha256 is 64 lower-case hex characters",
        )),
    }
}

fn changed(what: &str, expected: &str, found: &str) -> ItemError {
    ItemError::new(
        ErrorKind::Failed,
        format!("changed: {what} has SHA-256 {found}, expected {expected}"),
    )
}

/// One move, on a blocking thread.
fn move_one(sources: &Path, from: &StorageKey, item: &MoveItem) -> Result<Moved, ItemError> {
    let expect = expected_hash(item)?;
    let plan = plan(sources, from, &item.to)?;
    let (from_path, to_path) = (join(&plan.root, &plan.from), join(&plan.root, &plan.to));
    let answer = |size: u64, sha256: String, moved: bool| Moved {
        key: from.to_string(),
        to: item.to.clone(),
        size,
        sha256,
        moved,
    };
    match fs::symlink_metadata(&from_path) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => {
            return Err(ItemError::new(
                ErrorKind::NotReadable,
                "not a regular file (a link or a folder is never moved)",
            ));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return already_moved(&to_path, expect).map(|(size, sha)| answer(size, sha, false));
        }
        Err(e) => return Err(write_error("look at the file", &e)),
    }
    let parent = from_path.parent().unwrap_or(&plan.root);
    let canonical = fs::canonicalize(parent).map_err(|e| write_error("resolve the folder", &e))?;
    if !canonical.starts_with(&plan.root) {
        return Err(ItemError::new(
            ErrorKind::NotAllowed,
            "the file's folder resolves outside its source root",
        ));
    }
    let (before_size, before) = sha256_of(&from_path)?;
    let before = before.to_string();
    if let Some(wanted) = expect
        && before != wanted
    {
        return Err(changed("the file", wanted, &before));
    }
    if let Some((_, folders)) = plan.to.split_last() {
        ensure_dirs(&plan.root, folders)?;
    }
    rename_noreplace(&from_path, &to_path)?;
    let (_, after) = sha256_of(&to_path)?;
    let after = after.to_string();
    if after != before {
        return Err(changed("the moved file", &before, &after));
    }
    Ok(answer(before_size, after, true))
}

/// Rename `from` to `to` unless `to` exists, in one system call: `EEXIST` is `conflict`, any other
/// error is mapped by [`write_error`].
fn rename_noreplace(from: &Path, to: &Path) -> Result<(), ItemError> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    match renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE) {
        Ok(()) => Ok(()),
        Err(rustix::io::Errno::EXIST) => Err(ItemError::new(
            ErrorKind::Conflict,
            "the target already exists; nothing was moved",
        )),
        Err(e) => Err(write_error("rename", &io::Error::from(e))),
    }
}

/// The answer for a file that is not at `from`: it is already at `to` with the expected content
/// (an earlier call moved it), or it is lost.
fn already_moved(to_path: &Path, expect: Option<&str>) -> Result<(u64, String), ItemError> {
    let lost = || {
        ItemError::new(
            ErrorKind::NotFound,
            "the file is not at the key and not at the target",
        )
    };
    let Some(wanted) = expect else {
        return Err(lost());
    };
    match fs::symlink_metadata(to_path) {
        Ok(meta) if meta.is_file() => {}
        _ => return Err(lost()),
    }
    let (size, found) = sha256_of(to_path)?;
    let found = found.to_string();
    if found == wanted {
        Ok((size, found))
    } else {
        Err(changed("the file at the target", wanted, &found))
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    const SLUG: &str = "library";

    struct Bed {
        _dir: TempDir,
        sources: PathBuf,
    }

    fn bed() -> Bed {
        let dir = tempfile::tempdir().unwrap();
        let sources = fs::canonicalize(dir.path()).unwrap();
        fs::create_dir(sources.join("source_root")).unwrap();
        Bed { _dir: dir, sources }
    }

    impl Bed {
        fn put(&self, relative: &str, bytes: &[u8]) -> PathBuf {
            let path = self.sources.join("source_root").join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, bytes).unwrap();
            path
        }

        fn at(&self, relative: &str) -> PathBuf {
            self.sources.join("source_root").join(relative)
        }
    }

    fn sha(bytes: &[u8]) -> String {
        use op_storage::hash::Sha256Stream;
        let mut stream = Sha256Stream::new();
        stream.update(bytes);
        stream.finish().to_string()
    }

    fn item(from: &str, to: &str, bytes: Option<&[u8]>) -> MoveItem {
        MoveItem {
            from: from.to_owned(),
            to: to.to_owned(),
            sha256: bytes.map(sha),
        }
    }

    fn run(bed: &Bed, item: &MoveItem) -> Result<Moved, ItemError> {
        move_one(&bed.sources, &StorageKey::parse(&item.from).unwrap(), item)
    }

    fn quarantined(path: &str) -> String {
        format!("source/source_root/{QUARANTINE_DIR}/{SLUG}/{path}")
    }

    #[test]
    fn a_file_moves_in_and_back_with_the_same_bytes_and_is_never_removed() {
        let bed = bed();
        let bytes = b"the original bytes";
        bed.put("trips/2019/a.jpg", bytes);
        let to = quarantined("trips/2019/a.jpg");

        let moved = run(
            &bed,
            &item("source/source_root/trips/2019/a.jpg", &to, Some(bytes)),
        )
        .unwrap();
        assert!(moved.moved);
        assert_eq!(moved.sha256, sha(bytes));
        assert!(!bed.at("trips/2019/a.jpg").exists());
        let held = bed.at(&format!("{QUARANTINE_DIR}/{SLUG}/trips/2019/a.jpg"));
        assert_eq!(fs::read(&held).unwrap(), bytes);

        let back = run(
            &bed,
            &item(&to, "source/source_root/trips/2019/a.jpg", Some(bytes)),
        )
        .unwrap();
        assert!(back.moved);
        assert_eq!(fs::read(bed.at("trips/2019/a.jpg")).unwrap(), bytes);
        assert!(!held.exists());
    }

    #[test]
    fn a_move_that_a_crash_left_unfinished_is_found_by_its_hash() {
        let bed = bed();
        let bytes = b"already in quarantine";
        let to = quarantined("a.jpg");
        let held = bed.put(&format!("{QUARANTINE_DIR}/{SLUG}/a.jpg"), bytes);

        let again = run(&bed, &item("source/source_root/a.jpg", &to, Some(bytes))).unwrap();
        assert!(!again.moved);
        assert_eq!(again.sha256, sha(bytes));
        assert_eq!(fs::read(held).unwrap(), bytes);

        let no_hash = run(&bed, &item("source/source_root/a.jpg", &to, None)).unwrap_err();
        assert_eq!(no_hash.kind, ErrorKind::NotFound);
        let other = run(
            &bed,
            &item("source/source_root/a.jpg", &to, Some(b"someone else")),
        )
        .unwrap_err();
        assert_eq!(other.kind, ErrorKind::Failed);
        assert!(other.detail.starts_with("changed:"), "{}", other.detail);
    }

    #[test]
    fn the_no_replace_rename_never_replaces_a_target_and_leaves_both_files() {
        let bed = bed();
        let from = bed.put("a.jpg", b"ours");
        let to = bed.put("back/a.jpg", b"put back by a sync tool");
        let refused = rename_noreplace(&from, &to).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Conflict);
        assert_eq!(fs::read(&from).unwrap(), b"ours");
        assert_eq!(fs::read(&to).unwrap(), b"put back by a sync tool");
        let free = bed.at("back/b.jpg");
        rename_noreplace(&from, &free).unwrap();
        assert!(!from.exists());
        assert_eq!(fs::read(&free).unwrap(), b"ours");
    }

    #[test]
    fn an_existing_target_a_changed_file_and_a_missing_file_refuse_and_move_nothing() {
        let bed = bed();
        let src = bed.put("a.jpg", b"one");
        let to = quarantined("a.jpg");
        let target = bed.put(&format!("{QUARANTINE_DIR}/{SLUG}/a.jpg"), b"two");

        let exists = run(&bed, &item("source/source_root/a.jpg", &to, Some(b"one"))).unwrap_err();
        assert_eq!(exists.kind, ErrorKind::Conflict);
        assert_eq!(fs::read(&src).unwrap(), b"one");
        assert_eq!(fs::read(&target).unwrap(), b"two");

        let b = bed.put("b.jpg", b"three");
        let wrong = run(
            &bed,
            &item(
                "source/source_root/b.jpg",
                &quarantined("b.jpg"),
                Some(b"not three"),
            ),
        )
        .unwrap_err();
        assert_eq!(wrong.kind, ErrorKind::Failed);
        assert_eq!(fs::read(&b).unwrap(), b"three");
        assert!(!bed.at(&format!("{QUARANTINE_DIR}/{SLUG}/b.jpg")).exists());

        let gone = run(
            &bed,
            &item(
                "source/source_root/none.jpg",
                &quarantined("none.jpg"),
                None,
            ),
        )
        .unwrap_err();
        assert_eq!(gone.kind, ErrorKind::NotFound);
    }

    #[test]
    fn only_a_pair_inside_one_root_between_a_folder_and_its_quarantine_is_a_move() {
        let bed = bed();
        bed.put("a.jpg", b"x");
        fs::create_dir(bed.sources.join("archive")).unwrap();
        let cases = [
            (
                "source/source_root/a.jpg",
                "source/archive/.op-quarantine/s/a.jpg",
            ),
            ("source/source_root/a.jpg", "source/source_root/b.jpg"),
            ("source/source_root/a.jpg", "landing/x/a.jpg"),
            (
                "source/source_root/.op-quarantine/s/a.jpg",
                "source/source_root/.op-quarantine/s/b.jpg",
            ),
            (
                "source/source_root/a.jpg",
                "source/source_root/.op-quarantine/a.jpg",
            ),
        ];
        for (from, to) in cases {
            let refused = run(&bed, &item(from, to, None)).unwrap_err();
            assert!(
                matches!(refused.kind, ErrorKind::NotAllowed | ErrorKind::BadKey),
                "{from} -> {to}: {refused:?}"
            );
        }
        assert!(bed.at("a.jpg").exists());
    }

    #[test]
    fn a_symlink_is_never_moved_and_never_followed_out_of_the_root() {
        use std::os::unix::fs::symlink;

        let bed = bed();
        let outside = bed.sources.join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("secret.jpg"), b"secret").unwrap();
        symlink(outside.join("secret.jpg"), bed.at("link.jpg")).unwrap();
        symlink(&outside, bed.at("dir")).unwrap();

        let file_link = run(
            &bed,
            &item(
                "source/source_root/link.jpg",
                &quarantined("link.jpg"),
                None,
            ),
        )
        .unwrap_err();
        assert_eq!(file_link.kind, ErrorKind::NotReadable);
        let dir_link = run(
            &bed,
            &item(
                "source/source_root/dir/secret.jpg",
                &quarantined("dir/secret.jpg"),
                None,
            ),
        )
        .unwrap_err();
        assert_eq!(dir_link.kind, ErrorKind::NotAllowed);
        assert_eq!(fs::read(outside.join("secret.jpg")).unwrap(), b"secret");

        symlink(&outside, bed.at(QUARANTINE_DIR)).unwrap();
        bed.put("c.jpg", b"c");
        let planted = run(
            &bed,
            &item("source/source_root/c.jpg", &quarantined("c.jpg"), None),
        )
        .unwrap_err();
        assert_eq!(planted.kind, ErrorKind::NotAllowed);
        assert!(bed.at("c.jpg").exists());
        assert!(!outside.join(SLUG).exists());
    }

    #[test]
    fn a_root_probe_creates_the_folder_where_it_can_and_names_a_root_that_is_not_there() {
        let bed = bed();
        let ok = probe(&bed.sources, "source_root");
        assert_eq!(
            ok,
            Writability {
                root: "source_root".into(),
                writable: true,
                detail: None
            }
        );
        assert!(bed.at(QUARANTINE_DIR).is_dir());
        let missing = probe(&bed.sources, "archive");
        assert!(!missing.writable);
        assert!(missing.detail.unwrap().contains("not mounted"));
        assert!(!probe(&bed.sources, "../x").writable);
        assert!(!probe(&bed.sources, "a/b").writable);
    }

    #[test]
    fn a_read_only_folder_refuses_the_probe_and_the_move_with_read_only() {
        use std::os::unix::fs::PermissionsExt;

        let bed = bed();
        bed.put("a.jpg", b"x");
        let root = bed.sources.join("source_root");
        fs::set_permissions(&root, fs::Permissions::from_mode(0o555)).unwrap();
        // a process with the privilege to write anywhere (root) is not stopped by the mode
        let writable_anyway = fs::File::create(root.join(".w")).is_ok();
        let answer = probe(&bed.sources, "source_root");
        let moved = run(
            &bed,
            &item("source/source_root/a.jpg", &quarantined("a.jpg"), None),
        );
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
        if writable_anyway {
            return;
        }
        assert!(!answer.writable);
        assert_eq!(moved.unwrap_err().kind, ErrorKind::ReadOnly);
        assert!(bed.at("a.jpg").exists());
    }
}
