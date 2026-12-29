//! Keys, roots and files on a temporary directory: what a key may name, and each way a read ends.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;

use op_local_file::{FileClaim, FileRef};
use op_storage::durable::Durable;
use tempfile::TempDir;

use super::*;

const LIMIT: u64 = 1 << 20;

struct Disk {
    _dir: TempDir,
    base: PathBuf,
    roots: KeyedRoots,
}

fn disk() -> Disk {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let base = fs::canonicalize(dir.path()).expect("canonical");
    for d in ["landing/7", "source/trip", "outside"] {
        fs::create_dir_all(base.join(d)).expect("directory");
    }
    let roots = KeyedRoots::new(
        Some(&base.join("landing")),
        Some(&base.join("source")),
        LIMIT,
    )
    .expect("roots");
    Disk {
        _dir: dir,
        base,
        roots,
    }
}

fn photo(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 31 + i / 97) as u8).collect()
}

fn named(key: &str, bytes: &[u8]) -> FileRef {
    FileRef::new(key, FileClaim::of(bytes)).expect("a local key")
}

fn status(roots: &KeyedRoots, file: &FileRef) -> &'static str {
    roots.read(file).expect_err("refused").status
}

#[test]
fn a_claim_of_the_size_alone_reads_any_file_of_that_size() {
    let d = disk();
    fs::write(d.base.join("landing/7/a.0"), photo(5000)).unwrap();
    let file = FileRef::of_size("landing/7/a.0", 5000).expect("a local key");
    assert_eq!(d.roots.read(&file).expect("read").len(), 5000);
    let other = FileRef::of_size("landing/7/a.0", 4999).expect("a local key");
    assert_eq!(status(&d.roots, &other), "changed");
    assert!(file.claim().check(&photo(5000)).is_err(), "no real hash");
    // a file that changes its size between the look at it and the read is caught by the bytes
    assert!(file.check(&photo(5000)).is_ok() && file.check(&photo(4999)).is_err());
}

#[test]
fn the_detail_of_a_refused_read_does_not_hold_the_key() {
    let d = disk();
    fs::create_dir(d.base.join("landing/7/private-name")).unwrap();
    symlink(d.base.join("outside"), d.base.join("source/private-name")).unwrap();
    for key in [
        "landing/7/private-name.jpg",
        "landing/7/private-name",
        "source/private-name",
    ] {
        let refusal = d.roots.read(&named(key, b"x")).expect_err("refused");
        assert!(!refusal.detail.contains("private"), "{}", refusal.detail);
    }
    let missing = StorageError::NotFound {
        key: "projects/12/originals/ab/private-name".to_owned(),
    };
    let refusal = stored_refusal(&missing, "projects/12/originals/ab/private-name");
    assert_eq!(refusal.status, "missing");
    assert!(!refusal.detail.contains("private"), "{}", refusal.detail);
}

#[test]
fn a_file_under_each_root_is_read_whole_and_equal_to_what_was_claimed() {
    let d = disk();
    let bytes = photo(300_000);
    fs::write(d.base.join("landing/7/a.0"), &bytes).unwrap();
    fs::write(d.base.join("source/trip/IMG_1.jpg"), &bytes).unwrap();
    for key in ["landing/7/a.0", "source/trip/IMG_1.jpg"] {
        let got = d.roots.read(&named(key, &bytes)).expect("read");
        assert_eq!(got.as_ref(), bytes.as_slice(), "{key}");
    }
}

#[test]
fn an_empty_file_is_read_as_no_bytes() {
    let d = disk();
    fs::write(d.base.join("source/empty.jpg"), b"").unwrap();
    let got = d.roots.read(&named("source/empty.jpg", b"")).expect("read");
    assert!(got.is_empty());
}

#[test]
fn a_missing_file_a_missing_folder_and_a_folder_in_the_way_are_missing() {
    let d = disk();
    let claim = |key: &str| named(key, b"x");
    assert_eq!(status(&d.roots, &claim("source/trip/nope.jpg")), "missing");
    assert_eq!(status(&d.roots, &claim("source/nowhere/a.jpg")), "missing");
    fs::write(d.base.join("source/file"), b"x").unwrap();
    assert_eq!(status(&d.roots, &claim("source/file/under.jpg")), "missing");
}

#[test]
fn another_size_is_changed_before_the_file_is_read_and_the_same_size_with_other_bytes_is_too() {
    let d = disk();
    let bytes = photo(200_000);
    fs::write(d.base.join("source/a.jpg"), &bytes).unwrap();
    let claim = FileClaim::of(&bytes);
    let longer = FileClaim {
        size: claim.size + 1,
        ..claim
    };
    let shorter = FileClaim {
        size: claim.size - 1,
        ..claim
    };
    for wrong in [longer, shorter] {
        let file = FileRef::new("source/a.jpg", wrong).unwrap();
        assert_eq!(status(&d.roots, &file), "changed");
    }
    // the same length, one byte inside a hashed sample differs
    let mut edited = bytes.clone();
    edited[100_000] ^= 1;
    fs::write(d.base.join("source/a.jpg"), &edited).unwrap();
    assert_eq!(status(&d.roots, &named("source/a.jpg", &bytes)), "changed");
}

#[test]
fn a_claim_above_the_limit_is_too_large_without_the_file_being_looked_at() {
    let d = disk();
    let claim = FileClaim {
        size: LIMIT + 1,
        ..FileClaim::of(b"")
    };
    // no such file: opening it would say `missing`
    let file = FileRef::new("source/not_there.jpg", claim).unwrap();
    assert_eq!(status(&d.roots, &file), "too_large");
    let at_limit = FileClaim {
        size: LIMIT,
        ..FileClaim::of(b"")
    };
    let file = FileRef::new("source/not_there.jpg", at_limit).unwrap();
    assert_eq!(status(&d.roots, &file), "missing");
}

#[test]
fn a_file_larger_than_its_claim_is_never_held_whole() {
    let d = disk();
    let bytes = photo(4096);
    let claim = FileClaim::of(&bytes);
    fs::write(d.base.join("source/grew.jpg"), photo(4096 + 5000)).unwrap();
    let file = FileRef::new("source/grew.jpg", claim).unwrap();
    // the open file's size is compared with the claim before a byte is read
    assert_eq!(status(&d.roots, &file), "changed");
}

#[test]
fn a_symlink_that_leaves_the_root_and_a_folder_are_unreadable() {
    let d = disk();
    fs::write(d.base.join("outside/secret.jpg"), photo(100)).unwrap();
    symlink(
        d.base.join("outside/secret.jpg"),
        d.base.join("source/link.jpg"),
    )
    .unwrap();
    symlink(d.base.join("outside"), d.base.join("source/dir")).unwrap();
    let claim = FileClaim::of(&photo(100));
    for key in ["source/link.jpg", "source/dir/secret.jpg", "source/trip"] {
        let file = FileRef::new(key, claim).unwrap();
        assert_eq!(status(&d.roots, &file), "unreadable", "{key}");
    }
}

#[test]
fn a_symlink_that_stays_inside_the_root_is_followed() {
    let d = disk();
    let bytes = photo(500);
    fs::write(d.base.join("source/trip/real.jpg"), &bytes).unwrap();
    symlink("trip/real.jpg", d.base.join("source/alias.jpg")).unwrap();
    let got = d.roots.read(&named("source/alias.jpg", &bytes)).unwrap();
    assert_eq!(got.as_ref(), bytes.as_slice());
}

#[test]
fn a_root_that_is_not_configured_refuses_its_keys_and_says_which_setting() {
    let d = disk();
    let landing_only =
        KeyedRoots::new(Some(&d.base.join("landing")), None, LIMIT).expect("one root");
    let source_key = named("source/a.jpg", b"x");
    let message = landing_only
        .check(&source_key, None)
        .expect_err("no source root");
    assert!(
        message
            .to_string()
            .starts_with("root_not_configured: 'source'"),
        "{message}"
    );
    assert!(message.to_string().contains("OP_FRAME_ENGINE_SOURCE_ROOT"));
    assert!(
        landing_only
            .check(&named("landing/7/a.0", b"x"), None)
            .is_ok()
    );
    assert_eq!(status(&landing_only, &source_key), "unreadable");
    let none = KeyedRoots::none();
    assert!(none.check(&named("landing/7/a.0", b"x"), None).is_err());
    assert!(none.check(&source_key, None).is_err());
}

#[test]
fn a_root_that_is_no_directory_or_does_not_exist_refuses_the_start() {
    let d = disk();
    fs::write(d.base.join("a_file"), b"x").unwrap();
    let not_dir = KeyedRoots::new(Some(&d.base.join("a_file")), None, LIMIT).unwrap_err();
    assert!(not_dir.contains("landing root") && not_dir.contains("not a directory"));
    let absent = KeyedRoots::new(None, Some(&d.base.join("absent")), LIMIT).unwrap_err();
    assert!(absent.contains("source root") && absent.contains("not usable"));
}

const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn original_key() -> String {
    format!("projects/7/originals/01/{SHA}")
}

/// The disk's roots and a store directory beside them, with room for one project's originals.
fn with_store(d: &Disk) -> KeyedRoots {
    fs::create_dir_all(d.base.join("store/projects/7/originals/01")).unwrap();
    KeyedRoots::new(
        Some(&d.base.join("landing")),
        Some(&d.base.join("source")),
        LIMIT,
    )
    .unwrap()
    .with_store_root(Some(&d.base.join("store")))
    .expect("a store root")
}

#[test]
fn a_kept_original_is_read_like_a_landed_file_with_the_same_bytes() {
    let d = disk();
    let roots = with_store(&d);
    let bytes = photo(150_000);
    fs::write(d.base.join("landing/7/a.0"), &bytes).unwrap();
    fs::write(d.base.join("store").join(original_key()), &bytes).unwrap();
    let landed = roots.read(&named("landing/7/a.0", &bytes)).expect("landed");
    let kept = roots.read(&named(&original_key(), &bytes)).expect("kept");
    assert_eq!(kept, landed);
    // a changed file is `changed`, a file that is gone is `missing`
    let mut edited = bytes.clone();
    edited[75_000] ^= 1;
    fs::write(d.base.join("store").join(original_key()), &edited).unwrap();
    assert_eq!(status(&roots, &named(&original_key(), &bytes)), "changed");
    fs::remove_file(d.base.join("store").join(original_key())).unwrap();
    assert_eq!(status(&roots, &named(&original_key(), &bytes)), "missing");
}

#[test]
fn a_kept_original_that_is_a_link_out_of_the_store_is_unreadable() {
    let d = disk();
    let roots = with_store(&d);
    fs::write(d.base.join("outside/secret.jpg"), photo(100)).unwrap();
    symlink(
        d.base.join("outside/secret.jpg"),
        d.base.join("store").join(original_key()),
    )
    .unwrap();
    assert_eq!(
        status(&roots, &named(&original_key(), &photo(100))),
        "unreadable"
    );
}

#[test]
fn an_original_with_no_store_root_is_refused_and_the_message_names_the_setting() {
    let d = disk();
    let key = named(&original_key(), b"x");
    let message = d.roots.check(&key, None).expect_err("no store root");
    assert!(
        message
            .to_string()
            .starts_with("root_not_configured: 'projects'"),
        "{message}"
    );
    assert!(message.to_string().contains("OP_STORAGE_URL"));
    assert!(with_store(&d).check(&key, None).is_ok());
    let absent = d
        .roots
        .clone()
        .with_store_root(Some(&d.base.join("nope")))
        .unwrap_err();
    assert!(absent.contains("store root") && absent.contains("not usable"));
}

const VIDEO: &str = "0123456789abcdef0123456789abcdef";

fn still_key() -> String {
    format!("projects/7/derived/video/{VIDEO}/stills/000012500.jpg")
}

fn poster_key() -> String {
    format!("projects/7/derived/thumbs/{VIDEO}/grid_360.jpg")
}

/// Write `bytes` at `key` in the disk's store folder.
fn put_in_store(d: &Disk, key: &str, bytes: &[u8]) {
    let file = d.base.join("store").join(key);
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    fs::write(file, bytes).unwrap();
}

#[test]
fn a_kept_video_still_and_a_poster_rendition_are_read_whole_from_the_store_directory() {
    let d = disk();
    let roots = with_store(&d);
    let bytes = photo(150_000);
    for key in [still_key(), poster_key()] {
        put_in_store(&d, &key, &bytes);
        assert!(roots.check(&named(&key, &bytes), None).is_ok(), "{key}");
        let got = roots.read(&named(&key, &bytes)).expect("read");
        assert_eq!(got.as_ref(), bytes.as_slice(), "{key}");
    }
    // the same refusals as a kept original: changed bytes, a file that is gone
    let still = named(&still_key(), &bytes);
    put_in_store(&d, &still_key(), &photo(150_001));
    assert_eq!(status(&roots, &still), "changed");
    fs::remove_file(d.base.join("store").join(still_key())).unwrap();
    assert_eq!(status(&roots, &still), "missing");
}

#[test]
fn a_kept_still_that_is_a_link_out_of_the_store_is_unreadable() {
    let d = disk();
    let roots = with_store(&d);
    fs::write(d.base.join("outside/secret.jpg"), photo(100)).unwrap();
    let file = d.base.join("store").join(still_key());
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    symlink(d.base.join("outside/secret.jpg"), file).unwrap();
    assert_eq!(
        status(&roots, &named(&still_key(), &photo(100))),
        "unreadable"
    );
}

#[test]
fn a_video_still_is_never_read_from_a_bucket_and_the_refusal_says_why() {
    let d = disk();
    let bucket = memory_store(Some("photos"));
    for key in [still_key(), poster_key()] {
        let file = named(&key, b"x");
        assert!(
            d.roots.bucket_store(&file, Some(&bucket)).is_none(),
            "{key}"
        );
        let refused = d.roots.check(&file, Some(&bucket)).expect_err("a bucket");
        assert!(
            refused
                .to_string()
                .starts_with("root_not_configured: 'projects'")
                && refused.to_string().contains("file://"),
            "{refused}"
        );
        assert!(d.roots.check(&file, None).is_err());
    }
}

#[test]
fn the_poster_renditions_of_the_key_rule_are_the_engines_own() {
    let engine: Vec<&str> = crate::photo::derived_files::RENDITIONS
        .iter()
        .map(|r| r.name)
        .collect();
    assert_eq!(engine, op_local_file::POSTER_RENDITIONS);
}

fn memory_store(bucket: Option<&str>) -> Durable {
    Durable::from_store_named(
        std::sync::Arc::new(object_store::memory::InMemory::new()),
        op_storage::durable::Backend::Streamed,
        true,
        bucket.map(str::to_owned),
    )
}

#[test]
fn an_original_is_read_from_the_bucket_only_when_the_store_has_one_and_no_directory() {
    let d = disk();
    let key = named(&original_key(), b"x");
    let bucket = memory_store(Some("photos"));
    assert!(d.roots.check(&key, Some(&bucket)).is_ok());
    assert!(d.roots.bucket_store(&key, Some(&bucket)).is_some());
    // a store with no bucket name, and no store at all, give the refusal naming the setting
    let nameless = memory_store(None);
    let refused = d.roots.check(&key, Some(&nameless)).expect_err("no bucket");
    assert!(refused.to_string().contains("OP_STORAGE_URL"), "{refused}");
    assert!(d.roots.check(&key, None).is_err());
    // a landed or source file is never read from the bucket
    let landed = named("landing/7/a.0", b"x");
    assert!(d.roots.bucket_store(&landed, Some(&bucket)).is_none());
    // a local store directory wins: its originals are files, not objects
    assert!(with_store(&d).bucket_store(&key, Some(&bucket)).is_none());
}

/// Runs the read on another thread; a read that blocks fails the test after a few seconds.
fn read_bounded(roots: KeyedRoots, file: FileRef, what: &str) -> &'static str {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(roots.read(&file).expect_err("refused").status);
    });
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .unwrap_or_else(|_| {
            panic!("reading {what} blocked: a key must not open a non-regular file for ever")
        })
}

#[test]
fn a_named_pipe_a_socket_and_a_folder_are_unreadable_without_blocking() {
    use rustix::fs::{CWD, FileType, Mode, mknodat};
    let d = disk();
    mknodat(
        CWD,
        d.base.join("source/pipe.jpg"),
        FileType::Fifo,
        Mode::RUSR | Mode::WUSR,
        0,
    )
    .expect("a named pipe");
    let _socket = std::os::unix::net::UnixListener::bind(d.base.join("source/sock.jpg"))
        .expect("a socket file");
    let claim = FileClaim::of(&photo(100));
    for key in ["source/pipe.jpg", "source/sock.jpg", "source/trip"] {
        let file = FileRef::new(key, claim).unwrap();
        let roots = d.roots.clone();
        assert_eq!(read_bounded(roots, file, key), "unreadable", "{key}");
    }
}
