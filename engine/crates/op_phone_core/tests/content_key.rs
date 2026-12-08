//! The content key against Python: `tests/goldens/image_ids.json` holds, for every committed test
//! image the imohash goldens cover, the imohash from py-imohash 1.1.0, `content_image_id` of it
//! (`src/services/near_duplicates/content_key.py`) and `hashlib.sha256` of the bytes.

use std::path::{Path, PathBuf};

use op_phone_core::content_key::{hash_file, image_id_of};
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn goldens() -> Vec<Value> {
    let text = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/image_ids.json"),
    )
    .expect("the goldens file is committed");
    let all: Value = serde_json::from_str(&text).expect("JSON");
    all["files"].as_array().expect("a list").clone()
}

#[test]
fn the_image_id_of_every_golden_equals_pythons_content_image_id() {
    let rows = goldens();
    assert!(rows.len() >= 20, "{} goldens", rows.len());
    for row in rows {
        assert_eq!(
            image_id_of(row["imohash"].as_str().unwrap()),
            row["image_id"].as_str().unwrap(),
            "{}",
            row["file"]
        );
    }
}

#[test]
fn hashing_a_golden_file_gives_pythons_imohash_image_id_sha256_and_size() {
    for row in goldens() {
        let path = repo_root().join(row["file"].as_str().unwrap());
        let hashes = hash_file(&path).unwrap();
        assert_eq!(hashes.imohash, row["imohash"].as_str().unwrap(), "{path:?}");
        assert_eq!(
            hashes.image_id,
            row["image_id"].as_str().unwrap(),
            "{path:?}"
        );
        assert_eq!(hashes.sha256, row["sha256"].as_str().unwrap(), "{path:?}");
        assert_eq!(hashes.size, row["size"].as_u64().unwrap(), "{path:?}");
    }
}

#[test]
fn synthetic_sizes_around_the_sampling_threshold_equal_python_through_hash_file() {
    // `imohash.json`'s `synthetic` rows were written from py-imohash 1.1.0 for bytes of this
    // pattern (sizes below, at and above the 128 KiB threshold, so both branches run).
    let text = std::fs::read_to_string(
        repo_root().join("engine/crates/op_media/tests/goldens/imohash.json"),
    )
    .unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.bin");
    let mut sampled = 0;
    for case in all["synthetic"].as_array().unwrap() {
        let size = case["size"].as_u64().unwrap();
        let bytes: Vec<u8> = (0..size)
            .map(|i| (((i * 2_654_435_761) >> 13) ^ (i >> 16)) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let hashes = hash_file(&path).unwrap();
        assert_eq!(hashes.imohash, case["hex"].as_str().unwrap(), "size {size}");
        assert_eq!(hashes.size, size);
        sampled += usize::from(size >= 128 * 1024);
    }
    assert!(sampled > 0, "no case reached the sampled branch");
}

#[test]
fn a_missing_file_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let err = hash_file(&dir.path().join("nothing.jpg")).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}
