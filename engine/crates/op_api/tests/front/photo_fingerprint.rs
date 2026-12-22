//! `POST /internal/photo-path/v1/fingerprint` against real files in a temporary store, and the
//! folders both photo-file calls (`fingerprint`, `capture`) run over.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use axum::body::Body;
use http::StatusCode;
use op_api::settings::ApiSettings;
use op_local_file::imohash::hash_reader;
use serde_json::{Value, json};

use crate::photo_capture::fake_exiftool;
use crate::support::{Answer, Front, bounded, request, send, settings, start_both};

const UNUSED_UPSTREAM: &str = "127.0.0.1:9";
const CALL: &str = "/internal/photo-path/v1/fingerprint";

/// `b"abc"`: the key name of an original in the tests of `capture`; it is not a picture.
pub const ABC: &[u8] = b"abc";
pub const ABC_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

/// The modification time every file the [`Store`] writes has, in nanoseconds since the epoch: a
/// value with a nanosecond part, so a front that answered seconds or microseconds would differ.
pub const MTIME_NS: i64 = 1_700_000_000_123_456_789;

fn set_mtime(path: &Path, mtime_ns: i64) {
    let at = UNIX_EPOCH + Duration::from_nanos(u64::try_from(mtime_ns).unwrap());
    fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(at)
        .unwrap();
}

/// The committed test pictures of the host decoder, under the repository root.
const HOST_IMAGES: &str = "engine/crates/frame_engine/tests/golden/host";

/// `jpeg_baseline_420_small.jpg`: 23 by 15, no orientation tag. The digests come from the Python
/// `content_sha256` and `content_imohash` over the file.
const SMALL: &str = "jpeg_baseline_420_small.jpg";
const SMALL_LEN: usize = 817;
const SMALL_SHA256: &str = "e3a02ff8de5544a2d2b2070d89c2fadfdfadb36e2ab1542c654258d9517b9361";
const SMALL_IMOHASH: &str = "b106e661777a752ec6a11680d07414bf";

/// [`SMALL`] followed by `i % 251` bytes up to 300,000: over the 128 KiB where the sampled hash
/// starts, still a picture to ExifTool. Digests from the same Python functions.
const BIG_LEN: usize = 300_000;
const BIG_SHA256: &str = "ab2412bb388889036d266166c8f63fbe715922d563fd09eeed669e134ee7702b";
const BIG_IMOHASH: &str = "e0a7129b632ac758c4c4f22663ad8a14";

/// The bytes of a committed host test picture.
pub fn host_image(name: &str) -> Vec<u8> {
    fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join(HOST_IMAGES)
            .join(name),
    )
    .unwrap()
}

fn big() -> Vec<u8> {
    let mut bytes = host_image(SMALL);
    let padding = BIG_LEN - bytes.len();
    bytes.extend((0..padding).map(|i| (i % 251) as u8));
    bytes
}

/// A store with its landing folder inside it and a sources folder, in the build's scratch folder.
pub struct Store {
    _dir: tempfile::TempDir,
    root: PathBuf,
    sources: PathBuf,
    /// The settings of a front over these folders.
    pub settings: ApiSettings,
}

impl Store {
    /// Make the folders; `extra` are more environment settings for the front.
    pub fn new(extra: &[(&str, &str)]) -> Self {
        let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
        let base = fs::canonicalize(dir.path()).unwrap();
        let (root, sources) = (base.join("store"), base.join("sources"));
        fs::create_dir_all(root.join("landing")).unwrap();
        fs::create_dir_all(&sources).unwrap();
        let (url, landing, source) = (
            format!("file://{}", root.display()),
            root.join("landing").display().to_string(),
            sources.display().to_string(),
        );
        let mut pairs = vec![
            ("OP_STORAGE_URL", url.as_str()),
            ("OP_LANDING_ROOT", landing.as_str()),
            ("OP_SOURCE_ROOT", source.as_str()),
        ];
        pairs.extend_from_slice(extra);
        Self {
            settings: settings(UNUSED_UPSTREAM.parse().unwrap(), &pairs),
            _dir: dir,
            root,
            sources,
        }
    }

    fn write(path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
        set_mtime(path, MTIME_NS);
    }

    /// A landed file; the key is `landing/12/<name>`.
    pub fn landing(&self, name: &str, bytes: &[u8]) -> String {
        Self::write(&self.root.join("landing/12").join(name), bytes);
        format!("landing/12/{name}")
    }

    /// A source file; the key is `source/source_root/<rel>`.
    pub fn source(&self, rel: &str, bytes: &[u8]) -> String {
        Self::write(&self.sources.join("source_root").join(rel), bytes);
        format!("source/source_root/{rel}")
    }

    /// A derived file of project 12: `projects/12/derived/thumbs/<image id>/<name>`.
    pub fn derived(&self, image_id: &str, name: &str, bytes: &[u8]) -> String {
        let key = format!("projects/12/derived/thumbs/{image_id}/{name}");
        Self::write(&self.root.join(&key), bytes);
        key
    }

    /// The kept still of a video frame of project 12:
    /// `projects/12/derived/video/<video id>/stills/<ms, nine digits>.jpg`.
    pub fn still(&self, video_id: &str, ms: u32, bytes: &[u8]) -> String {
        self.still_named(video_id, &format!("{ms:09}.jpg"), bytes)
    }

    /// A file of project 12's `stills` folder under any name, to plant a key that is nearly right.
    fn still_named(&self, video_id: &str, name: &str, bytes: &[u8]) -> String {
        let key = format!("projects/12/derived/video/{video_id}/stills/{name}");
        Self::write(&self.root.join(&key), bytes);
        key
    }

    /// A kept original of project 12 under its SHA-256 (the caller gives the digest).
    pub fn original(&self, sha256: &str, bytes: &[u8]) -> String {
        let key = format!("projects/12/originals/{}/{sha256}", &sha256[..2]);
        Self::write(&self.root.join(&key), bytes);
        key
    }
}

/// POST `keys` to the internal call `path`.
pub async fn call(front: &Front, path: &str, keys: &[String]) -> Answer {
    post(front, path, json!({ "keys": keys })).await
}

/// POST `keys` to `fingerprint` asking for the size of each header too.
pub async fn call_with_size(front: &Front, keys: &[String]) -> Answer {
    post(front, CALL, json!({ "keys": keys, "dimensions": true })).await
}

async fn post(front: &Front, path: &str, body: Value) -> Answer {
    send(
        request(front, "POST", path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

/// The entries of a 200 answer.
pub fn results(answer: &Answer) -> Vec<Value> {
    assert_eq!(answer.status, StatusCode::OK, "{:?}", answer.body);
    answer.json()["results"].as_array().unwrap().clone()
}

fn fingerprint(key: &str, size: usize, imohash: &str, sha256: &str) -> Value {
    json!({"key": key, "size": size, "mtime_ns": MTIME_NS, "imohash": imohash, "sha256": sha256})
}

#[tokio::test]
async fn the_hashes_equal_python_and_op_local_file_for_small_and_sampled_files() {
    bounded("fingerprint_hashes", async {
        let store = Store::new(&[]);
        let big = big();
        let small = host_image(SMALL);
        let keys = [
            store.landing("small.u.0", &small),
            store.source("a/big.jpg", &big),
        ];
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        assert_eq!(
            got,
            [
                fingerprint(&keys[0], SMALL_LEN, SMALL_IMOHASH, SMALL_SHA256),
                fingerprint(&keys[1], BIG_LEN, BIG_IMOHASH, BIG_SHA256),
            ]
        );
        for (bytes, want) in [
            (small.as_slice(), SMALL_IMOHASH),
            (big.as_slice(), BIG_IMOHASH),
        ] {
            let ours = hash_reader(&mut Cursor::new(bytes)).unwrap();
            assert_eq!(ours.to_hex(), want);
        }
    })
    .await;
}

#[tokio::test]
async fn an_original_answers_as_the_same_bytes_under_landing_do() {
    bounded("fingerprint_original", async {
        let store = Store::new(&[]);
        let big = big();
        let landed = store.landing("big.u.0", &big);
        let kept = store.original(BIG_SHA256, &big);
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &[landed.clone(), kept.clone()]).await);
        let want = |key: &str| fingerprint(key, BIG_LEN, BIG_IMOHASH, BIG_SHA256);
        assert_eq!(got[0], want(&landed));
        assert_eq!(got[1], want(&kept));
    })
    .await;
}

/// An edit saved over a file in place is a new `mtime_ns` and new hashes in the next answer, and
/// the answer's `mtime_ns` is the file's own modification time to the nanosecond, with or without
/// the header size.
#[tokio::test]
async fn an_edit_in_place_changes_mtime_ns_and_the_hashes_together() {
    bounded("fingerprint_mtime", async {
        let store = Store::new(&[]);
        let key = store.source("a/edited.jpg", &host_image(SMALL));
        let (_public, internal) = start_both(store.settings.clone()).await;
        let first = results(&call(&internal, CALL, std::slice::from_ref(&key)).await);
        assert_eq!(first[0]["mtime_ns"], MTIME_NS);

        let path = store.sources.join("source_root/a/edited.jpg");
        let later = MTIME_NS + 86_400_000_000_007;
        fs::write(&path, big()).unwrap();
        set_mtime(&path, later);
        for sized in [false, true] {
            let answer = if sized {
                call_with_size(&internal, std::slice::from_ref(&key)).await
            } else {
                call(&internal, CALL, std::slice::from_ref(&key)).await
            };
            let got = results(&answer);
            assert_eq!(got[0]["mtime_ns"], later, "sized: {sized}");
            assert_eq!(got[0]["sha256"], BIG_SHA256, "sized: {sized}");
            assert_eq!(got[0]["size"], BIG_LEN, "sized: {sized}");
        }
    })
    .await;
}

fn kind(entry: &Value) -> &str {
    entry["error"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{entry}"))
}

#[tokio::test]
async fn a_bad_key_a_missing_file_and_a_folder_are_error_values_in_place() {
    bounded("fingerprint_errors", async {
        let store = Store::new(&[]);
        let good = store.landing("small.u.0", &host_image(SMALL));
        fs::create_dir_all(store.root.join("landing/12/a_folder")).unwrap();
        let derived = "projects/12/derived/crops/ab/cd_0.jpg".to_owned();
        let dotted = "landing/12/../../x".to_owned();
        let absent_original = format!("projects/12/originals/ba/{ABC_SHA256}");
        let keys = [
            dotted.clone(),
            "landing/12/missing".to_owned(),
            good.clone(),
            "landing/12/a_folder".to_owned(),
            derived.clone(),
            absent_original.clone(),
            "projects/12/originals/ab/../../x".to_owned(),
        ];
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        assert_eq!(got.len(), keys.len());
        for (entry, key) in got.iter().zip(&keys) {
            assert_eq!(entry["key"], key.as_str(), "{entry}");
        }
        assert_eq!(kind(&got[0]), "bad_key");
        assert_eq!(kind(&got[1]), "not_found");
        assert_eq!(got[2]["sha256"], SMALL_SHA256);
        assert_eq!(kind(&got[3]), "not_readable");
        assert_eq!(kind(&got[4]), "bad_key");
        assert_eq!(kind(&got[5]), "not_found");
        assert_eq!(kind(&got[6]), "bad_key");
    })
    .await;
}

/// The still a video face is cut from and the poster rendition a video row is rendered from are
/// read like an original; every near-miss of either key, though the file is there, is `bad_key`.
#[tokio::test]
async fn a_kept_video_still_and_a_poster_rendition_answer_and_every_near_miss_is_a_bad_key() {
    bounded("fingerprint_still", async {
        let store = Store::new(&[]);
        let small = host_image(SMALL);
        let video = "0123456789abcdef0123456789abcdef";
        let still = store.still(video, 12_500, &small);
        let poster = store.derived(video, "grid_360.jpg", &small);
        let near_misses = [
            // each of these is a real file, so only the key rule can refuse it
            store.still(&video.to_uppercase(), 12_500, &small),
            store.still(&video[..31], 12_500, &small),
            store.still_named(video, "0000125000.jpg", &small),
            store.still_named(video, "000012500.jpeg", &small),
            store.derived(video, "mid_999.jpg", &small),
            store.derived(video, "motion.mp4", &small),
            store.derived(&video.to_uppercase(), "grid_360.jpg", &small),
            "projects/12/derived/crops/ab/cd_0.jpg".to_owned(),
            format!("projects/12/derived/video/{video}/storyboard/0.jpg"),
            format!("projects/12/derived/video/{video}/stills/extra/000012500.jpg"),
            format!("projects/12/derived/video/{video}/stills/../stills/000012500.jpg"),
            format!("projects/012/derived/video/{video}/stills/000012500.jpg"),
        ];
        let mut keys = vec![still.clone(), poster.clone()];
        keys.extend(near_misses.iter().cloned());
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        assert_eq!(got.len(), keys.len());
        for (entry, key) in got.iter().zip([&still, &poster]) {
            assert_eq!(
                *entry,
                fingerprint(key, SMALL_LEN, SMALL_IMOHASH, SMALL_SHA256)
            );
        }
        for (entry, key) in got[2..].iter().zip(&near_misses) {
            assert_eq!(kind(entry), "bad_key", "{key}: {entry}");
        }
    })
    .await;
}

#[tokio::test]
async fn more_than_512_keys_is_a_422_and_512_are_answered() {
    bounded("fingerprint_512", async {
        let store = Store::new(&[]);
        let (_public, internal) = start_both(store.settings.clone()).await;
        let keys: Vec<String> = (0..513).map(|_| "landing/12/none".to_owned()).collect();
        let answer = call(&internal, CALL, &keys).await;
        assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            results(&call(&internal, CALL, &keys[..512]).await).len(),
            512
        );
    })
    .await;
}

/// The oriented size of a picture, read from its header: a rotated JPEG and TIFF swap the sides
/// of the stored 23 by 15, a PNG turned by 180 degrees does not, a JPEG with no tag is as stored,
/// and the 20,000 by 20,000 PNG header (a picture whose decode is refused) answers at once.
#[tokio::test]
async fn the_oriented_width_and_height_come_from_the_header() {
    bounded("fingerprint_dimensions", async {
        let store = Store::new(&[]);
        let cases = [
            ("jpeg_exif_orientation_6.jpg", (15, 23)),
            ("jpeg_exif_orientation_3.jpg", (23, 15)),
            ("jpeg_exif_orientation_8.jpg", (15, 23)),
            ("png_exif_orientation_3.png", (23, 15)),
            ("png_exif_orientation_6.png", (15, 23)),
            ("tiff_exif_orientation_6.tif", (15, 23)),
            ("webp_exif_orientation_6.webp", (15, 23)),
            (SMALL, (23, 15)),
            ("huge_png_header.png", (20_000, 20_000)),
        ];
        let keys: Vec<String> = cases
            .iter()
            .map(|(name, _)| store.landing(&format!("{name}.u.0"), &host_image(name)))
            .collect();
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call_with_size(&internal, &keys).await);
        for ((entry, (name, (width, height))), key) in got.iter().zip(cases).zip(&keys) {
            assert_eq!(entry["key"], key.as_str(), "{name}: {entry}");
            assert_eq!(
                (&entry["width"], &entry["height"]),
                (&json!(width), &json!(height)),
                "{name}: {entry}"
            );
        }
    })
    .await;
}

/// A file whose header ExifTool cannot read has no size to answer: the item is `not_readable`
/// and the call still answers the files around it.
#[tokio::test]
async fn a_file_with_no_readable_header_is_not_readable() {
    bounded("fingerprint_unreadable", async {
        let store = Store::new(&[]);
        let keys = [
            store.landing("soi.u.0", &host_image("damaged_soi_only.jpg")),
            store.landing("text.u.1", &host_image("damaged_text.bin")),
            store.landing("empty.u.2", b""),
            store.landing("small.u.3", &host_image(SMALL)),
        ];
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call_with_size(&internal, &keys).await);
        for entry in &got[..3] {
            assert_eq!(kind(entry), "not_readable", "{entry}");
            assert!(entry.get("sha256").is_none(), "{entry}");
        }
        assert_eq!(got[3]["width"], 23);
    })
    .await;
}

/// The size is read only when the body asks: without `dimensions` no header is read, so a file
/// whose header gives no size still has its hashes, and no answer carries a width or a height.
#[tokio::test]
async fn without_the_size_flag_no_header_is_read_and_no_size_is_answered() {
    bounded("fingerprint_no_size", async {
        let store = Store::new(&[]);
        let keys = [
            store.landing("text.u.0", &host_image("damaged_text.bin")),
            store.landing("small.u.1", &host_image(SMALL)),
        ];
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        for entry in &got {
            assert!(entry["sha256"].is_string(), "{entry}");
            assert!(
                entry.get("width").is_none() && entry.get("height").is_none(),
                "{entry}"
            );
        }
    })
    .await;
}

/// A call of 512 keys on a pool of one process, with more items in flight than the pool admits
/// (`OP_PHOTO_PATH_BLOCKING` 32 against 1 process and 4 waiting): the call queues for the pool
/// and no item is answered `busy`. `extra` are more settings of the front.
async fn a_512_key_call_on_a_one_process_pool(path: &str, with_size: bool, extra: &[(&str, &str)]) {
    let mut settings = vec![
        ("OP_EXIFTOOL_POOL_SIZE", "1"),
        ("OP_PHOTO_PATH_BLOCKING", "32"),
    ];
    settings.extend_from_slice(extra);
    let store = Store::new(&settings);
    let key = store.landing("small.u.0", &host_image(SMALL));
    let keys = vec![key; 512];
    let (_public, internal) = start_both(store.settings.clone()).await;
    let answer = if with_size {
        call_with_size(&internal, &keys).await
    } else {
        call(&internal, path, &keys).await
    };
    let got = results(&answer);
    assert_eq!(got.len(), 512);
    let refused: Vec<&Value> = got.iter().filter(|e| e.get("error").is_some()).collect();
    assert!(
        refused.is_empty(),
        "{} items failed: {:?}",
        refused.len(),
        refused.first()
    );
}

#[tokio::test]
async fn a_full_fingerprint_call_with_sizes_queues_for_a_small_pool() {
    bounded("fingerprint_512_one_process", async {
        a_512_key_call_on_a_one_process_pool(CALL, true, &[]).await;
    })
    .await;
}

/// The fake ExifTool reads here: 512 real capture reads one after another take seconds of processor time, which on a
/// loaded host passed the request's 20 s, and this test is about the queue (real capture reads: `photo_capture.rs`).
#[tokio::test]
async fn a_full_capture_call_queues_for_a_small_pool() {
    bounded("capture_512_one_process", async {
        let fake = fake_exiftool();
        a_512_key_call_on_a_one_process_pool(
            "/internal/photo-path/v1/capture",
            false,
            &[("OP_EXIFTOOL_BIN", &fake)],
        )
        .await;
    })
    .await;
}
