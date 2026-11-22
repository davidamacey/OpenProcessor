//! `POST /internal/photo-path/v1/capture`: the document of real files read by the real ExifTool,
//! held to `contracts/json/capture_cases.json`, and the outage answers through the fake ExifTool
//! of `op_media` (`tests/fixtures/fake_exiftool.sh`; the suffix of a file name picks its
//! behaviour).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use object_store::memory::InMemory;
use op_api::photo_path;
use op_api::state::AppState;
use op_storage::durable::{Backend, Durable};
use serde_json::Value;

use crate::photo_fingerprint::{ABC, ABC_SHA256, Store, call, results};
use crate::support::{bounded, start_both, start_front_with};

const CALL: &str = "/internal/photo-path/v1/capture";
const HOST_IMAGES: &str = "native/frame_engine/tests/golden/host";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fake_exiftool() -> String {
    repo_root()
        .join("native/op_media/tests/fixtures/fake_exiftool.sh")
        .display()
        .to_string()
}

/// The stored document Python gave `parse_capture` for the recorded ExifTool output of a
/// committed image, and the image's bytes.
fn recorded(name: &str) -> (Value, Vec<u8>) {
    let cases: Value = serde_json::from_str(
        &fs::read_to_string(repo_root().join("contracts/json/capture_cases.json")).unwrap(),
    )
    .unwrap();
    let wanted = format!("recorded:{HOST_IMAGES}/{name}");
    let case = cases["parse"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == wanted.as_str())
        .unwrap_or_else(|| panic!("no case {wanted}"));
    let bytes = fs::read(repo_root().join(HOST_IMAGES).join(name)).unwrap();
    (case["expected"].clone(), bytes)
}

fn kind(entry: &Value) -> &str {
    entry["error"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{entry}"))
}

#[tokio::test]
async fn a_file_answers_the_document_python_stores_under_every_key_form() {
    bounded("capture_documents", async {
        let store = Store::new(&[]);
        let (oriented, jpeg) = recorded("jpeg_exif_orientation_6.jpg");
        let (png, png_bytes) = recorded("png_exif_orientation_3.png");
        let (damaged, damaged_bytes) = recorded("damaged_soi_only.jpg");
        assert_eq!(oriented["exif_status"], "ok");
        assert_eq!(damaged["exif_status"], "malformed");
        let keys = [
            store.landing("o6.u.0", &jpeg),
            store.source("a/o6.jpg", &jpeg),
            store.original(ABC_SHA256, &jpeg),
            store.landing("png.u.1", &png_bytes),
            store.landing("damaged.u.2", &damaged_bytes),
        ];
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        let expected = [&oriented, &oriented, &oriented, &png, &damaged];
        for ((entry, key), want) in got.iter().zip(&keys).zip(expected) {
            assert_eq!(entry["key"], key.as_str(), "{entry}");
            assert_eq!(&entry["capture"], want, "{key}");
        }
    })
    .await;
}

#[tokio::test]
async fn order_is_kept_and_bad_keys_and_missing_files_are_error_values() {
    bounded("capture_order_and_errors", async {
        let fake = fake_exiftool();
        let store = Store::new(&[("OP_EXIFTOOL_BIN", &fake)]);
        let keys = [
            store.landing("a.jpg", ABC),
            "projects/12/derived/crops/ab/cd_0.jpg".to_owned(),
            store.landing("b.jpg", ABC),
            "landing/12/missing.jpg".to_owned(),
            "landing/12/../x".to_owned(),
            store.source("c.jpg", ABC),
        ];
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        assert_eq!(got.len(), keys.len());
        for (entry, key) in got.iter().zip(&keys) {
            assert_eq!(entry["key"], key.as_str(), "{entry}");
        }
        for i in [0, 2, 5] {
            assert_eq!(got[i]["capture"]["exif_status"], "absent", "{}", got[i]);
            assert_eq!(got[i]["capture"]["parser"], "capture@2");
        }
        assert_eq!(kind(&got[1]), "bad_key");
        assert_eq!(kind(&got[3]), "not_found");
        assert_eq!(kind(&got[4]), "bad_key");
    })
    .await;
}

#[tokio::test]
async fn an_outage_is_a_failed_item_and_a_neighbour_still_gets_its_document() {
    bounded("capture_outage", async {
        let fake = fake_exiftool();
        let store = Store::new(&[("OP_EXIFTOOL_BIN", &fake), ("OP_EXIFTOOL_POOL_SIZE", "1")]);
        let keys = [store.landing("x.die", ABC), store.landing("fine.jpg", ABC)];
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        assert_eq!(kind(&got[0]), "failed", "{}", got[0]);
        assert_eq!(got[0]["error"]["detail"], "unavailable");
        assert_eq!(got[1]["capture"]["exif_status"], "absent");
    })
    .await;
}

#[tokio::test]
async fn a_pool_that_cannot_take_a_second_callers_read_is_a_failed_item_with_the_detail_busy() {
    bounded("capture_busy", async {
        let fake = fake_exiftool();
        let store = Store::new(&[
            ("OP_EXIFTOOL_BIN", &fake),
            ("OP_EXIFTOOL_POOL_SIZE", "1"),
            ("OP_EXIFTOOL_MAX_WAITING", "0"),
            ("OP_PHOTO_PATH_BLOCKING", "8"),
        ]);
        let keys: Vec<String> = (0..4)
            .map(|i| store.landing(&format!("{i}.slow"), ABC))
            .collect();
        let (_public, internal) = start_both(store.settings.clone()).await;
        // one call never refuses itself (its reads take turns); the back pressure is between callers
        let (first, second) = tokio::join!(
            call(&internal, CALL, &keys[..2]),
            call(&internal, CALL, &keys[2..])
        );
        let got: Vec<Value> = [first, second].iter().flat_map(results).collect();
        let busy = got
            .iter()
            .filter(|e| e["error"]["kind"] == "failed" && e["error"]["detail"] == "busy")
            .count();
        let served = got.iter().filter(|e| e["capture"].is_object()).count();
        assert!(busy >= 1, "no read was refused for load: {got:?}");
        assert!(served >= 1, "no read was served: {got:?}");
        assert_eq!(busy + served, keys.len(), "{got:?}");
    })
    .await;
}

#[tokio::test]
async fn a_store_with_no_local_directory_cannot_read_an_original() {
    bounded("capture_no_local_store", async {
        let store = Store::new(&[]);
        let mut state = AppState::new(&store.settings).await.unwrap();
        state.durable = Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true);
        let front =
            start_front_with(store.settings.clone(), Some(photo_path::router(&state))).await;
        let key = format!("projects/12/originals/ba/{ABC_SHA256}");
        let got = results(&call(&front, CALL, &[key]).await);
        assert_eq!(kind(&got[0]), "not_readable");
        let detail = got[0]["error"]["detail"].as_str().unwrap();
        assert!(detail.contains("OP_STORAGE_URL"), "{detail}");
    })
    .await;
}

/// An XMP sidecar as Lightroom writes one: ISO 8601 date with a zone, a title, a make.
const SIDECAR: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:tiff="http://ns.adobe.com/tiff/1.0/" xmlns:exif="http://ns.adobe.com/exif/1.0/"><dc:title><rdf:Alt><rdf:li xml:lang="x-default">Sidecar title</rdf:li></rdf:Alt></dc:title><tiff:Make>Side Maker</tiff:Make><exif:DateTimeOriginal>2024-06-01T09:30:00+02:00</exif:DateTimeOriginal></rdf:Description></rdf:RDF></x:xmpmeta>
"#;

#[tokio::test]
async fn a_source_photo_takes_its_sidecar_and_an_uploaded_one_never_looks_for_one() {
    bounded("capture_sidecar", async {
        let store = Store::new(&[]);
        let (plain, jpeg) = recorded("jpeg_exif_orientation_6.jpg");
        let keys = [
            store.source("lr/o6.jpg", &jpeg),
            store.source("dt/o6.jpg", &jpeg),
            store.source("none/o6.jpg", &jpeg),
            store.landing("up.jpg", &jpeg),
        ];
        store.source("lr/o6.xmp", SIDECAR.as_bytes());
        store.source("dt/o6.jpg.xmp", SIDECAR.as_bytes());
        store.landing("up.xmp", SIDECAR.as_bytes());
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &keys).await);
        for i in [0, 1] {
            let doc = &got[i]["capture"];
            assert_eq!(doc["title"], "Sidecar title", "{}", got[i]);
            assert_eq!(doc["camera_make"], "Side Maker");
            assert_eq!(doc["time_source"], "sidecar");
            assert_eq!(doc["offset_source"], "exif_offset");
            assert_eq!(doc["taken_local"], "2024-06-01T09:30:00");
            assert_eq!(doc["taken_utc"], "2024-06-01T07:30:00");
            assert_eq!(doc["offset_minutes"], 120);
            assert_eq!(
                doc["orientation"], plain["orientation"],
                "kept from the file"
            );
        }
        assert_eq!(
            got[2]["capture"], plain,
            "no sidecar: the file's own document"
        );
        assert_eq!(got[3]["capture"], plain, "an upload has no sidecar lookup");
    })
    .await;
}
