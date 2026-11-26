//! `POST /internal/photo-path/v1/sidecar` over a store that is a bucket: the XMP goes through
//! `Derived::put` into the bucket, never into the local store folder, and the handler's scratch
//! folder does not keep it.

use std::fs;
use std::sync::Arc;

use axum::body::Body;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use op_api::photo_path;
use op_api::state::AppState;
use op_storage::derived::Derived;
use op_storage::durable::{Backend, Durable};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::land_store::Bucket;
use crate::photo_fingerprint::{Store, results};
use crate::support::{Answer, Front, bounded, request, send, start_front_with};

const CALL: &str = "/internal/photo-path/v1/sidecar";
const DESTINATION: &str = "projects/12/derived/sidecars/source_root/trip/a.jpg.xmp";

async fn post(front: &Front, body: Value) -> Answer {
    send(
        request(front, "POST", CALL)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

/// Every file of an `op-sidecar-*` scratch folder of the host's temporary folder that holds `text`.
fn scratch_files_holding(text: &str) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for dir in fs::read_dir(std::env::temp_dir()).unwrap().flatten() {
        if !dir.file_name().to_string_lossy().starts_with("op-sidecar-") {
            continue;
        }
        let Ok(files) = fs::read_dir(dir.path()) else {
            continue;
        };
        for file in files.flatten() {
            if fs::read(file.path())
                .is_ok_and(|bytes| String::from_utf8_lossy(&bytes).contains(text))
            {
                found.push(file.path());
            }
        }
    }
    found
}

#[tokio::test]
async fn a_sidecar_is_put_in_the_bucket_and_no_scratch_file_keeps_it() {
    bounded("sidecar_on_a_bucket", async {
        let store = Store::new(&[]);
        let photo = store.source("trip/a.jpg", b"never read");
        let bucket = Bucket::new();
        let mut state = AppState::new(&store.settings).await.unwrap();
        state.durable = Durable::from_store_named(
            bucket.store(),
            Backend::Streamed,
            true,
            Some("photos".to_owned()),
        );
        state.derived = Arc::new(Derived::new(state.durable.clone(), None));
        let front =
            start_front_with(store.settings.clone(), Some(photo_path::router(&state))).await;

        let title = format!("bk2b-{}", Uuid::new_v4());
        let body = json!({"project_key": 12, "items": [{
            "key": photo, "destination": DESTINATION, "tags": {"XMP-dc:Title": title},
        }]});
        let got = results(&post(&front, body).await);
        assert!(got[0].get("error").is_none(), "{}", got[0]);

        let object = bucket
            .inner
            .get(&ObjectPath::from(DESTINATION))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(got[0]["size"], object.len());
        assert!(String::from_utf8_lossy(&object).contains(&title));

        let local_store = store.settings.roots.landing.parent().unwrap();
        assert!(
            !local_store.join("projects").exists(),
            "the sidecar must not reach the local store folder"
        );
        assert_eq!(
            scratch_files_holding(&title),
            Vec::<std::path::PathBuf>::new()
        );
    })
    .await;
}
