//! The two listeners of the front: the public one refuses `/internal/`, the internal one is the
//! photo-path router, and a front that cannot keep an upload by link does not start.

use http::StatusCode;
use std::sync::atomic::Ordering;

use crate::support::{
    bounded, get_path, settings, shared_folders, start_both, start_front, start_stub,
};

#[tokio::test]
async fn the_public_listener_answers_404_for_internal_paths_and_forwards_nothing() {
    bounded("public_refuses_internal", async {
        let (stub, control) = start_stub().await;
        let front = start_front(stub, &[]).await;
        for path in [
            "/internal/photo-path/v1/x",
            "/internal/ingest/v1/uploaded",
            "/%69nternal/photo-path/v1/x",
            "/internal%2Fingest/v1/uploaded",
        ] {
            let answer = get_path(&front, path).await;
            assert_eq!(answer.status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(
                answer.json(),
                serde_json::json!({"detail": "Not Found"}),
                "{path}"
            );
        }
        assert_eq!(
            control.requests.load(Ordering::SeqCst),
            0,
            "the stub saw a request"
        );
        get_path(&front, "/internals/x").await;
        assert_eq!(control.requests.load(Ordering::SeqCst), 1);
        front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn the_internal_listener_answers_and_a_call_no_lane_has_added_is_404_not_forwarded() {
    bounded("internal_listener", async {
        let (stub, control) = start_stub().await;
        let (public, internal) = start_both(settings(stub, &[])).await;
        let answer = get_path(&internal, "/internal/photo-path/v1/no_such_call").await;
        assert_eq!(answer.status, StatusCode::NOT_FOUND);
        assert_eq!(control.requests.load(Ordering::SeqCst), 0);
        assert_eq!(get_path(&public, "/live").await.status, StatusCode::OK);
        public.stop().await;
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_local_store_with_the_landing_root_elsewhere_does_not_start_and_names_both_settings() {
    bounded("landing_elsewhere", async {
        let (stub, _control) = start_stub().await;
        let (store, _) = shared_folders();
        let elsewhere = store.with_file_name("landing_elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        let settings = settings(stub, &[("OP_LANDING_ROOT", elsewhere.to_str().unwrap())]);
        let Err(error) = op_api::build(&settings).await else {
            panic!("the front started with a copying landing folder");
        };
        let text = error.to_string();
        assert!(
            text.contains("OP_STORAGE_URL") && text.contains("OP_LANDING_ROOT"),
            "{text}"
        );
    })
    .await;
}

#[tokio::test]
async fn a_missing_exiftool_stops_the_start_and_the_stop_work_runs() {
    bounded("exiftool_and_stop", async {
        let (stub, _control) = start_stub().await;
        let missing = settings(stub, &[("OP_EXIFTOOL_BIN", "/nonexistent/exiftool")]);
        let Err(error) = op_api::build(&missing).await else {
            panic!("the front started without ExifTool");
        };
        assert!(error.to_string().contains("exiftool"), "{error}");

        let built = op_api::build(&settings(stub, &[])).await.unwrap();
        for work in built.on_stop {
            work.await;
        }
    })
    .await;
}
