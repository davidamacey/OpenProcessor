//! The front's maintenance layer against the same case tables the Python side runs
//! (`tests/backup/maintenance_cases.json`, read by `tests/backup/test_maintenance.py`).
//!
//! Nothing here sleeps: the layer's clock is one the test moves.

// `cfg(test)` is what lets clippy's `allow-unwrap-in-tests` cover the helpers as well as the tests.
#[cfg(test)]
mod suite {
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use axum::Router;
    use axum::body::Body;
    use http::{Method, Request, StatusCode};
    use http_body_util::BodyExt;
    use op_api::middleware::maintenance::{Gate, Level, MaintenanceSettings, Policy};
    use serde_json::{Value, json};
    use tempfile::TempDir;
    use tower::ServiceExt;

    const CASES: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/backup/maintenance_cases.json"
    ));

    fn cases() -> Value {
        serde_json::from_str(CASES).unwrap()
    }

    fn settings(file: &Path) -> MaintenanceSettings {
        MaintenanceSettings {
            file: file.to_path_buf(),
            policy: Policy::embedded().unwrap(),
        }
    }

    /// A clock the test moves: the start and a number of milliseconds added to it.
    fn clock() -> (Arc<dyn Fn() -> Instant + Send + Sync>, Arc<AtomicU64>) {
        let start = Instant::now();
        let added = Arc::new(AtomicU64::new(0));
        let reading = Arc::clone(&added);
        (
            Arc::new(move || start + Duration::from_millis(reading.load(Ordering::SeqCst))),
            added,
        )
    }

    fn served() -> Router {
        Router::new().fallback(|| async { "served" })
    }

    fn layered(gate: &Arc<Gate>) -> Router {
        op_api::middleware::maintenance::apply(served(), gate)
    }

    fn write_state(file: &Path, level: &str) {
        fs::write(file, json!({"state": {"level": level}}).to_string()).unwrap();
    }

    fn folder_with_state(level: Option<&str>) -> (TempDir, std::path::PathBuf) {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("state.json");
        if let Some(level) = level {
            write_state(&file, level);
        }
        (dir, file)
    }

    async fn answer(
        router: &Router,
        method: &str,
        path: &str,
        preflight: bool,
    ) -> (StatusCode, Value) {
        let mut request = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).unwrap())
            .uri(path);
        if preflight {
            request = request
                .header("origin", "http://localhost:5184")
                .header("access-control-request-method", "POST");
        }
        let response = router
            .clone()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, body)
    }

    #[test]
    fn the_embedded_contract_is_what_this_module_reads() {
        let policy = Policy::embedded().unwrap();
        assert!(!policy.refuses(Level::Off, &Method::POST, "/anything", false));
    }

    #[tokio::test]
    async fn every_request_case_is_served_or_refused_as_the_table_says() {
        let table = cases();
        for level in ["off", "read_only", "offline"] {
            let (_dir, file) = folder_with_state((level != "off").then_some(level));
            let router = layered(&Gate::new(&settings(&file)));
            for case in table["requests"].as_array().unwrap() {
                if case["level"] != level {
                    continue;
                }
                let (method, path) = (
                    case["method"].as_str().unwrap(),
                    case["path"].as_str().unwrap(),
                );
                let preflight = case
                    .get("preflight")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let (status, _) = answer(&router, method, path, preflight).await;
                let want = if case["refused"].as_bool().unwrap() {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::OK
                };
                assert_eq!(
                    status, want,
                    "{level} {method} {path} preflight={preflight}"
                );
            }
        }
    }

    #[tokio::test]
    async fn the_policy_decides_the_same_cases_without_a_request() {
        let policy = Policy::embedded().unwrap();
        for case in cases()["requests"].as_array().unwrap() {
            let level = match case["level"].as_str().unwrap() {
                "off" => Level::Off,
                "read_only" => Level::ReadOnly,
                _ => Level::Offline,
            };
            let method = Method::from_bytes(case["method"].as_str().unwrap().as_bytes()).unwrap();
            let preflight = case
                .get("preflight")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            assert_eq!(
                policy.refuses(level, &method, case["path"].as_str().unwrap(), preflight),
                case["refused"].as_bool().unwrap(),
                "{case}"
            );
        }
    }

    #[tokio::test]
    async fn the_503_carries_the_message_the_code_the_state_and_retry_after() {
        let (_dir, file) = folder_with_state(None);
        let state = json!({
            "level": "read_only", "reason": "restore", "run_id": "run-1", "step": 2,
            "steps_total": 11, "label": "Restoring your library", "message": "Wait a moment.",
            "since": "2026-11-30T03:12:00Z"
        });
        fs::write(&file, json!({"state": state}).to_string()).unwrap();
        let router = layered(&Gate::new(&settings(&file)));
        let response = router
            .clone()
            .oneshot(
                Request::post("/curation/projects/p/photos")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()["retry-after"], "5");
        assert_eq!(response.headers()["content-type"], "application/json");
        let body: Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(body["detail"], "Wait a moment.");
        assert_eq!(body["error"], "maintenance");
        assert_eq!(body["maintenance"], state);
    }

    #[tokio::test]
    async fn every_file_case_is_read_as_the_table_says() {
        for case in cases()["files"].as_array().unwrap() {
            let (_dir, file) = folder_with_state(None);
            fs::write(&file, case["content"].as_str().unwrap()).unwrap();
            let gate = Gate::new(&settings(&file));
            let verdict = gate.verdict().await;
            let name = case["name"].as_str().unwrap();
            assert_eq!(
                verdict.unreadable,
                case["unreadable"].as_bool().unwrap(),
                "{name}"
            );
            let level = serde_json::to_value(verdict.state.level).unwrap();
            assert_eq!(level, case["level"], "{name}");
            if verdict.unreadable {
                assert_eq!(
                    verdict.state.reason.as_deref(),
                    Some("maintenance_unreadable"),
                    "{name}"
                );
                assert!(
                    !verdict.state.message.is_empty(),
                    "{name}: the unreadable state has words"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_missing_file_in_a_present_folder_is_off_and_a_missing_folder_is_offline() {
        let (dir, file) = folder_with_state(None);
        let absent = Gate::new(&settings(&file)).verdict().await;
        assert_eq!(absent.state.level, Level::Off);
        assert!(!absent.unreadable);

        let broken = Gate::new(&settings(&dir.path().join("no-such-folder/state.json")))
            .verdict()
            .await;
        assert_eq!(broken.state.level, Level::Offline);
        assert!(broken.unreadable);
    }

    #[tokio::test]
    async fn a_file_that_is_a_folder_is_offline() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("state.json");
        fs::create_dir(&file).unwrap();
        let verdict = Gate::new(&settings(&file)).verdict().await;
        assert!(verdict.unreadable);
        assert_eq!(verdict.state.level, Level::Offline);
    }

    #[tokio::test]
    async fn a_changed_file_is_seen_within_a_second_and_a_little_and_not_before() {
        let (_dir, file) = folder_with_state(Some("read_only"));
        let (clock, moved) = clock();
        let gate = Gate::with_clock(&settings(&file), clock);
        assert_eq!(gate.verdict().await.state.level, Level::ReadOnly);

        let replacement = file.with_extension("next");
        write_state(&replacement, "offline");
        fs::rename(&replacement, &file).unwrap();

        moved.store(500, Ordering::SeqCst);
        assert_eq!(
            gate.verdict().await.state.level,
            Level::ReadOnly,
            "inside the second"
        );
        moved.store(1_100, Ordering::SeqCst);
        assert_eq!(
            gate.verdict().await.state.level,
            Level::Offline,
            "after 1.1 s"
        );
    }

    #[tokio::test]
    async fn an_unchanged_file_is_not_read_again() {
        let (_dir, file) = folder_with_state(None);
        fs::write(&file, r#"{"state":{"level":"read_only"}}"#).unwrap();
        let before = fs::metadata(&file).unwrap().modified().unwrap();
        let original_len = fs::metadata(&file).unwrap().len();
        let (clock, moved) = clock();
        let gate = Gate::with_clock(&settings(&file), clock);
        assert_eq!(gate.verdict().await.state.level, Level::ReadOnly);

        // Same size, same inode, same modification time: only a read would show the new content.
        fs::write(&file, r#"{"state":{"level":"offline"  }}"#).unwrap();
        fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(before)
            .unwrap();
        assert_eq!(fs::metadata(&file).unwrap().len(), original_len);
        moved.store(5_000, Ordering::SeqCst);
        assert_eq!(
            gate.verdict().await.state.level,
            Level::ReadOnly,
            "not read again"
        );

        let later = before + Duration::from_secs(3);
        fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(later)
            .unwrap();
        moved.store(10_000, Ordering::SeqCst);
        assert_eq!(
            gate.verdict().await.state.level,
            Level::Offline,
            "read when the time moved"
        );
    }

    #[tokio::test]
    async fn a_file_that_goes_bad_closes_the_front_and_a_good_one_opens_it_again() {
        let (_dir, file) = folder_with_state(None);
        let (clock, moved) = clock();
        let gate = Gate::with_clock(&settings(&file), clock);
        let router = layered(&gate);
        assert_eq!(answer(&router, "POST", "/x", false).await.0, StatusCode::OK);

        fs::write(&file, "{\"state\": ").unwrap();
        moved.store(1_100, Ordering::SeqCst);
        let (status, body) = answer(&router, "GET", "/curation/projects/p/photos", false).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["maintenance"]["reason"], "maintenance_unreadable");

        fs::remove_file(&file).unwrap();
        moved.store(2_200, Ordering::SeqCst);
        assert_eq!(answer(&router, "POST", "/x", false).await.0, StatusCode::OK);
    }
}
