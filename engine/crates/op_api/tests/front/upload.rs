//! The upload route served by the front: the form streams to the landing folder, Python is told
//! once, and its answer is relayed. A fake Python (`fake_python`) answers the two calls; every
//! test uses its own project number so the shared landing folder holds nothing of another test.

use std::io::Cursor;
use std::path::PathBuf;
use std::time::Duration;

use axum::body::Body;
use http::StatusCode;
use op_api::upload::PyCallSettings;
use op_config::Env;
use op_ingest::upload::ERROR_KIND_UNSUPPORTED_TYPE;
use op_media::imohash::hash_reader;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

use crate::fake_python::{
    self, BOUNDARY, Mode, Part, REFUSED_SLUGS, multipart, not_found_body, ok_answer, refusal_body,
};
use crate::support::{
    Answer, Front, bounded, get_internal, refusing_address, request, send, shared_folders,
    start_front, start_front_with,
};

const ABC: &[u8] = b"abc";
const ABC_SHA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
const LONG: &[u8] = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
const LONG_SHA: &str = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";

fn landing_dir(project_key: i64) -> PathBuf {
    shared_folders()
        .0
        .join("landing")
        .join(project_key.to_string())
}

/// Files under the project's landing folder (none when the folder was never made).
fn landing_files(project_key: i64) -> usize {
    std::fs::read_dir(landing_dir(project_key)).map_or(0, Iterator::count)
}

fn imohash(data: &[u8]) -> String {
    hash_reader(&mut Cursor::new(data)).unwrap().to_hex()
}

async fn post_form(front: &Front, slug: &str, body: Vec<u8>) -> Answer {
    send(
        request(
            front,
            "POST",
            &format!("/curation/projects/{slug}/ingest/upload"),
        )
        .header(
            "content-type",
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(body))
        .unwrap(),
    )
    .await
}

fn two_photos_in_both_orders() -> [(Vec<u8>, i64); 2] {
    let paths = r#"["IMG_1.jpg","IMG_2.png"]"#;
    let tail = [Part::Text("source", "web"), Part::Text("run_id", "r1")];
    let paths_first = multipart(&[
        Part::Text("image_paths", paths),
        Part::File("IMG_1.jpg", ABC),
        Part::File("IMG_2.png", LONG),
        tail[0],
        tail[1],
    ]);
    let paths_last = multipart(&[
        Part::File("IMG_1.jpg", ABC),
        Part::File("IMG_2.png", LONG),
        Part::Text("image_paths", paths),
        tail[0],
        tail[1],
    ]);
    [(paths_first, 101), (paths_last, 102)]
}

#[tokio::test]
async fn two_photos_reach_python_in_index_order_with_their_hashes_and_its_answer_is_relayed() {
    bounded("two_photos_reach_python_in_index_order", async {
        for (body, key) in two_photos_in_both_orders() {
            let (python, control) = fake_python::start(Mode::Ok).await;
            let front = start_front(python, &[]).await;
            let answer = post_form(&front, &format!("p{key}"), body).await;
            assert_eq!(
                answer.status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&answer.body)
            );
            let calls = control.uploaded.lock().unwrap().clone();
            assert_eq!(calls.len(), 1, "one call per request");
            let call = &calls[0];
            assert_eq!(call["project_key"], key);
            assert_eq!(call["source"], "web");
            assert_eq!(call["run_id"], "r1");
            let photos = call["photos"].as_array().unwrap();
            assert_eq!(photos.len(), 2);
            for (i, (name, ext, data, sha)) in [
                ("IMG_1.jpg", ".jpg", ABC, ABC_SHA),
                ("IMG_2.png", ".png", LONG, LONG_SHA),
            ]
            .into_iter()
            .enumerate()
            {
                let p = &photos[i];
                assert_eq!(p["index"], i);
                assert_eq!(p["identifier"], name);
                assert_eq!(p["extension"], ext);
                assert_eq!(p["size"], data.len());
                assert_eq!(p["sha256"], sha);
                assert_eq!(p["imohash"], imohash(data));
                let landing_key = p["key"].as_str().unwrap();
                assert!(
                    landing_key.starts_with(&format!("landing/{key}/{sha}."))
                        && landing_key.ends_with(&format!(".{i}")),
                    "{landing_key}"
                );
            }
            let expected = ok_answer(&calls[0]);
            let body = answer.json();
            let fields = [
                "status",
                "image_id",
                "image_path",
                "imohash",
                "source_identifier",
            ];
            for (got, want) in body["results"]
                .as_array()
                .unwrap()
                .iter()
                .zip(expected["results"].as_array().unwrap())
            {
                for field in fields {
                    assert_eq!(got[field], want[field], "{field}");
                }
            }
            assert_eq!(body["results"].as_array().unwrap().len(), 2);
            assert_eq!(body["status"], "success");
            assert_eq!(body["summary"]["successful"], 2);
            assert_eq!(landing_files(key), 0, "the landing files are removed");
            let metrics = metrics(&front).await;
            assert!(
                metrics.contains("uploads_total{outcome=\"ok\"} 1"),
                "{metrics}"
            );
            assert!(
                metrics.contains("upload_uploaded_call_seconds_count 1"),
                "{metrics}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn a_503_from_python_is_relayed_with_retry_after_and_nothing_stays_landed() {
    bounded("a_503_from_python_is_relayed", async {
        let (python, control) = fake_python::start(Mode::Unavailable).await;
        let front = start_front(python, &[]).await;
        let body = multipart(&[Part::File("a.jpg", ABC)]);
        let answer = post_form(&front, "p103", body).await;
        assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            answer.headers.contains_key("retry-after"),
            "{:?}",
            answer.headers
        );
        let json = answer.json();
        assert_eq!(json["detail"], "the engine is down");
        assert_eq!(json["code"], "engine_unavailable");
        assert_eq!(control.uploaded.lock().unwrap().len(), 1);
        assert_eq!(landing_files(103), 0);
        let metrics = metrics(&front).await;
        assert!(
            metrics.contains("uploads_total{outcome=\"unavailable\"} 1"),
            "{metrics}"
        );
    })
    .await;
}

#[tokio::test]
async fn a_500_from_python_is_a_500_and_nothing_stays_landed() {
    bounded("a_500_from_python_is_a_500", async {
        let (python, _control) = fake_python::start(Mode::Error).await;
        let front = start_front(python, &[]).await;
        let answer = post_form(&front, "p104", multipart(&[Part::File("a.jpg", ABC)])).await;
        assert_eq!(answer.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!answer.headers.contains_key("retry-after"));
        assert_eq!(landing_files(104), 0);
    })
    .await;
}

async fn metrics(front: &Front) -> String {
    String::from_utf8(get_internal(front, "/metrics/front").await.body.to_vec()).unwrap()
}

async fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(20), async {
        while !done() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("waited 20 s for {what}"));
}

#[tokio::test]
async fn a_client_that_disconnects_after_the_first_photo_aborts_and_nothing_is_told_to_python() {
    bounded("a_client_that_disconnects_after_the_first_photo", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let first = [
            Part::Text("image_paths", r#"["a.jpg","b.jpg"]"#),
            Part::File("a.jpg", ABC),
        ];
        let mut sent = Vec::new();
        for part in &first {
            sent.extend_from_slice(fake_python::part_head(part).as_bytes());
            match part {
                Part::Text(_, v) => sent.extend_from_slice(v.as_bytes()),
                Part::File(_, d) | Part::FileIn(_, _, d) => sent.extend_from_slice(d),
            }
            sent.extend_from_slice(b"\r\n");
        }
        sent.extend_from_slice(fake_python::part_head(&Part::File("b.jpg", b"")).as_bytes());
        sent.extend_from_slice(b"half a photo");
        let head = format!(
            "POST /curation/projects/p105/ingest/upload HTTP/1.1\r\nHost: front\r\n\
             Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n\
             Content-Length: {}\r\n\r\n",
            sent.len() + 100_000
        );
        let mut stream = TcpStream::connect(front.addr).await.unwrap();
        stream.write_all(head.as_bytes()).await.unwrap();
        stream.write_all(&sent).await.unwrap();
        wait_until("the first photo to land", || landing_files(105) >= 1).await;
        drop(stream);
        wait_until("the landing files to go", || landing_files(105) == 0).await;
        let counted = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let text = metrics(&front).await;
                if text.contains("uploads_total{outcome=\"aborted\"} 1") {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert!(counted.is_ok(), "the abort was not counted in 20 s");
        assert!(
            control.uploaded.lock().unwrap().is_empty(),
            "no `uploaded` call"
        );
        assert_eq!(landing_files(105), 0);
    })
    .await;
}

#[tokio::test]
async fn an_unknown_project_gets_pythons_404_and_nothing_lands() {
    bounded("an_unknown_project_gets_pythons_404", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let before = landing_files(0);
        let answer = post_form(&front, "missing", multipart(&[Part::File("a.jpg", ABC)])).await;
        assert_eq!(answer.status, StatusCode::NOT_FOUND);
        assert_eq!(answer.json(), not_found_body());
        assert_eq!(answer.headers["content-type"], "application/json");
        assert!(control.uploaded.lock().unwrap().is_empty());
        assert_eq!(landing_files(0), before);
    })
    .await;
}

#[tokio::test]
async fn python_refusals_of_the_project_other_than_404_are_relayed_with_their_status_and_body() {
    bounded("python_refusals_of_the_project", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        for (slug, status) in REFUSED_SLUGS {
            let answer = post_form(&front, slug, multipart(&[Part::File("a.jpg", ABC)])).await;
            if status.is_server_error() {
                // A 5xx other than 503 is Python's failure, not a refusal the client can act on.
                assert_eq!(answer.status, StatusCode::INTERNAL_SERVER_ERROR, "{slug}");
                assert_ne!(answer.json(), refusal_body(slug), "{slug}");
            } else {
                assert_eq!(answer.status, status, "{slug}");
                assert_eq!(answer.json(), refusal_body(slug), "{slug}");
                assert_eq!(answer.headers["content-type"], "application/json", "{slug}");
            }
            assert!(!answer.headers.contains_key("retry-after"), "{slug}");
        }
        assert!(control.uploaded.lock().unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_4xx_of_the_uploaded_call_is_relayed_with_its_status_and_body_and_nothing_stays_landed() {
    bounded("a_4xx_of_the_uploaded_call", async {
        let (python, control) = fake_python::start(Mode::Refused).await;
        let front = start_front(python, &[]).await;
        let answer = post_form(&front, "p111", multipart(&[Part::File("a.jpg", ABC)])).await;
        assert_eq!(answer.status, StatusCode::CONFLICT);
        assert_eq!(answer.json(), fake_python::uploaded_refusal_body());
        assert_eq!(answer.headers["content-type"], "application/json");
        assert!(!answer.headers.contains_key("retry-after"));
        assert_eq!(control.uploaded.lock().unwrap().len(), 1);
        assert_eq!(landing_files(111), 0);
        let metrics = metrics(&front).await;
        assert!(
            metrics.contains("uploads_total{outcome=\"refused\"} 1"),
            "{metrics}"
        );
    })
    .await;
}

#[tokio::test]
async fn an_uploaded_call_that_times_out_is_a_503_with_retry_after_and_nothing_stays_landed() {
    bounded("an_uploaded_call_that_times_out", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        control.gate.forget_permits(1 << 20);
        let front = start_front(python, &[("OP_UPLOAD_COMMIT_TIMEOUT_S", "1")]).await;
        let answer = post_form(&front, "p110", multipart(&[Part::File("a.jpg", ABC)])).await;
        assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            answer.headers.contains_key("retry-after"),
            "{:?}",
            answer.headers
        );
        assert_eq!(control.uploaded.lock().unwrap().len(), 1);
        assert_eq!(landing_files(110), 0);
        let metrics = metrics(&front).await;
        assert!(
            metrics.contains("uploads_total{outcome=\"unavailable\"} 1"),
            "{metrics}"
        );
    })
    .await;
}

#[tokio::test]
async fn a_python_that_cannot_be_reached_is_a_503_with_retry_after() {
    bounded("a_python_that_cannot_be_reached", async {
        let (_refusing, addr) = refusing_address();
        let front = start_front(addr, &[]).await;
        let answer = post_form(&front, "p106", multipart(&[Part::File("a.jpg", ABC)])).await;
        assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(answer.headers.contains_key("retry-after"));
        assert_eq!(landing_files(106), 0);
    })
    .await;
}

#[tokio::test]
async fn an_unsupported_extension_among_good_photos_is_merged_in_order_with_pythons_results() {
    bounded("an_unsupported_extension_among_good_photos", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let body = multipart(&[
            Part::Text("image_paths", r#"["a.jpg","b.docx","c.png"]"#),
            Part::File("a.jpg", ABC),
            Part::File("b.docx", b"PK\x03\x04"),
            Part::File("c.png", LONG),
        ]);
        let answer = post_form(&front, "p107", body).await;
        assert_eq!(answer.status, StatusCode::OK);
        let json = answer.json();
        let results = json["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0]["status"], "failed");
        assert_eq!(results[0]["error_kind"], ERROR_KIND_UNSUPPORTED_TYPE);
        assert_eq!(results[0]["source_identifier"], "b.docx");
        assert_eq!(results[1]["image_id"], "img0");
        assert_eq!(results[2]["image_id"], "img2");
        assert_eq!(json["status"], "partial");
        assert_eq!(json["summary"]["failed"], 1);
        assert_eq!(json["summary"]["successful"], 2);
        let call = control.uploaded.lock().unwrap()[0].clone();
        let indexes: Vec<&Value> = call["photos"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| &p["index"])
            .collect();
        assert_eq!(indexes, [&json!(0), &json!(2)]);
        assert_eq!(landing_files(107), 0);
    })
    .await;
}

#[tokio::test]
async fn the_settings_default_and_refuse_by_name() {
    let read = |pairs: &[(&str, &str)]| {
        let mut all = vec![("OP_PY_API_URL", "http://api:8000")];
        all.extend_from_slice(pairs);
        PyCallSettings::from_env(&Env::from_pairs(
            all.into_iter().map(|(k, v)| (k.to_owned(), v.to_owned())),
        ))
    };
    let defaults = read(&[]).unwrap();
    assert_eq!(defaults.commit_timeout, Duration::from_secs(600));
    assert_eq!(defaults.connect_timeout, Duration::from_secs(5));
    assert_eq!(
        read(&[("OP_UPLOAD_COMMIT_TIMEOUT_S", "30")])
            .unwrap()
            .commit_timeout,
        Duration::from_secs(30)
    );
    let zero = read(&[("OP_UPLOAD_COMMIT_TIMEOUT_S", "0")])
        .unwrap_err()
        .to_string();
    assert!(zero.contains("OP_UPLOAD_COMMIT_TIMEOUT_S"), "{zero}");
    let word = read(&[("OP_UPLOAD_COMMIT_TIMEOUT_S", "soon")])
        .unwrap_err()
        .to_string();
    assert!(word.contains("OP_UPLOAD_COMMIT_TIMEOUT_S"), "{word}");
}

#[tokio::test]
async fn the_front_stops_the_uploads_cleanup_as_well_as_the_exiftool_pool() {
    bounded("the_front_stops_the_uploads_cleanup", async {
        let (python, _control) = fake_python::start(Mode::Ok).await;
        let built = op_api::build(&crate::support::settings(python, &[]))
            .await
            .unwrap();
        assert_eq!(built.on_stop.len(), 2, "the pool and the upload cleanup");
        for work in built.on_stop {
            tokio::time::timeout(Duration::from_secs(20), work)
                .await
                .expect("a stop work did not finish");
        }
    })
    .await;
}

#[tokio::test]
async fn the_upload_limits_come_from_the_front_settings_not_from_the_call_settings() {
    let (python, _control) = fake_python::start(Mode::Ok).await;
    let settings = crate::support::settings(python, &[("OP_UPLOAD_MAX_IMAGES_PER_REQUEST", "1")]);
    let front = start_front_with(settings, None).await;
    let body = multipart(&[Part::File("a.jpg", ABC), Part::File("b.jpg", LONG)]);
    let answer = post_form(&front, "p109", body).await;
    assert_eq!(
        answer.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "{}",
        String::from_utf8_lossy(&answer.body)
    );
    assert_eq!(landing_files(109), 0);
}
