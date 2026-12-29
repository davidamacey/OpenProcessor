//! What the engine writes about the calls of its clients: the running binary's own log.

use std::path::Path;

use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use op_vision_proto::v1beta1::{BoxFilter, DetectRequest, DetectSpec, ImageSource};
use tonic::Status;

use crate::door_host::{APP, Files, LIMIT, PRODUCT, Process, channel, within};
use crate::host::{CLOSED, KEY, PHOTO, app, bytes, furnish, key, reason};

const REF: &str = "ref-of-the-caller";
const CLASS: &str = "dog";

fn ask(image: ImageSource, classes: &[&str]) -> DetectRequest {
    DetectRequest {
        client_ref: REF.to_owned(),
        image: Some(image),
        spec: Some(DetectSpec {
            model: String::new(),
            filter: Some(BoxFilter {
                class_names: classes.iter().map(|c| (*c).to_owned()).collect(),
                ..BoxFilter::default()
            }),
        }),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_log_line_holds_no_key() {
    let files = Files::mounting("[\"landing/open\"]");
    let folder = tempfile::tempdir().expect("a folder");
    furnish(folder.path());
    let (models, landing) = (folder.path().join("models"), folder.path().join("landing"));
    let clients = files.clients();
    let mut process = Process::start(
        folder.path(),
        &[
            ("OP_FRAME_ENGINE_CLIENTS_FILE", clients.as_path()),
            ("OP_FRAME_ENGINE_MODEL_DIR", models.as_path()),
            ("OP_FRAME_ENGINE_LANDING_ROOT", landing.as_path()),
            ("YOLO_MODEL", Path::new("yolo26_small_trt")),
        ],
    );
    let addr = process.addr;
    assert!(process.listens(addr).await, "{}", process.log());
    let mut client = VisionServiceClient::new(channel(addr).await);
    let mut end =
        async |request| -> Result<(), Status> { client.detect(app(request)).await.map(drop) };
    let size = PHOTO.len();
    let fine = end(ask(key(KEY, size), &[CLASS])).await;
    assert!(fine.is_ok(), "{fine:?}\n{}", process.log());
    let gone = "landing/open/never-was.jpg";
    let photo: &[u8] = b"stub:fail=internal";
    for (request, wanted) in [
        (ask(key(CLOSED, size), &[]), "MOUNT_NOT_ALLOWED"),
        (ask(key(KEY, size + 1), &[]), "SOURCE_CHANGED"),
        (ask(key(gone, size), &[]), "SOURCE_MISSING"),
        (ask(bytes(photo), &[]), "ENGINE_FAULT"),
        (ask(bytes(PHOTO), &["unicorn"]), "CLASS_NAME_UNKNOWN"),
    ] {
        assert_eq!(reason(&end(request).await.expect_err(wanted)), wanted);
    }
    // a line per call: the client, the method, how it ended, how long and how large
    let calls = |log: &str| log.lines().filter(|l| l.contains("vision call")).count();
    assert!(
        within(LIMIT, || calls(&process.log()) == 6).await,
        "{}",
        process.log()
    );
    let log = process.log();
    let line = log
        .lines()
        .find(|l| l.contains("MOUNT_NOT_ALLOWED"))
        .expect("the refused key");
    for said in ["app", "TASK_DETECT", "bulk", "ms=", "image_bytes="] {
        assert!(line.contains(said), "{said}: {line}");
    }
    assert!(
        log.contains("pe_core_l14_336_v1"),
        "the served spaces: {log}"
    );
    for never in [
        CLOSED,
        KEY,
        gone,
        "never-was",
        "photo.jpg",
        REF,
        CLASS,
        "unicorn",
        APP,
        PRODUCT,
    ] {
        assert!(!log.contains(never), "{never} is in the log:\n{log}");
    }
}
