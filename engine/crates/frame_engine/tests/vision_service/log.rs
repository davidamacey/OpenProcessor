//! What the engine writes about the calls of its clients: the running binary's own log.

use std::path::Path;

use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use op_vision_proto::v1beta1::{
    Box as Rect, BoxFilter, DetectRequest, DetectSpec, ImageSource, PlatesRequest, PlatesSpec,
    Point, Prompt, SegmentPromptRequest,
};
use tonic::Status;
use tonic::transport::Channel;

use crate::door_host::{APP, Files, LIMIT, PRODUCT, Process, channel, within};
use crate::host::{CLOSED, KEY, PHOTO, app, bytes, furnish, key, reason};

const REF: &str = "ref-of-the-caller";
const CLASS: &str = "dog";
const WORDS: &str = "the yellow kayak";

/// What a prompt is made of: words, a point on an object, and a box.
fn prompts() -> [(Prompt, &'static str); 3] {
    let words = Prompt {
        text: WORDS.to_owned(),
        ..Prompt::default()
    };
    let point = Prompt {
        include: vec![Point {
            x: 0.314_159,
            y: 0.271_828,
        }],
        ..Prompt::default()
    };
    let boxed = Prompt {
        r#box: Some(Rect {
            x1: 0.141_421,
            y1: 0.173_205,
            x2: 0.5,
            y2: 0.5,
        }),
        ..Prompt::default()
    };
    [
        (words, "OK"),
        (point, "OK"),
        (boxed, "PROMPT_NOT_SUPPORTED"),
    ]
}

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

/// One `SegmentPrompt` of the photo for each kind of prompt.
async fn prompt_calls(client: &mut VisionServiceClient<Channel>) {
    for (prompt, wanted) in prompts() {
        let request = SegmentPromptRequest {
            client_ref: REF.to_owned(),
            image: Some(key(KEY, PHOTO.len())),
            prompts: vec![prompt],
            want_masks: true,
            ..SegmentPromptRequest::default()
        };
        let ended = client.segment_prompt(app(request)).await;
        let ended = ended.map_or_else(|status| reason(&status), |_| "OK".to_owned());
        assert_eq!(ended, wanted);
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
            ("OP_FRAME_ENGINE_SEGMENTER", Path::new("segmenter:8001")),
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
    // a plate is about a person: neither where it is nor what it says is told
    let vehicle = Rect {
        x1: 0.125,
        y1: 0.432_198,
        x2: 0.625,
        y2: 0.932_198,
    };
    let read = client
        .plates(app(PlatesRequest {
            client_ref: REF.to_owned(),
            image: Some(key(KEY, size)),
            spec: Some(PlatesSpec {
                vehicle_boxes: vec![vehicle],
                ..PlatesSpec::default()
            }),
        }))
        .await
        .expect("plates");
    let read = read.into_inner().result.expect("a result").plates;
    assert_eq!(read[0].text, "STUB0");
    prompt_calls(&mut client).await;
    // a line per call: the client, the method, how it ended, how long and how large
    let calls = |log: &str| log.lines().filter(|l| l.contains("vision call")).count();
    assert!(
        within(LIMIT, || calls(&process.log()) == 10).await,
        "{}",
        process.log()
    );
    let log = process.log();
    let line = log
        .lines()
        .find(|l| l.contains("MOUNT_NOT_ALLOWED"))
        .expect("the refused key");
    assert!(log.contains("TASK_PLATES"), "{log}");
    assert!(log.contains("TASK_SEGMENT_PROMPT"), "{log}");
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
        "STUB0",
        "0.432198",
        "0.782198",
        WORDS,
        "kayak",
        "0.314159",
        "0.271828",
        "0.141421",
        "0.173205",
        APP,
        PRODUCT,
    ] {
        assert!(!log.contains(never), "{never} is in the log:\n{log}");
    }
}
