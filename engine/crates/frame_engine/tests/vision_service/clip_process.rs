//! `AnalyzeVideo` in the running binary: what it writes about a clip, how it stops while one runs, and a
//! scratch folder it cannot use.

use std::path::Path;
use std::time::Duration;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use op_vision_proto::v1beta1::{BoxFilter, CapabilitiesRequest, DetectSpec, Task, VideoStart};
use tempfile::TempDir;
use tonic::Status;

use crate::door_host::{APP, Files, LIMIT, Process, channel, within};
use crate::host::{app, furnish, reason};

const REF: &str = "ref-of-the-caller";
const CLASS: &str = "dog";

/// An engine that takes clips, and what it runs on.
struct Started {
    process: Process,
    folders: (Files, TempDir),
}

/// The engine whose scratch folder is `clips` of its folder.
async fn started(clips: &str) -> Started {
    let files = Files::mounting("[]");
    let folder = tempfile::tempdir().expect("a folder");
    furnish(folder.path());
    let (models, scratch) = (folder.path().join("models"), folder.path().join(clips));
    let clients = files.clients();
    let mut process = Process::start(
        folder.path(),
        &[
            ("OP_FRAME_ENGINE_CLIENTS_FILE", clients.as_path()),
            ("OP_FRAME_ENGINE_MODEL_DIR", models.as_path()),
            ("OP_FRAME_ENGINE_CLIPS", Path::new("true")),
            ("OP_FRAME_ENGINE_CLIP_DIR", scratch.as_path()),
            ("YOLO_MODEL", Path::new("yolo26_small_trt")),
        ],
    );
    assert!(process.listens(process.addr).await, "{}", process.log());
    Started {
        process,
        folders: (files, folder),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clip_is_one_line_that_holds_nothing_of_it() {
    let Started {
        process,
        folders: _folders,
    } = started("clips").await;
    let addr = process.addr;
    let clip = crate::clips::fixture();
    let start = |clip: &[u8]| VideoStart {
        client_ref: REF.to_owned(),
        detect: Some(DetectSpec {
            model: String::new(),
            filter: Some(BoxFilter {
                class_names: vec![CLASS.to_owned()],
                ..BoxFilter::default()
            }),
        }),
        ..crate::clips::start(clip)
    };
    let mut client = VisionServiceClient::new(channel(addr).await);
    let mut last = async |clip: &[u8]| -> Result<bool, Status> {
        let parts = crate::clips::whole(start(clip), clip);
        let call = client.analyze_video(app(tokio_stream::iter(parts))).await;
        let mut answer = call?.into_inner();
        let mut last = None;
        while let Some(event) = answer.message().await? {
            last = event.event;
        }
        Ok(matches!(last, Some(Event::Done(_))))
    };
    assert!(last(&clip).await.expect("a clip"), "{}", process.log());
    let junk = last(&[0x11; 9000]).await.expect_err("no video");
    assert_eq!(reason(&junk), "VIDEO_UNREADABLE");
    let lines = |log: &str| log.lines().filter(|l| l.contains("vision call")).count();
    let log = || process.log();
    assert!(within(LIMIT, || lines(&log()) == 2).await, "{}", log());
    let log = log();
    let ended = |word: &str| {
        let line = log.lines().find(|l| l.contains(word)).expect(word);
        assert!(line.contains("TASK_ANALYZE_VIDEO"), "{line}");
        line.to_owned()
    };
    assert!(ended("OK").contains(&format!("image_bytes={}", clip.len())));
    assert!(ended("VIDEO_UNREADABLE").contains("image_bytes=9000"));
    let digest = crate::clips::sha256(&clip);
    for never in [REF, CLASS, "op-clip-", digest.as_str(), APP] {
        assert!(!log.contains(never), "{never} is in the log:\n{log}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_ends_the_clips_at_once_and_each_caller_is_told_why() {
    // the engine waits 30 s for the calls in flight, longer than this test for anything
    let Started {
        mut process,
        folders,
    } = started("clips").await;
    let scratch = folders.1.path().join("clips");
    let held = b"fake:hold_ms=600000";
    let mut client = VisionServiceClient::new(channel(process.addr).await);
    let parts = crate::clips::whole(crate::clips::start(held), held);
    let mut answer = client
        .analyze_video(app(tokio_stream::iter(parts)))
        .await
        .expect("a call")
        .into_inner();
    let files = || std::fs::read_dir(&scratch).expect("the folder").count();
    assert!(within(LIMIT, || files() == 1).await, "{}", process.log());
    // long after the file was read: a clip that is held keeps it
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(files(), 1, "{}", process.log());
    let stop = std::process::Command::new("kill")
        .args(["-TERM", &process.child.id().to_string()])
        .status();
    assert!(stop.expect("kill runs").success());
    let ended = tokio::time::timeout(LIMIT, answer.message()).await;
    let ended = ended.expect("at once").expect_err("stopped");
    assert_eq!(reason(&ended), Reason::EngineDraining.as_str());
    let gone = within(LIMIT, || !process.lives()).await;
    assert!(gone, "it still runs: {}", process.log());
    assert_eq!(files(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_engine_whose_clip_folder_cannot_be_used_serves_the_rest_and_says_so() {
    // the log of the process is a file where the folder would be
    let Started {
        process,
        folders: _folders,
    } = started("engine.log").await;
    let mut client = VisionServiceClient::new(channel(process.addr).await);
    let said = client.capabilities(app(CapabilitiesRequest {})).await;
    let tasks = said.expect("it serves").into_inner().tasks;
    let of = |task: Task| {
        let found = tasks.iter().find(|said| said.task() == task);
        let found = found.expect("the task");
        (found.served, found.reason.clone())
    };
    assert_eq!(of(Task::AnalyzeVideo), (false, "TASK_DISABLED".to_owned()));
    assert!(of(Task::Detect).0, "the photos are served");
    let clip = b"any clip";
    let parts = crate::clips::whole(crate::clips::start(clip), clip);
    let refused = client.analyze_video(app(tokio_stream::iter(parts))).await;
    assert_eq!(reason(&refused.expect_err("off")), "TASK_DISABLED");
    let log = process.log();
    let lines = log.lines().filter(|l| l.contains("takes no clips")).count();
    assert_eq!(lines, 1, "{log}");
}
