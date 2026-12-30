//! The service's calls: request checks, status, cancel, admission, drain, a real connection.

use super::*;
use crate::front::door::metrics::DoorMetrics;
use crate::video::proto::LoadModelRequest;

// -- the call -----------------------------------------------------------------------------------

fn is_refused(edit: &dyn Fn(&mut AnalyseRequest)) -> bool {
    let mut r = request(VIDEO);
    edit(&mut r);
    check_request(&r, &[ROOT.to_owned()]).is_some()
}

#[test]
fn a_path_that_could_escape_the_media_mounts_is_invalid() {
    assert_eq!(check_request(&request(VIDEO), &[ROOT.to_owned()]), None);
    assert!(is_refused(&|r| r.video_ref.clear()));
    assert!(is_refused(&|r| r.video_ref = "x".repeat(257)));
    assert!(is_refused(&|r| r.path = "relative/a.mp4".into()));
    assert!(is_refused(&|r| r.path = "/data/store/../etc/passwd".into()));
    assert!(is_refused(&|r| r.path = "/data/store//a.mp4".into()));
    assert!(is_refused(&|r| r.path = "/data/store/./a.mp4".into()));
    assert!(is_refused(&|r| r.path = "/elsewhere/a.mp4".into()));
    assert!(
        is_refused(&|r| r.path = "/data/storefront/a.mp4".into()),
        "a prefix is not a folder"
    );
    assert!(is_refused(&|r| r.path = "/data/store/a\0.mp4".into()));
}

#[test]
fn numbers_and_rotation_of_a_request_are_checked() {
    assert!(is_refused(&|r| r.start_s = -1.0));
    assert!(is_refused(&|r| r.duration_s = f64::NAN));
    assert!(is_refused(&|r| r.sample_every_s = 0.0));
    assert!(is_refused(&|r| r.rotation_deg = 45));
    assert!(!is_refused(&|r| r.rotation_deg = 270));
}

#[tokio::test]
async fn an_invalid_request_is_invalid_argument_and_a_not_ready_engine_is_unavailable() {
    let rig = rig(&[(VIDEO, clip(2, 1920, 1080))]);
    let mut bad = request(VIDEO);
    bad.path = "/etc/passwd".into();
    let err = collect(&rig, bad).await.expect_err("refused");
    assert_eq!(err.code(), Code::InvalidArgument);

    let down = VideoService::new(
        ServiceConfig {
            admission: Admission::new(1, 0).expect("slot counts"),
            media_roots: vec![ROOT.into()],
            idle: Duration::from_secs(1),
            queue: 4,
            on_run_end: crate::video::metrics::log_sink(),
        },
        rig.service.shared.deps.clone(),
        Arc::new(|| Facts {
            ready: false,
            not_ready_reason: "engine for yolo26s is not built".into(),
            ..Facts::default()
        }),
    );
    let status = VideoEngine::status(&down, Request::new(StatusRequest {}))
        .await
        .expect("status")
        .into_inner();
    assert!(!status.ready);
    let err = VideoEngine::analyse(&down, Request::new(request(VIDEO)))
        .await
        .map(|_| ())
        .expect_err("refused");
    assert_eq!(err.code(), Code::Unavailable);
    assert!(err.message().contains("not built"));
}

#[tokio::test]
async fn status_reports_slots_and_the_card() {
    let rig = rig(&[]);
    let s = VideoEngine::status(&rig.service, Request::new(StatusRequest {}))
        .await
        .expect("status")
        .into_inner();
    assert_eq!(
        (s.ready, s.slots_total, s.slots_free, s.waiting),
        (true, 2, 2, 0)
    );
    assert_eq!(s.gpu_name, "stub card");
    assert!(s.registry_ok);
}

#[tokio::test]
async fn cancel_of_an_unknown_video_is_not_found_and_of_a_running_one_ends_its_stream() {
    // A client that does not read keeps the run at its bounded queue, which is where Cancel finds it.
    let rig = rig_with(
        &[(VIDEO, clip(200, 1920, 1080))],
        StubDecoders {
            fail_at: None,
            unsupported: false,
            ..StubDecoders::default()
        },
        1,
        1,
    );
    let err = VideoEngine::cancel(
        &rig.service,
        Request::new(CancelRequest {
            video_ref: "nobody".into(),
        }),
    )
    .await
    .map(|_| ())
    .expect_err("unknown");
    assert_eq!(err.code(), Code::NotFound);
    let mut stream = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .expect("call")
        .into_inner();
    let first = stream.next().await.expect("an event").expect("ok");
    assert!(first.event.is_some());
    VideoEngine::cancel(
        &rig.service,
        Request::new(CancelRequest {
            video_ref: format!("ref-{VIDEO}"),
        }),
    )
    .await
    .expect("cancel");
    let mut ended = None;
    while let Some(item) = stream.next().await {
        if let Err(status) = item {
            ended = Some(status);
            break;
        }
    }
    assert_eq!(
        ended.expect("the stream ends with a status").code(),
        Code::Cancelled
    );
    assert!(
        rig.service
            .shared
            .config
            .admission
            .wait_idle(Duration::from_secs(5))
            .await
    );
}

#[tokio::test]
async fn a_second_run_of_the_same_reference_is_refused_and_a_full_line_is_resource_exhausted() {
    let rig = rig_with(
        &[(VIDEO, clip(200, 1920, 1080))],
        StubDecoders {
            fail_at: None,
            unsupported: false,
            ..StubDecoders::default()
        },
        1,
        1,
    );
    let _running = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .expect("first");
    let dup = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .map(|_| ())
        .expect_err("dup");
    assert_eq!(dup.code(), Code::AlreadyExists);
    // one waits (K = 1), the next finds the line full
    let service = rig.service.clone();
    let mut other = request(VIDEO);
    other.video_ref = "second".into();
    let waiting = tokio::spawn(async move {
        VideoEngine::analyse(&service, Request::new(other))
            .await
            .map(|_| ())
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut third = request(VIDEO);
    third.video_ref = "third".into();
    let full = VideoEngine::analyse(&rig.service, Request::new(third))
        .await
        .map(|_| ())
        .expect_err("full");
    assert_eq!(full.code(), Code::ResourceExhausted);
    waiting.abort();
}

#[tokio::test]
async fn a_draining_engine_ends_a_running_video_at_its_next_window_with_the_time_to_resume_at() {
    // 130 s of media at 2 fps: windows close at 60 s
    let rig = rig_with(
        &[(VIDEO, clip(130, 1920, 1080))],
        StubDecoders {
            fail_at: None,
            unsupported: false,
            ..StubDecoders::default()
        },
        1,
        // a queue of one holds the run at its second event until the test reads, so the drain
        // is set before the first window closes
        1,
    );
    let mut req = request(VIDEO);
    req.sample_every_s = 30.0;
    let mut stream = VideoEngine::analyse(&rig.service, Request::new(req))
        .await
        .expect("call")
        .into_inner();
    rig.service.begin_drain();
    let mut status = None;
    let mut windows = 0;
    while let Some(item) = stream.next().await {
        match item {
            Ok(e) if matches!(e.event, Some(analyse_event::Event::WindowEnd(_))) => windows += 1,
            Ok(_) => {}
            Err(s) => {
                status = Some(s);
                break;
            }
        }
    }
    let status = status.expect("ends with a status");
    assert_eq!(status.code(), Code::Unavailable);
    assert!(
        status.message().contains("resume at"),
        "{}",
        status.message()
    );
    assert_eq!(windows, 1, "the window that was running is the last");
    let refused = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .map(|_| ())
        .expect_err("draining");
    assert_eq!(refused.code(), Code::Unavailable);
}

#[tokio::test]
async fn the_service_answers_over_a_real_connection() {
    let rig = rig(&[(VIDEO, clip(5, 1920, 1080))]);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let service = rig.service.clone();
    let server = tokio::spawn(async move {
        let door = Door::open(None, &DoorMetrics::default()).expect("no file to read");
        let stop = async {
            let _ = stopped.await;
        };
        serve(listener, &door, service, Duration::from_secs(2), stop).await
    });
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    let mut client = crate::video::proto::video_engine_client::VideoEngineClient::new(channel);
    let mut stream = client
        .analyse(request(VIDEO))
        .await
        .expect("call")
        .into_inner();
    let mut got = Vec::new();
    while let Some(event) = stream.message().await.expect("a message") {
        got.push(event);
    }
    assert_eq!(stills(&got).len(), 5);
    assert!(windows(&got).last().expect("a window").done);
    let status = client
        .status(StatusRequest {})
        .await
        .expect("status")
        .into_inner();
    assert!(status.ready);
    let _ = stop.send(());
    server.await.expect("joined").expect("served");
}

/// A port check that stays connected, or a peer whose machine died in the handshake.
#[tokio::test]
async fn a_connection_that_never_speaks_does_not_hold_the_stop() {
    let rig = rig(&[(VIDEO, clip(5, 1920, 1080))]);
    let bind = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = bind.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let service = rig.service.clone();
    let server = tokio::spawn(async move {
        let door = Door::open(None, &DoorMetrics::default()).expect("no file to read");
        let stop = async {
            let _ = stopped.await;
        };
        serve(listener, &door, service, Duration::from_secs(1), stop).await
    });
    let mut silent = tokio::net::TcpStream::connect(addr).await.expect("connect");
    // a call that is answered after it: the server has taken the silent connection by now
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{addr}"));
    let channel = endpoint.expect("endpoint").connect().await;
    let mut client =
        crate::video::proto::video_engine_client::VideoEngineClient::new(channel.expect("connect"));
    client.status(StatusRequest {}).await.expect("status");
    let _ = stop.send(());
    let ended = tokio::time::timeout(CLOSE * 5, server).await;
    ended
        .expect("the stop ends")
        .expect("joined")
        .expect("served");
    // and it was closed: a task that is left would hold the service, and with it the models. The server
    // speaks first (its SETTINGS), so the end of the stream is what tells.
    let mut greeting = Vec::new();
    let end = tokio::io::AsyncReadExt::read_to_end(&mut silent, &mut greeting);
    let end = tokio::time::timeout(CLOSE, end).await;
    assert!(end.is_ok(), "the connection is still open");
}

/// `Analyse` takes a path of the container: whether it is there is not a stranger's to learn.
#[tokio::test]
async fn a_client_that_is_no_operator_gets_one_refusal_whatever_the_path() {
    use std::num::NonZeroU32;

    use op_vision_proto::metadata::QueueClass;
    use op_vision_server::clients::{ClientSpec, Clients};

    const SECRET: &str = "a-secret-of-this-test-with-32-bytes-or-more";
    let spec = |name: &str, secret: String, operator| ClientSpec {
        name: name.to_owned(),
        secret,
        max_class: QueueClass::Live,
        max_in_flight: NonZeroU32::MIN,
        mounts: vec!["landing".to_owned()],
        operator,
    };
    let other = SECRET.replace("this", "that");
    let clients = Clients::of(vec![
        spec("app", SECRET.to_owned(), false),
        spec("product", other.clone(), true),
    ]);
    let door = Door::of(clients.expect("clients"), &DoorMetrics::default());
    let rig = rig(&[(VIDEO, clip(5, 1920, 1080))]);
    let bind = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = bind.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let service = rig.service.clone();
    let server = tokio::spawn(async move {
        let never = std::future::pending();
        serve(listener, &door, service, Duration::from_secs(1), never).await
    });
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{addr}"));
    let channel = endpoint.expect("endpoint").connect().await;
    let mut client =
        crate::video::proto::video_engine_client::VideoEngineClient::new(channel.expect("connect"));
    let ask = |path: &str, name: &'static str, secret: &str| {
        let mut asked = Request::new(request(path));
        let bearer = format!("Bearer {secret}").parse().expect("ascii");
        asked.metadata_mut().insert("authorization", bearer);
        asked
            .metadata_mut()
            .insert("op-client", name.parse().expect("ascii"));
        asked
    };
    let mut told = Vec::new();
    for path in [VIDEO, "/data/store/no-such.mp4", "/etc/passwd"] {
        let refused = client.analyse(ask(path, "app", SECRET)).await;
        let status = refused.map(|_| ()).expect_err("an operator's call");
        assert_eq!(status.code(), Code::PermissionDenied);
        told.push(status.message().to_owned());
    }
    told.dedup();
    assert_eq!(told.len(), 1, "{told:?}");
    assert_eq!(rig.opens.load(Ordering::SeqCst), 0, "no file was looked at");
    let operator = client.analyse(ask(VIDEO, "product", &other)).await;
    assert!(operator.is_ok());
    server.abort();
}

// -- the tasks a request states ------------------------------------------------------------------

#[test]
fn a_request_that_does_not_state_its_tasks_is_invalid() {
    assert!(
        is_refused(&|r| r.tasks_version = 0),
        "the old fixed set is not run"
    );
    assert!(is_refused(&|r| r.tasks_version = 1));
    assert!(is_refused(&|r| r.tasks_version = TASKS_VERSION + 1));
    assert!(
        is_refused(&|r| {
            r.object_model.clear();
        }),
        "run_objects with no model"
    );
    assert!(
        is_refused(&|r| r.run_objects = false),
        "a model with no run_objects"
    );
    assert!(
        !is_refused(&|r| {
            r.run_objects = false;
            r.object_model.clear();
        }),
        "a video with no detector"
    );
}

#[test]
fn a_crop_encoder_needs_a_detector_whose_tracks_it_makes_vectors_for() {
    assert!(
        !is_refused(&|r| r.crop_encoder = "pe_crop_encoder".into()),
        "a video with objects"
    );
    assert!(
        is_refused(&|r| {
            r.run_objects = false;
            r.object_model.clear();
            r.crop_encoder = "pe_crop_encoder".into();
        }),
        "a crop encoder with no detector"
    );
}

async fn refused_call(rig: &Rig, edit: &dyn Fn(&mut AnalyseRequest)) -> Status {
    let mut r = request(VIDEO);
    r.video_ref = "refused".into();
    edit(&mut r);
    VideoEngine::analyse(&rig.service, Request::new(r))
        .await
        .map(|_| ())
        .expect_err("refused")
}

#[tokio::test]
async fn a_model_that_cannot_run_is_refused_before_a_slot_while_another_video_runs_on() {
    // a client that does not read holds the first video at its bounded queue
    let rig = rig_with(
        &[(VIDEO, clip(200, 1920, 1080))],
        StubDecoders::default(),
        2,
        1,
    );
    let mut stream = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .expect("call")
        .into_inner();
    let first = stream.next().await.expect("an event").expect("ok");
    assert!(first.event.is_some());
    let busy = rig.service.slots().snapshot();
    assert_eq!(busy.running, 1);
    let opened = rig.opens.load(Ordering::SeqCst);

    let not_detect = refused_call(&rig, &|r| r.object_model = NOT_DETECT.into()).await;
    assert_eq!(not_detect.code(), Code::InvalidArgument);
    assert!(
        not_detect.message().starts_with("object_model_not_detect"),
        "{not_detect}"
    );
    let not_loaded = refused_call(&rig, &|r| r.object_model = "absent".into()).await;
    assert_eq!(not_loaded.code(), Code::FailedPrecondition);
    assert!(
        not_loaded.message().starts_with("model_not_loaded"),
        "{not_loaded}"
    );
    let unstated = refused_call(&rig, &|r| r.tasks_version = 0).await;
    assert_eq!(unstated.code(), Code::InvalidArgument);

    let after = rig.service.slots().snapshot();
    assert_eq!(
        (after.running, after.waiting),
        (1, 0),
        "no slot was taken or waited for"
    );
    assert_eq!(
        rig.opens.load(Ordering::SeqCst),
        opened,
        "no file was opened"
    );
    // the video that was running did not notice
    let mut events = vec![first];
    while let Some(item) = stream.next().await {
        events.push(item.expect("the first video's stream goes on"));
    }
    assert!(windows(&events).last().expect("a window").done);
}

#[tokio::test]
async fn a_video_with_no_detector_or_a_loaded_one_is_admitted() {
    let rig = rig(&[(VIDEO, clip(2, 1920, 1080))]);
    let mut none = request(VIDEO);
    none.run_objects = false;
    none.object_model.clear();
    assert!(collect(&rig, none).await.is_ok(), "nothing to check");
    assert_eq!(
        refused_call(&rig, &|r| r.object_model = "second".into())
            .await
            .code(),
        Code::FailedPrecondition
    );
    let loaded = VideoEngine::load_model(
        &rig.service,
        Request::new(LoadModelRequest {
            name: "second".into(),
        }),
    )
    .await
    .expect("loads")
    .into_inner();
    assert!(loaded.loaded);
    let mut second = request(VIDEO);
    second.object_model = "second".into();
    assert!(
        collect(&rig, second).await.is_ok(),
        "a loaded detector runs"
    );
}

#[tokio::test]
async fn load_model_loads_a_detect_model_once_and_refuses_a_non_detect_one_and_a_ninth_name() {
    let rig = rig(&[]);
    let load = |name: String| {
        let service = rig.service.clone();
        async move {
            VideoEngine::load_model(&service, Request::new(LoadModelRequest { name }))
                .await
                .map(|r| r.into_inner().loaded)
        }
    };
    assert!(load("one".into()).await.expect("first"));
    assert!(!load("one".into()).await.expect("again"), "already loaded");
    assert!(!load(DETECTOR.into()).await.expect("the default"));
    let refused = load(NOT_DETECT.into()).await.expect_err("not a detector");
    assert_eq!(refused.code(), Code::InvalidArgument);
    // the default and `one` are two; six more make eight
    for i in 0..6 {
        assert!(load(format!("more{i}")).await.expect("fits"));
    }
    let ninth = load("ninth".into()).await.expect_err("past the bound");
    assert_eq!(ninth.code(), Code::FailedPrecondition);
    assert!(ninth.message().starts_with("too_many_detectors"), "{ninth}");
    assert!(!load("one".into()).await.expect("still loaded"));
    rig.service.begin_drain();
    let draining = load("one".into()).await.expect_err("draining");
    assert_eq!(draining.code(), Code::Unavailable);
}

#[tokio::test]
async fn status_reports_the_version_of_the_task_statement_it_runs() {
    let rig = rig(&[]);
    let s = VideoEngine::status(&rig.service, Request::new(StatusRequest {}))
        .await
        .expect("status")
        .into_inner();
    assert_eq!(s.tasks_version, 2);
}
