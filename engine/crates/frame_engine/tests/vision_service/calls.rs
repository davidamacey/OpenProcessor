//! The ways a call ends early: what is refused, in which order and with which words, and that a call
//! which is cancelled or runs out of time leaves nothing held.

use std::time::{Duration, Instant};

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    self as pb, AnalyzeRequest, ClassifySpec, Condition, DetectRequest, DetectSpec, EmbedBoxesSpec,
    FacesSpec, ImageSource, Task,
};
use tonic::Code;

use crate::door_host::{LIMIT, within};
use crate::host::{
    ABSENT, CLOSED, ENDLESS, Engine, KEY, PHOTO, Setup, app, bytes, key, out_of_time, reason,
    refusal,
};

fn of(image: Option<ImageSource>) -> DetectRequest {
    DetectRequest {
        image,
        ..DetectRequest::default()
    }
}

fn model(name: &str) -> DetectRequest {
    DetectRequest {
        image: Some(bytes(PHOTO)),
        spec: Some(DetectSpec {
            model: name.to_owned(),
            filter: None,
        }),
        ..DetectRequest::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_key_outside_the_mounts_is_refused_the_same_with_a_file_there_and_with_none() {
    let engine = Engine::start().await;
    let refused = async |name: &str| {
        let status = engine
            .detect(of(Some(key(name, PHOTO.len()))))
            .await
            .expect_err("no mount");
        (
            status.code(),
            status.message().to_owned(),
            refusal(&status),
            status.details().to_owned(),
        )
    };
    let there = refused(CLOSED).await;
    assert!(engine.folder.path().join(CLOSED).is_file());
    assert_eq!(there.0, Code::PermissionDenied);
    assert_eq!(there.2.0, "MOUNT_NOT_ALLOWED");
    for none in [
        "landing/closed/no-such-file.jpg",
        "landing/open-not/photo.jpg",
        "projects/1/originals/aa/photo.jpg",
        "elsewhere/photo.jpg",
    ] {
        assert_eq!(refused(none).await, there, "{none}");
    }
    assert_eq!(engine.pipeline.photos(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_picture_that_cannot_be_had_is_refused_by_why() {
    let engine = Engine::start().await;
    let hashed = |hash: &str| {
        let mut image = key(KEY, PHOTO.len());
        if let Some(pb::image_source::Source::Key(key)) = image.source.as_mut() {
            hash.clone_into(&mut key.content_hash);
        }
        image
    };
    for (image, wanted, field) in [
        (None, "REQUEST_MALFORMED", "image"),
        (Some(ImageSource::default()), "REQUEST_MALFORMED", "image"),
        (Some(bytes(b"")), "IMAGE_CORRUPT", "image.content"),
        (Some(key("../up", 1)), "REQUEST_MALFORMED", "image.key.key"),
        (
            Some(key("/etc/hosts", 1)),
            "REQUEST_MALFORMED",
            "image.key.key",
        ),
        (
            Some(hashed("zz")),
            "REQUEST_MALFORMED",
            "image.key.content_hash",
        ),
        // a well-formed hash of another file
        (Some(hashed(&"0".repeat(32))), "SOURCE_CHANGED", "image"),
        // under a mount of the caller, and a folder this engine was not given
        (
            Some(key("source/photo.jpg", 1)),
            "SOURCE_UNREADABLE",
            "image.key.key",
        ),
        // under a mount, and no file there
        (
            Some(key("landing/open/none.jpg", 1)),
            "SOURCE_MISSING",
            "image",
        ),
        (
            Some(bytes(b"stub:status=corrupt")),
            "IMAGE_CORRUPT",
            "image",
        ),
    ] {
        let what = format!("{image:?}");
        let status = engine.detect(of(image)).await.expect_err(&what);
        let (reason, at, _) = refusal(&status);
        assert_eq!((&*reason, &*at), (wanted, field), "{what}");
    }
    assert_eq!(engine.held(), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_name_the_engine_does_not_have_is_refused_and_named_by_its_field() {
    let engine = Engine::start().await;
    for (name, wanted) in [
        ("no_such_model", "MODEL_UNKNOWN"),
        // listed, and a classifier
        ("yolo26_small_cls", "MODEL_UNKNOWN"),
        ("../yolo26_small_trt", "MODEL_UNKNOWN"),
        // listed, without weights
        (ABSENT, "MODEL_NOT_INSTALLED"),
    ] {
        let status = engine.detect(model(name)).await.expect_err(name);
        assert_eq!(reason(&status), wanted, "{name}");
        assert!(!status.message().contains(name), "{status}");
    }
    let mut client = engine.client().await;
    let space = pb::EmbedImageRequest {
        image: Some(bytes(PHOTO)),
        spec: Some(pb::EmbedImageSpec {
            // a space of boxes, not of pictures
            space: "pe_core_l14_crop224_v1".to_owned(),
        }),
        ..pb::EmbedImageRequest::default()
    };
    let status = client.embed_image(app(space)).await.expect_err("a space");
    let (reason, field, _) = refusal(&status);
    assert_eq!((&*reason, &*field), ("SPACE_UNKNOWN", "spec.space"));
    assert_eq!(engine.pipeline.photos(), 0);
}

/// Each request is refused with its reason and field, and none reaches the engine.
async fn refused_unrun(
    engine: &Engine,
    cases: impl IntoIterator<Item = (AnalyzeRequest, &str, &str)>,
) {
    for (request, wanted, at) in cases {
        let what = format!("{request:?}");
        let status = engine.analyze(request).await.expect_err(&what);
        let (reason, field, _) = refusal(&status);
        assert_eq!((&*reason, &*field), (wanted, at), "{what}");
    }
    assert_eq!((engine.pipeline.photos(), engine.held()), (0, (0, 0)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fields_that_contradict_each_other_are_refused_before_a_photo_is_run() {
    let engine = Engine::start().await;
    let ask = || AnalyzeRequest {
        image: Some(bytes(PHOTO)),
        ..AnalyzeRequest::default()
    };
    let when = |task: Task, names: &[&str]| Condition {
        task: task.into(),
        class_names: names.iter().map(|n| (*n).to_owned()).collect(),
    };
    let detect = Some(DetectSpec::default());
    let faces = Some(FacesSpec::default());
    let malformed = Reason::RequestMalformed.as_str();
    let cases = [
        (ask(), malformed, ""),
        (
            AnalyzeRequest {
                segment: Some(pb::SegmentSpec::default()),
                detect: detect.clone(),
                ..ask()
            },
            Reason::TaskNotBuilt.as_str(),
            "segment",
        ),
        // a condition without a detector, on a task that is not asked, twice, or on no class
        (
            AnalyzeRequest {
                faces,
                conditions: vec![when(Task::Faces, &["dog"])],
                ..ask()
            },
            malformed,
            "conditions",
        ),
        (
            AnalyzeRequest {
                detect: detect.clone(),
                conditions: vec![when(Task::Faces, &["dog"])],
                ..ask()
            },
            malformed,
            "conditions",
        ),
        (
            AnalyzeRequest {
                detect: detect.clone(),
                faces,
                conditions: vec![when(Task::Faces, &["dog"]), when(Task::Faces, &["car"])],
                ..ask()
            },
            malformed,
            "conditions",
        ),
        (
            AnalyzeRequest {
                detect: detect.clone(),
                faces,
                conditions: vec![when(Task::Faces, &[])],
                ..ask()
            },
            malformed,
            "conditions",
        ),
    ];
    refused_unrun(&engine, cases).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boxes_no_crop_can_be_cut_from_are_refused() {
    let engine = Engine::start().await;
    let ask = || AnalyzeRequest {
        image: Some(bytes(PHOTO)),
        ..AnalyzeRequest::default()
    };
    let malformed = Reason::RequestMalformed.as_str();
    let one = pb::Box {
        x1: 0.0,
        y1: 0.0,
        x2: 0.5,
        y2: 0.5,
    };
    let own = |b: pb::Box| {
        Some(EmbedBoxesSpec {
            boxes: vec![b],
            ..EmbedBoxesSpec::default()
        })
    };
    let cases = [
        // crops of nothing
        (
            AnalyzeRequest {
                classify: Some(ClassifySpec::default()),
                ..ask()
            },
            malformed,
            "classify.boxes",
        ),
        (
            AnalyzeRequest {
                embed_boxes: own(pb::Box { x1: 0.9, ..one }),
                ..ask()
            },
            malformed,
            "embed_boxes.boxes",
        ),
        (
            AnalyzeRequest {
                embed_boxes: own(pb::Box {
                    y2: f32::NAN,
                    ..one
                }),
                ..ask()
            },
            malformed,
            "embed_boxes.boxes",
        ),
        // the engine cuts from its own rows or from boxes it was given, not from both
        (
            AnalyzeRequest {
                detect: Some(DetectSpec::default()),
                embed_boxes: own(one),
                ..ask()
            },
            malformed,
            "embed_boxes.boxes",
        ),
    ];
    refused_unrun(&engine, cases).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failure_of_the_engine_is_told_by_its_reason_alone() {
    let engine = Engine::start().await;
    let hint = |ms| Some(Duration::from_millis(ms));
    for (photo, wanted, code, hinted) in [
        (
            &b"stub:fail=overload"[..],
            "MEMORY_BUDGET",
            Code::ResourceExhausted,
            // the overload's own estimate; the others have none
            hint(1000),
        ),
        (
            b"stub:fail=unavailable",
            "ENGINE_NOT_READY",
            Code::Unavailable,
            hint(250),
        ),
        (
            b"stub:fail=context_lost",
            "ENGINE_RESTARTING",
            Code::Unavailable,
            hint(250),
        ),
        (b"stub:fail=internal", "ENGINE_FAULT", Code::Internal, None),
    ] {
        let status = engine
            .detect(of(Some(bytes(photo))))
            .await
            .expect_err(wanted);
        let (reason, _, retry) = refusal(&status);
        assert_eq!((&*reason, status.code()), (wanted, code));
        assert_eq!(retry, hinted, "{wanted}");
        assert_eq!(status.message(), wanted);
    }
    assert_eq!(engine.held(), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_message_too_large_for_the_task_layer_says_so() {
    let engine = Engine::start().await;
    let big: &'static [u8] = Box::leak(vec![7; 9 * 1024 * 1024].into_boxed_slice());
    let mut client = engine.client().await;
    let status = client
        .detect(app(of(Some(bytes(big)))))
        .await
        .expect_err("too large");
    assert_eq!(status.code(), Code::ResourceExhausted, "{status}");
    assert_eq!(reason(&status), "MESSAGE_TOO_LARGE");
    // under the message limit and over that of a picture
    let limits = client
        .capabilities(app(pb::CapabilitiesRequest {}))
        .await
        .expect("limits")
        .into_inner()
        .limits
        .expect("limits");
    let over = usize::try_from(limits.max_image_bytes).expect("positive") + 1;
    let status = client
        .detect(app(of(Some(bytes(&big[..over])))))
        .await
        .expect_err("too large");
    let (reason, field, _) = refusal(&status);
    assert_eq!((&*reason, &*field), ("IMAGE_TOO_LARGE", "image.content"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_call_leaves_the_cap_and_the_slot_empty() {
    let engine = Engine::start().await;
    let mut client = engine.client().await;
    let call = tokio::spawn(async move { client.detect(app(of(Some(bytes(ENDLESS))))).await });
    assert!(
        within(LIMIT, || engine.held() == (1, 1)).await,
        "{:?}",
        engine.held()
    );
    let photo = engine.pipeline.last().request;
    assert!(!photo.cancelled());
    call.abort();
    assert!(within(LIMIT, || photo.cancelled()).await);
    assert!(
        within(LIMIT, || engine.held() == (0, 0)).await,
        "{:?}",
        engine.held()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_callers_deadline_ends_a_photo_in_the_middle() {
    let engine = Engine::start().await;
    let sent = Instant::now();
    let status = out_of_time(async || {
        let mut request = app(of(Some(bytes(ENDLESS))));
        request.set_timeout(Duration::from_secs(1));
        engine.client().await.detect(request).await
    })
    .await;
    assert_eq!(status.code(), Code::DeadlineExceeded);
    // the engine's own answer, with its stage, and not the client library's
    assert_eq!(reason(&status), "DEADLINE");
    let took = sent.elapsed();
    assert!(
        took >= Duration::from_millis(900) && took < Duration::from_secs(10),
        "{took:?}"
    );
    assert!(
        within(LIMIT, || engine.held() == (0, 0)).await,
        "{:?}",
        engine.held()
    );
    let text = engine.host.metrics.render();
    assert!(engine.pipeline.last().request.cancelled());
    let counted = "op_frame_engine_request_deadlines_total{stage=\"detect\"} ";
    let count = text.lines().find_map(|line| line.strip_prefix(counted));
    assert!(count.is_some_and(|count| count != "0"), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_at_its_own_limit_is_told_when_to_come_back() {
    let engine = Engine::start().await;
    let mut held = Vec::new();
    let mut client = engine.client().await;
    for _ in 0..2 {
        let mut client = client.clone();
        held.push(tokio::spawn(async move {
            client.detect(app(of(Some(bytes(ENDLESS))))).await
        }));
    }
    assert!(
        within(LIMIT, || engine.held() == (2, 2)).await,
        "{:?}",
        engine.held()
    );
    let status = client
        .detect(app(of(Some(bytes(PHOTO)))))
        .await
        .expect_err("two slots");
    let (reason, _, retry) = refusal(&status);
    assert_eq!(reason, "CLIENT_IN_FLIGHT_LIMIT");
    assert!(retry.is_some());
    for call in held {
        call.abort();
    }
    assert!(
        within(LIMIT, || engine.held() == (0, 0)).await,
        "{:?}",
        engine.held()
    );
    let after = engine.detect(of(Some(bytes(PHOTO)))).await;
    assert!(after.is_ok(), "{after:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_full_engine_is_told_when_to_come_back_and_is_counted() {
    let engine = Engine::with(Setup {
        max_in_flight: 1,
        ..Setup::default()
    })
    .await;
    let mut client = engine.client().await;
    let call = tokio::spawn({
        let mut client = client.clone();
        async move { client.detect(app(of(Some(bytes(ENDLESS))))).await }
    });
    assert!(within(LIMIT, || engine.held() == (1, 1)).await);
    // the app has a second call; the engine has no place for it
    let status = client
        .detect(app(of(Some(bytes(PHOTO)))))
        .await
        .expect_err("a full engine");
    let (reason, _, retry) = refusal(&status);
    assert_eq!(
        (&*reason, status.code()),
        ("QUEUE_FULL", Code::ResourceExhausted)
    );
    assert_eq!(retry, Some(Duration::from_secs(1)));
    let text = engine.host.metrics.render();
    let counted = "op_frame_engine_overloads_total{cause=\"in_flight\"} 1";
    assert!(text.contains(counted), "{text}");
    call.abort();
    assert!(within(LIMIT, || engine.held() == (0, 0)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn both_ports_serve_the_task_layer() {
    let engine = Engine::start().await;
    let secure = engine.host.secure().await;
    let mut client = pb::vision_service_client::VisionServiceClient::new(secure);
    let answer = client.detect(app(of(Some(bytes(PHOTO))))).await;
    assert!(answer.expect("an answer").into_inner().result.is_some());
}
