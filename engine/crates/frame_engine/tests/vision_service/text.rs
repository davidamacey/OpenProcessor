//! `Text` on a list of pictures, and `text` inside `Analyze`.

use std::time::Duration;

use op_vision_proto::v1beta1::{
    self as pb, AnalyzeRequest, Condition, DetectSpec, ImageSource, ItemState, Task, TaskState,
    TextRequest, TextSpec,
};
use tonic::{Code, Status};

use crate::door_host::{LIMIT, PRODUCT, signed, within};
use crate::host::{
    CLOSED, ENDLESS, Engine, KEY, LINES, PHOTO, READER, Setup, app, bytes, key, out_of_time,
    reason, refusal,
};
use crate::on_demand::stubborn;

async fn text(engine: &Engine, request: TextRequest) -> Result<pb::TextResponse, Status> {
    let mut client = engine.client().await;
    let answer = client.text(app(request)).await;
    answer.map(tonic::Response::into_inner)
}

fn of(images: Vec<ImageSource>) -> TextRequest {
    TextRequest {
        images,
        ..TextRequest::default()
    }
}

/// The reason of each page, `OK` for a page that has its result.
fn ended(pages: &[pb::TextPage]) -> Vec<&str> {
    pages
        .iter()
        .map(|page| {
            let status = page.status.as_ref().expect("a status");
            let whole = status.state() == ItemState::Ok;
            assert_eq!(
                (page.result.is_some(), page.image.is_some()),
                (whole, whole)
            );
            if whole { "OK" } else { &status.reason }
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_broken_picture_leaves_the_others_of_its_call_whole_and_in_request_order() {
    let engine = Engine::start().await;
    let none = "landing/closed/no-such-file.jpg";
    let images = vec![
        // the first ends last
        bytes(b"stub:hold_ms=300"),
        bytes(b"stub:status=corrupt"),
        key(CLOSED, PHOTO.len()),
        key(none, PHOTO.len()),
        key(KEY, PHOTO.len()),
        bytes(b"stub:hold_ms=100"),
        key("landing/open/no-such-file.jpg", PHOTO.len()),
    ];
    let answer = text(&engine, of(images)).await.expect("an answer");
    let mount = "MOUNT_NOT_ALLOWED";
    assert_eq!(
        ended(&answer.pages),
        [
            "OK",
            "IMAGE_CORRUPT",
            mount,
            mount,
            "OK",
            "OK",
            "SOURCE_MISSING"
        ]
    );
    // a file the caller may not read and none at all are told apart by nothing
    assert!(engine.folder.path().join(CLOSED).is_file());
    assert!(!engine.folder.path().join(none).exists());
    assert_eq!(answer.pages[2], answer.pages[3]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_picture_of_a_list_is_answered_as_a_call_on_it_alone_and_as_analyze_answers_it() {
    let engine = Engine::start().await;
    let spec = |max_lines| Some(TextSpec { max_lines });
    let images = [bytes(PHOTO), key(KEY, PHOTO.len()), bytes(PHOTO)];
    let ask = |images: Vec<ImageSource>, max_lines| TextRequest {
        client_ref: "these".to_owned(),
        images,
        spec: spec(max_lines),
    };
    let whole = text(&engine, ask(images.to_vec(), None))
        .await
        .expect("an answer");
    assert_eq!(whole.client_ref, "these");
    assert_eq!(whole.pages.len(), 3);
    // no limit asked: the engine keeps every line a detector finds
    assert_eq!(
        engine.pipeline.last().plan.ocr.expect("a spec").max_lines,
        4096
    );
    for (image, page) in images.iter().zip(&whole.pages) {
        let alone = text(&engine, ask(vec![image.clone()], None)).await;
        assert_eq!(alone.expect("an answer").pages, std::slice::from_ref(page));
        let analyzed = engine
            .analyze(AnalyzeRequest {
                image: Some(image.clone()),
                text: spec(None),
                ..AnalyzeRequest::default()
            })
            .await
            .expect("an answer");
        assert_eq!(
            (&analyzed.image, &analyzed.text),
            (&page.image, &page.result)
        );
    }
    let result = whole.pages[0].result.as_ref().expect("lines");
    let names: Vec<&str> = result.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, [LINES, READER]);
    let lines: Vec<&str> = result.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!((lines.len(), result.truncated), (2, false), "{lines:?}");

    let one = text(&engine, ask(vec![bytes(PHOTO)], Some(1))).await;
    let one = one
        .expect("an answer")
        .pages
        .remove(0)
        .result
        .expect("lines");
    assert_eq!((one.lines.len(), one.truncated), (1, true));
    assert_eq!(
        engine.pipeline.last().plan.ocr.expect("a spec").max_lines,
        1
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_more_than_four_pictures_of_a_call_are_in_the_engine_at_once() {
    let engine = Engine::start().await;
    let images = vec![bytes(b"stub:hold_ms=60"); 16];
    let answer = text(&engine, of(images)).await.expect("an answer");
    assert_eq!(ended(&answer.pages), ["OK"; 16]);
    assert_eq!((engine.pipeline.photos(), engine.pipeline.peak()), (16, 4));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_long_list_shuts_nobody_out_and_a_cancelled_one_leaves_nothing_held() {
    let engine = Engine::start().await;
    let mut client = engine.client().await;
    let request = app(of(vec![bytes(ENDLESS); 16]));
    let call = tokio::spawn(async move { client.text(request).await });
    assert!(within(LIMIT, || engine.held().0 >= 4).await);
    // every picture of the list runs as the one request of the call
    let photo = engine.pipeline.last().request;
    let mut other = engine.client().await;
    let detect = pb::DetectRequest {
        image: Some(bytes(PHOTO)),
        ..pb::DetectRequest::default()
    };
    let detected = other.detect(signed("product", PRODUCT, detect)).await;
    detected.expect("a place in flight for another caller");
    // four places of the sixteen, and one call of the client's two
    assert!(
        within(LIMIT, || engine.held() == (4, 1)).await,
        "{:?}",
        engine.held()
    );
    assert!(!photo.cancelled());
    call.abort();
    assert!(within(LIMIT, || photo.cancelled()).await);
    assert!(
        within(LIMIT, || engine.held() == (0, 0)).await,
        "{:?}",
        engine.held()
    );
    // the pictures that had not started never do
    assert_eq!(engine.pipeline.photos(), 5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_full_engine_refuses_the_pictures_it_has_no_place_for_each_with_its_hint() {
    let engine = Engine::with(Setup {
        max_in_flight: 2,
        ..Setup::default()
    })
    .await;
    let images = vec![bytes(b"stub:hold_ms=300"); 4];
    let answer = text(&engine, of(images)).await.expect("an answer");
    // two places, and which two pictures get them is not the call's order
    let mut words = ended(&answer.pages);
    words.sort_unstable();
    assert_eq!(words, ["OK", "OK", "QUEUE_FULL", "QUEUE_FULL"]);
    for (page, word) in answer.pages.iter().zip(ended(&answer.pages)) {
        let hint = page.status.as_ref().expect("a status").retry_delay;
        assert_eq!(hint.is_some(), word == "QUEUE_FULL", "{page:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_list_that_runs_out_of_time_ends_as_a_whole_and_leaves_nothing_held() {
    let engine = Engine::start().await;
    let mut images = vec![bytes(PHOTO)];
    images.extend(vec![bytes(ENDLESS); 5]);
    let status = out_of_time(async || {
        let mut request = app(of(images.clone()));
        request.set_timeout(Duration::from_secs(1));
        engine.client().await.text(request).await
    })
    .await;
    assert_eq!(status.code(), Code::DeadlineExceeded);
    assert_eq!(reason(&status), "DEADLINE");
    assert!(
        within(LIMIT, || engine.held() == (0, 0)).await,
        "{:?}",
        engine.held()
    );
    assert!(engine.pipeline.last().request.cancelled());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_list_that_waits_for_a_model_holds_no_place_in_flight() {
    let engine = stubborn().await;
    let mut client = engine.client().await;
    let mut request = app(of(vec![bytes(PHOTO); 3]));
    request.set_timeout(Duration::from_secs(3));
    let call = tokio::spawn(async move { client.text(request).await });
    assert!(within(LIMIT, || engine.held().1 == 1).await);
    // long enough for the call to reach its load, far under its deadline
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(engine.held(), (0, 1));
    let status = call
        .await
        .expect("joined")
        .expect_err("the load never ends");
    assert_eq!(refusal(&status).0, "MODEL_LOADING");
    assert!(refusal(&status).2.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_is_wrong_with_the_whole_call_refuses_it() {
    let engine = Engine::start().await;
    let status = text(&engine, of(Vec::new())).await.expect_err("no picture");
    let (word, field, _) = refusal(&status);
    assert_eq!((&*word, &*field), ("REQUEST_MALFORMED", "images"));
    let many = of(vec![bytes(PHOTO); 17]);
    let status = text(&engine, many).await.expect_err("too many");
    assert_eq!(refusal(&status).0, "REQUEST_MALFORMED");
    assert_eq!(engine.pipeline.photos(), 0);
    std::fs::remove_dir_all(engine.folder.path().join("models").join(READER))
        .expect("the reader goes");
    let status = text(&engine, of(vec![bytes(PHOTO)])).await;
    let status = status.expect_err("no reader");
    assert_eq!(reason(&status), "MODEL_NOT_INSTALLED");
    assert_eq!(engine.pipeline.photos(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_text_of_an_analyze_waits_for_its_condition() {
    let engine = Engine::start().await;
    let ask = |class: &str| AnalyzeRequest {
        image: Some(bytes(PHOTO)),
        detect: Some(DetectSpec {
            // the rows a condition looks at are those that are answered: no car
            filter: Some(pb::BoxFilter {
                class_names: vec!["dog".to_owned()],
                ..pb::BoxFilter::default()
            }),
            ..DetectSpec::default()
        }),
        text: Some(TextSpec::default()),
        conditions: vec![Condition {
            task: Task::Text.into(),
            class_names: vec![class.to_owned()],
        }],
        ..AnalyzeRequest::default()
    };
    let held = engine.analyze(ask("dog")).await.expect("an answer");
    assert!(held.text.is_some_and(|text| !text.lines.is_empty()));
    // the engine is told the same condition, so it reads no picture it need not
    assert_eq!(engine.pipeline.last().plan.if_detected["ocr"], [2]);
    let skipped = engine.analyze(ask("car")).await.expect("an answer");
    assert!(skipped.text.is_none() && skipped.detect.is_some());
    let outcome = skipped.outcomes.iter().find(|o| o.task() == Task::Text);
    assert_eq!(outcome.expect("an outcome").state(), TaskState::Skipped);
}
