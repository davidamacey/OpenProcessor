//! `SegmentPrompt` over the stub pipeline and the engine's own client of the segmenter, with the segmenter
//! of [`crate::segmenter`] behind it: what is asked of it, what comes back, and every way a call ends
//! early. No card and no model.

use std::sync::Arc;
use std::time::{Duration, Instant};

use frame_engine::front::vision::masks::{MaskAsk, MaskPrompt, MaskState, Masks, RemoteMasks};
use frame_engine::stub_masks::StubMasks;
use gpu_frame::TurnClass;
use op_segment_proto::v1::{self as seg, Residency, prompt, prompt_answer, prompt_error};
use op_vision_proto::v1beta1::{
    self as pb, CapabilitiesResponse, ItemState, ModelState, SegmentPromptRequest,
    SegmentPromptResponse, Task,
};
use tonic::{Code, Status};

use crate::door_host::{LIMIT, PRODUCT, Wire, signed, within};
use crate::host::{Engine, PHOTO, Setup, app, bytes, key, out_of_time, refusal};
use crate::segmenter::{Answers, Fake, remote, settled};

const WORDS: &str = "a red bicycle";

fn point(x: f32, y: f32) -> pb::Point {
    pb::Point { x, y }
}

fn words(text: &str) -> pb::Prompt {
    pb::Prompt {
        text: text.to_owned(),
        ..pb::Prompt::default()
    }
}

fn shape(include: &[(f32, f32)], exclude: &[(f32, f32)]) -> pb::Prompt {
    let points = |of: &[(f32, f32)]| of.iter().map(|(x, y)| point(*x, *y)).collect();
    pb::Prompt {
        include: points(include),
        exclude: points(exclude),
        ..pb::Prompt::default()
    }
}

fn ask(prompts: Vec<pb::Prompt>) -> SegmentPromptRequest {
    SegmentPromptRequest {
        client_ref: "one".to_owned(),
        image: Some(bytes(PHOTO)),
        prompts,
        want_outlines: true,
        want_masks: true,
        ..SegmentPromptRequest::default()
    }
}

fn click() -> SegmentPromptRequest {
    ask(vec![shape(&[(0.2, 0.7)], &[])])
}

async fn send(
    engine: &Engine,
    request: SegmentPromptRequest,
) -> Result<SegmentPromptResponse, Status> {
    let mut client = engine.client().await;
    let answer = client.segment_prompt(app(request)).await;
    answer.map(tonic::Response::into_inner)
}

/// An engine whose segmenter is at `address`.
async fn over(masks: Arc<RemoteMasks>, setup: Setup) -> Engine {
    Engine::with(Setup {
        masks: Some(masks),
        ..setup
    })
    .await
}

/// An engine whose segmenter is `fake`, loaded.
async fn served(fake: &Fake, setup: Setup) -> Engine {
    let masks = remote(fake.serve().await);
    settled(&*masks, &MaskState::Ready("sam3".to_owned())).await;
    over(masks, setup).await
}

async fn refused(
    engine: &Engine,
    request: SegmentPromptRequest,
) -> (Code, String, String, Option<Duration>) {
    let status = send(engine, request).await.expect_err("refused");
    let (reason, field, retry) = refusal(&status);
    (status.code(), reason, field, retry)
}

async fn capability(engine: &Engine) -> (CapabilitiesResponse, pb::TaskCapability) {
    let mut client = engine.client().await;
    let answer = client.capabilities(app(pb::CapabilitiesRequest {})).await;
    let answer = answer.expect("capabilities").into_inner();
    let found = answer
        .tasks
        .iter()
        .find(|t| t.task() == Task::SegmentPrompt);
    let found = found.expect("SegmentPrompt").clone();
    (answer, found)
}

async fn detect_is_served(engine: &Engine) {
    let request = pb::DetectRequest {
        image: Some(bytes(PHOTO)),
        ..pb::DetectRequest::default()
    };
    engine.detect(request).await.expect("Detect is served");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn words_and_points_in_one_call_get_their_masks_from_the_segmenter() {
    let fake = Fake::default();
    let engine = served(&fake, Setup::default()).await;
    let mut few = words(WORDS);
    few.max_candidates = Some(1);
    few.score_min = Some(0.25);
    let prompts = vec![
        words(WORDS),
        few,
        shape(&[(0.2, 0.7), (0.3, 0.6)], &[(0.9, 0.1)]),
    ];
    let answer = send(&engine, ask(prompts)).await.expect("an answer");

    let [call] = &*fake.calls() else {
        panic!("one call of the segmenter")
    };
    let asked = &call.request;
    assert_eq!(asked.square.len(), 3_048_192);
    // the stub's frame
    assert_eq!((asked.display_width_px, asked.display_height_px), (96, 64));
    assert!(asked.want_runs && asked.want_outlines);
    // a call that names no class is a bulk one
    assert_eq!(asked.priority(), seg::Priority::Second);
    let kinds: Vec<_> = asked.prompts.iter().map(|p| p.kind.clone()).collect();
    let said = |most, score_min| {
        Some(prompt::Kind::Words(seg::Words {
            text: WORDS.to_owned(),
            max_candidates: most,
            score_min,
        }))
    };
    let at = |x, y| seg::Point { x, y };
    let pointed = Some(prompt::Kind::Shape(seg::Shape {
        include: vec![at(0.2, 0.7), at(0.3, 0.6)],
        exclude: vec![at(0.9, 0.1)],
    }));
    assert_eq!(kinds, [said(128, 0.5), said(1, 0.25), pointed]);
    // the time left of the call, so that the segmenter ends its job too
    assert!(call.timeout.is_some(), "the call states no time");

    assert_eq!(answer.client_ref, "one");
    let image = answer.image.expect("an image");
    assert_eq!((image.width_px, image.height_px), (96, 64));
    assert_eq!(answer.model.expect("a model").name, "sam3");
    let found: Vec<usize> = answer.results.iter().map(|r| r.candidates.len()).collect();
    // words take as many as were asked for
    assert_eq!(found, [2, 1, 1]);
    let one = &answer.results[2].candidates[0];
    assert_eq!(one.score, 0.625);
    let area = one.r#box.expect("a box");
    assert_eq!((area.x1, area.y1, area.x2, area.y2), (0.25, 0.5, 0.75, 1.0));
    assert_eq!(
        one.outline,
        [point(0.25, 0.5), point(0.75, 0.5), point(0.75, 1.0)]
    );
    let mask = one.mask.as_ref().expect("a mask");
    assert_eq!((mask.width_px, mask.height_px), (96, 64));
    assert_eq!(mask.runs, [0, 96 * 64 - 1, 1]);
    let status = answer.results[2].status.as_ref().expect("a status");
    assert_eq!(status.state(), ItemState::Ok);
    // one decode, and no branch beside the square
    assert_eq!(engine.pipeline.photos(), 1);
    assert_eq!(engine.pipeline.last().plan.branches, [] as [String; 0]);
    assert_eq!(engine.held(), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_can_be_refused_is_refused_before_the_photo_is_decoded() {
    let fake = Fake::default();
    let engine = served(&fake, Setup::default()).await;
    let boxed = pb::Prompt {
        r#box: Some(pb::Box {
            x1: 0.1,
            y1: 0.1,
            x2: 0.5,
            y2: 0.5,
        }),
        ..pb::Prompt::default()
    };
    let status = send(&engine, ask(vec![words(WORDS), boxed.clone()])).await;
    let status = status.expect_err("no model takes a box");
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert_eq!(
        status.message(),
        "the model sam3 takes points and words, not a box"
    );
    let (reason, field, retry) = refusal(&status);
    assert_eq!(
        (reason.as_str(), field.as_str(), retry),
        ("PROMPT_NOT_SUPPORTED", "prompts[1].box", None)
    );

    let other = SegmentPromptRequest {
        model: "sam9".to_owned(),
        ..click()
    };
    let status = send(&engine, other).await.expect_err("an unknown model");
    assert_eq!(status.code(), Code::NotFound);
    assert_eq!(status.message(), "the models served are: sam3");
    assert_eq!(refusal(&status).0, "MODEL_UNKNOWN");
    assert_eq!(refusal(&status).1, "model");

    let beside = |text: &str, include: &[(f32, f32)], exclude: &[(f32, f32)]| pb::Prompt {
        text: text.to_owned(),
        ..shape(include, exclude)
    };
    let many: Vec<(f32, f32)> = vec![(0.5, 0.5); 15];
    for (what, prompts, field) in [
        ("no prompt", vec![], "prompts"),
        (
            "nothing in a prompt",
            vec![pb::Prompt::default()],
            "prompts.text",
        ),
        (
            "words and a point",
            vec![beside(WORDS, &[(0.5, 0.5)], &[])],
            "prompts.text",
        ),
        (
            "an exclude point alone",
            vec![shape(&[], &[(0.5, 0.5)])],
            "prompts.text",
        ),
        (
            "words and an exclude point",
            vec![beside(WORDS, &[], &[(0.5, 0.5)])],
            "prompts.text",
        ),
        (
            "words and a box",
            vec![pb::Prompt {
                text: WORDS.to_owned(),
                ..boxed
            }],
            "prompts.text",
        ),
        (
            "too many points",
            vec![shape(&many, &[])],
            "prompts.include",
        ),
    ] {
        let (code, reason, at, _) = refused(&engine, ask(prompts)).await;
        assert_eq!(
            (code, reason.as_str()),
            (Code::InvalidArgument, "REQUEST_MALFORMED"),
            "{what}"
        );
        assert!(
            at.starts_with(field.split('.').next().unwrap_or_default()),
            "{what}: {at}"
        );
    }
    let outside = SegmentPromptRequest {
        image: Some(key("landing/closed/photo.jpg", PHOTO.len())),
        ..click()
    };
    assert_eq!(refused(&engine, outside).await.1, "MOUNT_NOT_ALLOWED");
    assert_eq!(engine.pipeline.photos(), 0, "a refused call was decoded");
    assert_eq!(fake.calls().len(), 0);
}

/// Each state of the segmenter, as the method answers and as `Capabilities` says it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_segmenter_that_cannot_answer_is_said_with_its_own_reason() {
    let five = Some(Duration::from_secs(5));
    // no segmenter
    let without = Engine::start().await;
    let (code, reason, _, retry) = refused(&without, click()).await;
    assert_eq!(
        (code, reason.as_str(), retry),
        (Code::FailedPrecondition, "TASK_DISABLED", None)
    );
    let (_, said) = capability(&without).await;
    assert_eq!(
        (said.served, said.reason.as_str(), said.models.len()),
        (false, "TASK_DISABLED", 0)
    );

    // a set address that nothing answers at
    let nobody = remote("127.0.0.1:1".parse().expect("an address"));
    let engine = over(nobody, Setup::default()).await;
    let (code, reason, _, retry) = refused(&engine, click()).await;
    assert_eq!(
        (code, reason.as_str(), retry),
        (Code::Unavailable, "ENGINE_NOT_READY", five)
    );
    let (_, said) = capability(&engine).await;
    assert_eq!(
        (said.served, said.reason.as_str(), said.models.len()),
        (false, "ENGINE_NOT_READY", 0)
    );
    assert_eq!(engine.pipeline.photos(), 0);

    for (residency, state, code, reason, retry, listed) in [
        (
            Residency::Loading,
            MaskState::Loading("sam3".into()),
            Code::Unavailable,
            "MODEL_LOADING",
            five,
            ModelState::OnDemand,
        ),
        (
            Residency::Failed,
            MaskState::Failed("sam3".into()),
            Code::FailedPrecondition,
            "MODEL_NOT_INSTALLED",
            None,
            ModelState::NotInstalled,
        ),
    ] {
        let fake = Fake::default();
        fake.residency(residency);
        let masks = remote(fake.serve().await);
        settled(&*masks, &state).await;
        let engine = over(masks.clone(), Setup::default()).await;
        let refused = refused(&engine, click()).await;
        assert_eq!(
            (refused.0, refused.1.as_str(), refused.3),
            (code, reason, retry)
        );
        let (_, said) = capability(&engine).await;
        assert_eq!((said.served, said.reason.as_str()), (false, reason));
        let [model] = &said.models[..] else {
            panic!("the model is listed: {said:?}")
        };
        assert_eq!(model.state(), listed);
        assert_eq!(engine.pipeline.photos(), 0);
        assert_eq!(fake.calls().len(), 0);
        // and it is served once it is there, with no restart of the engine
        fake.residency(Residency::Ready);
        settled(&*masks, &MaskState::Ready("sam3".into())).await;
        send(&engine, click()).await.expect("loaded now");
    }
}

/// A segmenter that loads its model when it is needed: served while it is not loaded, and a call that
/// gets no mask because of the load is told to come again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_segmenter_is_served_and_a_call_it_cannot_load_for_is_told_to_come_again() {
    let five = Some(Duration::from_secs(5));
    let fake = Fake::default();
    fake.residency(Residency::Idle);
    let masks = remote(fake.serve().await);
    settled(&*masks, &MaskState::OnDemand("sam3".into())).await;
    let engine = over(masks, Setup::default()).await;
    let (_, said) = capability(&engine).await;
    assert!(said.served, "{said:?}");
    let [model] = &said.models[..] else {
        panic!("the model is listed: {said:?}")
    };
    assert_eq!(model.state(), ModelState::OnDemand);
    send(&engine, click()).await.expect("the call is sent");

    for code in [Code::FailedPrecondition, Code::DeadlineExceeded] {
        fake.answers(Answers::Fails(code));
        let (answered, reason, _, retry) = refused(&engine, click()).await;
        assert_eq!(
            (answered, reason.as_str(), retry),
            (Code::Unavailable, "MODEL_LOADING", five),
            "{code:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_the_segmenter_fails_ends_with_the_reason_of_its_failure() {
    let fake = Fake::default();
    let engine = served(&fake, Setup::default()).await;
    for (code, wanted, reason, retried) in [
        (
            Code::ResourceExhausted,
            Code::ResourceExhausted,
            "QUEUE_FULL",
            true,
        ),
        (
            Code::Unavailable,
            Code::Unavailable,
            "ENGINE_NOT_READY",
            true,
        ),
        (Code::Internal, Code::Internal, "MODEL_ERROR", false),
        (Code::InvalidArgument, Code::Internal, "ENGINE_FAULT", false),
        (
            Code::DeadlineExceeded,
            Code::DeadlineExceeded,
            "DEADLINE",
            false,
        ),
    ] {
        fake.answers(Answers::Fails(code));
        let status = send(&engine, click()).await.expect_err(reason);
        assert_eq!(
            (status.code(), refusal(&status).0.as_str()),
            (wanted, reason)
        );
        assert_eq!(refusal(&status).2.is_some(), retried, "{reason}");
        // the segmenter's own words stay here
        assert_eq!(status.message(), reason);
        // a time that the segmenter ran out of is counted and named as the engine's own
        let stage = (reason == "DEADLINE").then(|| "segmenter".to_owned());
        assert_eq!(status_fact(&status, "stage"), stage, "{reason}");
    }
    let counted = engine.host.metrics.render();
    let series = "op_frame_engine_request_deadlines_total{stage=\"segmenter\"} 1";
    assert!(counted.contains(series), "{counted}");
    let failed = |reason: prompt_error::Reason| seg::PromptAnswer {
        outcome: Some(prompt_answer::Outcome::Error(seg::PromptError {
            reason: reason.into(),
            message: "kept".to_owned(),
        })),
    };
    fake.answers(Answers::With(vec![
        failed(prompt_error::Reason::TooManyRuns),
        failed(prompt_error::Reason::ModelFailed),
    ]));
    let two = ask(vec![words(WORDS), words(WORDS)]);
    let answer = send(&engine, two.clone()).await.expect("each on its own");
    let ended: Vec<_> = answer
        .results
        .iter()
        .map(|r| r.status.clone().expect("a status").reason)
        .collect();
    assert_eq!(ended, ["MESSAGE_TOO_LARGE", "MODEL_ERROR"]);
    // an answer that is not of this call
    fake.answers(Answers::With(vec![failed(
        prompt_error::Reason::ModelFailed,
    )]));
    let status = send(&engine, two)
        .await
        .expect_err("one answer for two prompts");
    assert_eq!(refusal(&status).0, "ENGINE_FAULT");
    assert_eq!(engine.held(), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_call_more_than_the_segmenter_queues_is_refused_before_its_photo_is_decoded() {
    let fake = Fake::default();
    let setup = Setup {
        app_places: 20,
        ..Setup::default()
    };
    let engine = Arc::new(served(&fake, setup).await);
    fake.answers(Answers::Never);
    let held: Vec<_> = (0..16)
        .map(|_| {
            let engine = Arc::clone(&engine);
            tokio::spawn(async move { send(&engine, click()).await })
        })
        .collect();
    assert!(
        within(LIMIT, || fake.calls().len() == 16).await,
        "{}",
        fake.calls().len()
    );
    // the places in flight are not held while the segmenter has the calls
    assert_eq!(engine.held().0, 0);
    detect_is_served(&engine).await;
    let photos = engine.pipeline.photos();
    let (code, reason, _, retry) = refused(&engine, click()).await;
    assert_eq!(
        (code, reason.as_str()),
        (Code::ResourceExhausted, "QUEUE_FULL")
    );
    assert!(retry.is_some());
    assert_eq!(engine.pipeline.photos(), photos);
    // the callers leave: their jobs are dropped at the segmenter and their places are free again
    held.iter().for_each(tokio::task::JoinHandle::abort);
    // well before the 30 s the calls were given, at which the segmenter ends them itself
    let soon = Duration::from_secs(10);
    assert!(
        within(soon, || fake.dropped() == 16).await,
        "{}",
        fake.dropped()
    );
    fake.answers(Answers::Found);
    send(&engine, click()).await.expect("a free place");
}

/// The product's own call, which may ask for every class.
fn of_class(class: &str) -> tonic::Request<SegmentPromptRequest> {
    let mut request = signed("product", PRODUCT, click());
    let class = class.parse().expect("ascii");
    request.metadata_mut().insert("op-queue-class", class);
    request
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_waits_in_the_segmenters_queue_of_its_class() {
    let fake = Fake::default();
    let engine = served(&fake, Setup::default()).await;
    let mut client = engine.client().await;
    for (class, priority) in [
        ("live", seg::Priority::First),
        ("interactive", seg::Priority::First),
        ("bulk", seg::Priority::Second),
        ("backfill", seg::Priority::Second),
    ] {
        client.segment_prompt(of_class(class)).await.expect(class);
        let asked = fake.calls().pop().expect("a call").request;
        assert_eq!(asked.priority(), priority, "{class}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bulk_calls_that_fill_their_places_leave_a_person_theirs() {
    let fake = Fake::default();
    let setup = Setup {
        app_places: 20,
        ..Setup::default()
    };
    let engine = Arc::new(served(&fake, setup).await);
    fake.answers(Answers::Never);
    let held: Vec<_> = (0..16)
        .map(|_| {
            let engine = Arc::clone(&engine);
            tokio::spawn(async move { send(&engine, click()).await })
        })
        .collect();
    assert!(
        within(LIMIT, || fake.calls().len() == 16).await,
        "{}",
        fake.calls().len()
    );
    assert_eq!(refused(&engine, click()).await.1, "QUEUE_FULL");
    let mut client = engine.client().await;
    let person = tokio::spawn(async move { client.segment_prompt(of_class("interactive")).await });
    assert!(
        within(LIMIT, || fake.calls().len() == 17).await,
        "the person's call was not taken"
    );
    person.abort();
    held.iter().for_each(tokio::task::JoinHandle::abort);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slow_segmenter_ends_the_call_at_its_deadline_and_keeps_nothing_else_waiting() {
    let fake = Fake::default();
    let engine = served(&fake, Setup::default()).await;
    fake.answers(Answers::Never);
    let deadline = Duration::from_secs(2);
    let started = Instant::now();
    let slow = out_of_time(async || {
        let mut client = engine.client().await;
        let mut request = app(click());
        request.set_timeout(deadline);
        client.segment_prompt(request).await
    });
    let meanwhile = async {
        assert!(within(LIMIT, || !fake.calls().is_empty()).await);
        detect_is_served(&engine).await;
    };
    let (status, ()) = tokio::join!(slow, meanwhile);
    assert_eq!(status.code(), Code::DeadlineExceeded);
    assert_eq!(refusal(&status).0, "DEADLINE");
    let stage = status_fact(&status, "stage");
    assert_eq!(stage.as_deref(), Some("segmenter"));
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
    let calls = fake.calls().len();
    assert!(
        within(LIMIT, || fake.dropped() == calls).await,
        "the job runs on"
    );
    assert_eq!(engine.held(), (0, 0));
}

fn status_fact(status: &Status, key: &str) -> Option<String> {
    use tonic_types::StatusExt;
    let info = status.get_details_error_info()?;
    info.metadata.get(key).cloned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_segmenter_that_dies_in_the_middle_is_not_ready_and_the_engine_goes_on() {
    let fake = Fake::default();
    let wire = Wire::to(fake.serve().await).await;
    let masks = remote(wire.addr);
    settled(&*masks, &MaskState::Ready("sam3".into())).await;
    let engine = over(masks.clone(), Setup::default()).await;
    fake.answers(Answers::Never);
    let dies = async {
        assert!(within(LIMIT, || !fake.calls().is_empty()).await);
        wire.cut();
    };
    let started = Instant::now();
    let (answer, ()) = tokio::join!(send(&engine, click()), dies);
    let status = answer.expect_err("the segmenter is gone");
    let (reason, _, retry) = refusal(&status);
    assert_eq!(
        (status.code(), reason.as_str()),
        (Code::Unavailable, "ENGINE_NOT_READY")
    );
    assert_eq!(retry, Some(Duration::from_secs(5)));
    // long before the 30 s of a call that sets no time
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
    detect_is_served(&engine).await;
    settled(&*masks, &MaskState::Unreachable).await;
    assert_eq!(refused(&engine, click()).await.1, "ENGINE_NOT_READY");
    assert_eq!(engine.held(), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_to_the_segmenter_ends_at_its_time_even_with_no_one_waiting_above() {
    let fake = Fake::default();
    let masks = remote(fake.serve().await);
    settled(&*masks, &MaskState::Ready("sam3".into())).await;
    fake.answers(Answers::Never);
    let ask = MaskAsk {
        square: vec![0; 3_048_192].into(),
        display: (4, 4),
        prompts: vec![MaskPrompt::Words {
            text: WORDS.to_owned(),
            most: 1,
            score_min: 0.5,
        }],
        want_runs: true,
        want_outlines: false,
        within: Duration::from_millis(500),
        class: TurnClass::Interactive,
    };
    let ended = tokio::time::timeout(Duration::from_secs(20), masks.shapes(ask)).await;
    let ended = ended.expect("the call has no time of its own");
    let refusal = ended.expect_err("never answered");
    assert_eq!(refusal.reason().as_str(), "DEADLINE");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn capabilities_reads_what_was_last_heard_and_calls_nobody() {
    let fake = Fake::default();
    let engine = served(&fake, Setup::default()).await;
    let (all, said) = capability(&engine).await;
    assert_eq!((said.served, said.reason.as_str()), (true, ""));
    let [model] = &said.models[..] else {
        panic!("one model: {said:?}")
    };
    assert_eq!(model.model.as_ref().expect("a name").name, "sam3");
    assert_eq!(model.executor(), pb::Executor::Sidecar);
    assert_eq!(model.state(), ModelState::Loaded);
    assert!(model.default_model);
    let analyze = all
        .tasks
        .iter()
        .find(|t| t.task() == Task::Analyze)
        .expect("Analyze");
    let listed = analyze.models.iter().filter_map(|m| m.model.as_ref());
    assert!(listed.map(|m| m.name.as_str()).all(|name| name != "sam3"));
    let asked = fake.states();
    let started = Instant::now();
    for _ in 0..40 {
        capability(&engine).await;
    }
    // the poll asks every two seconds, and nothing else does
    let polls = usize::try_from(started.elapsed().as_secs() / 2).expect("few") + 1;
    assert!(
        fake.states() - asked <= polls,
        "{} questions",
        fake.states() - asked
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_of_the_state_that_is_never_answered_does_not_stop_the_next() {
    let fake = Fake::default();
    fake.silent(1);
    let masks = remote(fake.serve().await);
    let ready = MaskState::Ready("sam3".into());
    let recovered = within(Duration::from_secs(20), || masks.state() == ready).await;
    assert!(
        recovered,
        "{:?} after {} questions",
        masks.state(),
        fake.states()
    );
    assert!(fake.states() >= 2);
}

/// A JPEG of `width x height` stored pixels with an EXIF orientation.
fn turned(width: usize, height: usize, orientation: u16) -> pb::ImageSource {
    let rgb = vec![90; width * height * 3];
    let jpeg = jpeg::encode(&rgb, width, height, false);
    let jpeg = jpeg::with_orientation(&jpeg, orientation);
    pb::ImageSource {
        source: Some(pb::image_source::Source::Content(jpeg.into())),
    }
}

/// Whether the pixel at the shares `(x, y)` is inside `mask`, read column by column as COCO writes it.
fn inside(mask: &pb::MaskRuns, x: f32, y: f32) -> bool {
    let (width, height) = (mask.width_px as u32, mask.height_px as u32);
    let at = (x * width as f32) as u32 * height + (y * height as f32) as u32;
    let mut end = 0;
    let run = mask.runs.iter().position(|run| {
        end += run;
        at < end
    });
    run.expect("the runs cover the picture") % 2 == 1
}

/// Points are of the picture as it is shown: for each orientation they reach the segmenter as they were
/// sent, beside the shown size, and the stand-in's mask lies where the point is.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn points_and_masks_are_of_the_displayed_picture_in_every_orientation() {
    let fake = Fake::default();
    let decodes = || Setup {
        decodes: true,
        ..Setup::default()
    };
    let engine = served(&fake, decodes()).await;
    let stands_in = Engine::with(Setup {
        masks: Some(Arc::new(StubMasks)),
        ..decodes()
    })
    .await;
    for orientation in 1..=8_u16 {
        let (width, height) = if orientation > 4 { (40, 96) } else { (96, 40) };
        let request = SegmentPromptRequest {
            image: Some(turned(96, 40, orientation)),
            ..ask(vec![shape(&[(0.15, 0.8)], &[])])
        };
        let answer = send(&engine, request.clone()).await.expect("an answer");
        let call = fake.calls().pop().expect("a call").request;
        let shown = (call.display_width_px, call.display_height_px);
        assert_eq!(shown, (width, height), "orientation {orientation}");
        let Some(prompt::Kind::Shape(sent)) = &call.prompts[0].kind else {
            panic!("a shape")
        };
        assert_eq!(
            sent.include,
            [seg::Point { x: 0.15, y: 0.8 }],
            "orientation {orientation}"
        );
        let image = answer.image.expect("an image");
        assert_eq!(
            (image.width_px, image.height_px),
            (width as i32, height as i32)
        );

        let answer = send(&stands_in, request).await.expect("an answer");
        let found = &answer.results[0].candidates[0];
        let mask = found.mask.as_ref().expect("a mask");
        assert_eq!(
            (mask.width_px, mask.height_px),
            (width as i32, height as i32)
        );
        assert!(
            inside(mask, 0.15, 0.8),
            "orientation {orientation}: the point"
        );
        for (x, y) in [(0.85, 0.8), (0.15, 0.2), (0.8, 0.15)] {
            assert!(!inside(mask, x, y), "orientation {orientation}: ({x}, {y})");
        }
    }
}

/// A picture with a side above the largest of a mask gets no mask, and everything else of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_side_above_the_largest_of_a_mask_is_refused_where_a_mask_is_wanted() {
    let fake = Fake::default();
    let decodes = Setup {
        decodes: true,
        ..Setup::default()
    };
    let engine = served(&fake, decodes).await;
    let wide = turned(20_000, 8, 1);
    let request = SegmentPromptRequest {
        image: Some(wide.clone()),
        ..click()
    };
    let (code, reason, field, _) = refused(&engine, request.clone()).await;
    assert_eq!(
        (code, reason.as_str(), field.as_str()),
        (Code::InvalidArgument, "IMAGE_TOO_LARGE", "image")
    );
    assert_eq!(fake.calls().len(), 0);
    let detect = pb::DetectRequest {
        image: Some(wide),
        ..pb::DetectRequest::default()
    };
    engine.detect(detect).await.expect("Detect takes it");
    // with no run lengths asked, the boxes and outlines are shares of the picture
    let outlines = SegmentPromptRequest {
        want_masks: false,
        ..request
    };
    let answer = send(&engine, outlines).await.expect("an answer");
    let image = answer.image.expect("an image");
    assert_eq!((image.width_px, image.height_px), (20_000, 8));
    let call = fake.calls().pop().expect("a call").request;
    assert_eq!((call.display_width_px, call.display_height_px), (16_384, 6));
    assert!(!call.want_runs);
    assert!(answer.results[0].candidates[0].mask.is_none());
}

#[path = "../large_jpeg_support/mod.rs"]
#[expect(
    dead_code,
    reason = "the photos are shared with the decode tests, which use the rest"
)]
mod jpeg;
