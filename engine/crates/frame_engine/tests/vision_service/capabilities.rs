//! `Capabilities` against the methods: what it says is served is answered, and nothing else.

use std::collections::BTreeMap;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{self as pb, CapabilitiesResponse, ModelState, Task};
use tonic::{Code, Status};

use crate::door_host::{PRODUCT, signed};
use crate::host::{
    ABSENT, CLASSIFIER, DETECTOR, Engine, LINES, LITTLE, PHOTO, READER, Setup, WORDS, app, bytes,
    reason,
};

async fn capabilities(engine: &Engine) -> CapabilitiesResponse {
    let mut client = engine.client().await;
    let answer = client.capabilities(app(pb::CapabilitiesRequest {})).await;
    answer.expect("an answer").into_inner()
}

/// How a method ended.
type Ended = (Task, Result<(), Status>);

/// How each method of a picture and one spec ends for a plain photo and its default spec.
async fn call_each_on_a_picture(engine: &Engine) -> Vec<Ended> {
    let mut client = engine.client().await;
    let mut ended = Vec::new();
    macro_rules! ask_image {
        ($task:ident, $method:ident, $request:ident) => {
            let message = pb::$request {
                image: Some(bytes(PHOTO)),
                ..pb::$request::default()
            };
            ended.push((Task::$task, client.$method(app(message)).await.map(drop)));
        };
    }
    ask_image!(Detect, detect, DetectRequest);
    ask_image!(Pose, pose, PoseRequest);
    ask_image!(Segment, segment, SegmentRequest);
    let words = pb::SegmentPromptRequest {
        image: Some(bytes(PHOTO)),
        prompts: vec![pb::Prompt {
            text: "a dog".to_owned(),
            ..pb::Prompt::default()
        }],
        ..pb::SegmentPromptRequest::default()
    };
    ended.push((
        Task::SegmentPrompt,
        client.segment_prompt(app(words)).await.map(drop),
    ));
    ask_image!(Oriented, oriented, OrientedRequest);
    ask_image!(Classify, classify, ClassifyRequest);
    ask_image!(Plates, plates, PlatesRequest);
    ask_image!(Faces, faces, FacesRequest);
    ask_image!(EmbedImage, embed_image, EmbedImageRequest);
    ended
}

/// How every method ends for a call it can answer.
async fn call_each(engine: &Engine) -> BTreeMap<Task, Result<(), Status>> {
    let mut client = engine.client().await;
    let mut ended = call_each_on_a_picture(engine).await;
    macro_rules! ask {
        ($task:ident, $method:ident, $message:expr) => {
            let message = app($message);
            ended.push((Task::$task, client.$method(message).await.map(drop)));
        };
    }
    ask!(
        Text,
        text,
        pb::TextRequest {
            images: vec![bytes(PHOTO)],
            ..pb::TextRequest::default()
        }
    );
    ask!(
        EmbedText,
        embed_text,
        pb::EmbedTextRequest {
            texts: vec!["a red car".to_owned()],
            ..pb::EmbedTextRequest::default()
        }
    );
    ask!(
        Score,
        score,
        pb::ScoreRequest {
            images: vec![bytes(PHOTO)],
            texts: vec!["a red car".to_owned()],
            ..pb::ScoreRequest::default()
        }
    );
    ask!(
        EmbedBoxes,
        embed_boxes,
        pb::EmbedBoxesRequest {
            image: Some(bytes(PHOTO)),
            spec: Some(pb::EmbedBoxesSpec {
                boxes: vec![pb::Box {
                    x1: 0.1,
                    y1: 0.1,
                    x2: 0.9,
                    y2: 0.9,
                }],
                ..pb::EmbedBoxesSpec::default()
            }),
            ..pb::EmbedBoxesRequest::default()
        }
    );
    ask!(
        Analyze,
        analyze,
        pb::AnalyzeRequest {
            image: Some(bytes(PHOTO)),
            detect: Some(pb::DetectSpec::default()),
            ..pb::AnalyzeRequest::default()
        }
    );
    ask!(
        AnalyzeVideo,
        analyze_video,
        tokio_stream::iter([pb::AnalyzeVideoRequest::default()])
    );
    ended.into_iter().collect()
}

/// Every task's word in `said` is how its method ended.
#[track_caller]
fn agree(said: &CapabilitiesResponse, ended: &BTreeMap<Task, Result<(), Status>>) {
    assert_eq!(said.tasks.len(), 15);
    for capability in &said.tasks {
        let task = capability.task();
        let ended = &ended[&task];
        assert_eq!(
            capability.served,
            ended.is_ok(),
            "{task:?}: {capability:?} and {ended:?}"
        );
        if let Err(status) = ended {
            assert_eq!(capability.reason, reason(status), "{task:?}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_is_served_exactly_when_its_method_answers() {
    let engine = Engine::start().await;
    let said = capabilities(&engine).await;
    let ended = call_each(&engine).await;
    agree(&said, &ended);
    let built: Vec<Task> = ended
        .iter()
        .filter(|(_, e)| e.is_ok())
        .map(|(t, _)| *t)
        .collect();
    let wanted = [
        Task::Detect,
        Task::Pose,
        Task::Classify,
        Task::Faces,
        Task::Text,
        Task::Plates,
        Task::EmbedImage,
        Task::EmbedBoxes,
        Task::EmbedText,
        Task::Score,
        Task::Analyze,
    ];
    assert_eq!(built.len(), wanted.len(), "{built:?}");
    assert!(wanted.iter().all(|task| built.contains(task)), "{built:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_without_its_model_or_turned_off_is_not_served_and_its_method_says_the_same() {
    let engine = Engine::with(Setup {
        env: &[("OP_FACES_ENABLED", "0"), ("YOLO_MODEL", ABSENT)],
        ..Setup::default()
    })
    .await;
    std::fs::remove_dir_all(engine.folder.path().join("models").join(CLASSIFIER))
        .expect("the classifier goes");
    let said = capabilities(&engine).await;
    let word = |task: Task| {
        let found = said
            .tasks
            .iter()
            .find(|t| t.task() == task)
            .expect("a task");
        (found.served, found.reason.as_str())
    };
    // another detector is installed: the task is served by name, and its default is missing
    assert_eq!(word(Task::Detect), (true, ""));
    assert_eq!(word(Task::Faces), (false, Reason::TaskDisabled.as_str()));
    let absent = (false, Reason::ModelNotInstalled.as_str());
    assert_eq!(word(Task::Classify), absent);
    let ended = call_each(&engine).await;
    for task in [Task::Faces, Task::Classify, Task::Detect] {
        let status = ended[&task].as_ref().expect_err("not served");
        let wanted = match task {
            Task::Faces => "TASK_DISABLED",
            _ => "MODEL_NOT_INSTALLED",
        };
        assert_eq!(reason(status), wanted, "{task:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_models_are_listed_as_they_are_now() {
    let engine = Engine::with(Setup {
        preload: DETECTOR,
        ..Setup::default()
    })
    .await;
    let said = capabilities(&engine).await;
    let of = |said: &CapabilitiesResponse, task: Task| {
        let found = said.tasks.iter().find(|t| t.task() == task);
        let models = found.expect("a task").models.iter();
        models
            .map(|m| (m.model.clone().expect("a name").name, m.state()))
            .collect::<Vec<_>>()
    };
    let state = |name: &str, state| (name.to_owned(), state);
    // a model without weights names no task, so it is in no list but as a default
    assert_eq!(
        of(&said, Task::Detect),
        [
            state(DETECTOR, ModelState::Loaded),
            state(LITTLE, ModelState::OnDemand)
        ]
    );
    assert_eq!(
        of(&said, Task::Classify),
        [state(CLASSIFIER, ModelState::OnDemand)]
    );
    let detect = said.tasks.iter().find(|t| t.task() == Task::Detect);
    let detector = &detect.expect("a task").models[0];
    assert_eq!(detector.class_names, ["person", "car", "dog"]);
    assert!(detector.default_model && detector.keypoint_names.is_empty());
    let pose = said.tasks.iter().find(|t| t.task() == Task::Pose);
    assert_eq!(pose.expect("a task").models[0].keypoint_names.len(), 17);
    // `Analyze` names each model once
    let mut every = of(&said, Task::Analyze);
    let count = every.len();
    every.sort_by(|a, b| a.0.cmp(&b.0));
    every.dedup_by(|a, b| a.0 == b.0);
    assert_eq!((every.len(), count > 5), (count, true));
    // the text of a picture by its two models, the methods over words by the towers
    let on_demand = ModelState::OnDemand;
    assert_eq!(
        of(&said, Task::Text),
        [state(LINES, on_demand), state(READER, on_demand)]
    );
    assert_eq!(of(&said, Task::EmbedText)[0], state(WORDS, on_demand));
    assert_eq!(of(&said, Task::Score), of(&said, Task::EmbedImage));
    let named = |name: &str| every.iter().any(|(model, _)| model == name);
    assert!(named(LINES) && !named(WORDS), "{every:?}");
    // one call loads the classifier, and the next answer says so
    let mut client = engine.client().await;
    let classify = pb::ClassifyRequest {
        image: Some(bytes(PHOTO)),
        ..pb::ClassifyRequest::default()
    };
    client.classify(app(classify)).await.expect("classes");
    let after = capabilities(&engine).await;
    assert_eq!(
        of(&after, Task::Classify),
        [state(CLASSIFIER, ModelState::Loaded)]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_limits_and_the_callers_rights_are_those_that_hold() {
    let engine = Engine::start().await;
    let said = capabilities(&engine).await;
    assert_eq!((said.contract_major, said.contract_minor), (1, 0));
    assert_eq!(said.engine_version, env!("CARGO_PKG_VERSION"));
    let limits = said.limits.expect("limits");
    // the engine's own message size, where it is under the task layer's
    assert_eq!(limits.max_message_bytes, 8 * 1024 * 1024);
    assert_eq!(limits.max_image_bytes, 15 * 512 * 1024);
    assert_eq!(limits.max_image_pixels, 1 << 30);
    assert_eq!(limits.max_detections, 300);
    // stated before the method is served, so that a client's prompts hold from the first day
    assert_eq!((limits.max_prompt_points, limits.max_prompt_boxes), (14, 0));
    let lists = (limits.max_text_images, limits.max_texts);
    assert_eq!((lists, limits.max_score_images), ((16, 256), 64));
    let most = |task: Task| {
        let found = said.tasks.iter().find(|t| t.task() == task);
        found.expect("a task").max_items
    };
    let text = (most(Task::Text), most(Task::EmbedText), most(Task::Score));
    assert_eq!(text, (16, 256, 64));
    let seconds = |d: Option<prost_types::Duration>| d.expect("a deadline").seconds;
    assert_eq!(seconds(limits.default_deadline), 30);
    assert_eq!(seconds(limits.max_deadline), 300);
    assert!(limits.image_formats.contains(&"jpeg".to_owned()));
    let caller = said.caller.expect("the caller");
    assert_eq!((&*caller.name, &*caller.max_queue_class), ("app", "bulk"));
    assert_eq!((caller.max_in_flight, caller.operator), (2, false));
    // `source` is a mount of the app, and this engine was given no such folder
    assert_eq!(caller.mounts, ["landing/open"]);
    let card = said.card.expect("a card");
    assert_eq!((&*card.name, card.memory_total_bytes), ("a card", 100));
    assert_eq!((card.memory_budget_bytes, card.memory_held_bytes), (60, 7));
    let mut client = engine.client().await;
    let product = client
        .capabilities(signed("product", PRODUCT, pb::CapabilitiesRequest {}))
        .await
        .expect("an answer")
        .into_inner()
        .caller
        .expect("the caller");
    assert_eq!((&*product.name, product.max_in_flight), ("product", 1));
    assert!(product.operator);
    let nobody = client.capabilities(pb::CapabilitiesRequest {}).await;
    assert_eq!(nobody.expect_err("no secret").code(), Code::Unauthenticated);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_spaces_are_those_whose_models_are_installed() {
    let engine = Engine::start().await;
    let said = capabilities(&engine).await;
    let names: Vec<&str> = said.spaces.iter().map(|s| s.name.as_str()).collect();
    assert!(
        names.contains(&said.default_image_space.as_str()),
        "{names:?}"
    );
    assert!(names.contains(&said.identity_space.as_str()), "{names:?}");
    assert!(names.contains(&"pe_core_l14_crop224_v1"), "{names:?}");
    assert!(!names.contains(&"mobileclip2_s2_v2"), "{names:?}");
    let revised = |s: &pb::VectorSpace| s.model.as_ref().is_some_and(|m| m.revision.len() == 64);
    assert!(said.spaces.iter().all(revised), "{:?}", said.spaces);
}
