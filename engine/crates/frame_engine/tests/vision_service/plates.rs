//! Number plates over the stub, which puts one low in every box it searches: where they are looked for,
//! whose vehicle each names, and how the task ends when it gives nothing.

use frame_engine::wire::plan::PlateSearch;
use std::path::Path;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    self as pb, AnalyzeRequest, BoxFilter, BoxOrigin, Condition, DetectSpec, PlatesRequest,
    PlatesSpec, Task, TaskState,
};
use tonic::{Code, Status};

use crate::door_host::Process;
use crate::host::{Engine, PHOTO, PLATE_DETECTOR, PLATE_READER, Sent, Setup, app, bytes, refusal};

/// The stub's car and dog, and the plate it puts on each.
const CAR: [f64; 4] = [0.1, 0.1, 0.5, 0.6];
const ON_CAR: [f32; 4] = [0.22, 0.45, 0.38, 0.55];
const ON_DOG: [f32; 4] = [0.62, 0.72, 0.78, 0.84];

fn of_classes(names: &[&str]) -> PlatesSpec {
    PlatesSpec {
        vehicle_classes: names.iter().map(|n| (*n).to_owned()).collect(),
        ..PlatesSpec::default()
    }
}

fn in_boxes(boxes: &[[f32; 4]]) -> PlatesSpec {
    let a_box = |&[x1, y1, x2, y2]: &[f32; 4]| pb::Box { x1, y1, x2, y2 };
    PlatesSpec {
        vehicle_boxes: boxes.iter().map(a_box).collect(),
        ..PlatesSpec::default()
    }
}

fn detecting(names: &[&str], max_results: Option<i32>) -> DetectSpec {
    DetectSpec {
        filter: Some(BoxFilter {
            class_names: names.iter().map(|n| (*n).to_owned()).collect(),
            max_results,
            ..BoxFilter::default()
        }),
        ..DetectSpec::default()
    }
}

fn ask(detect: Option<DetectSpec>, plates: PlatesSpec) -> AnalyzeRequest {
    AnalyzeRequest {
        image: Some(bytes(PHOTO)),
        detect,
        plates: Some(plates),
        ..AnalyzeRequest::default()
    }
}

async fn plates(engine: &Engine, spec: Option<PlatesSpec>) -> Result<pb::PlatesResult, Status> {
    let request = PlatesRequest {
        image: Some(bytes(PHOTO)),
        spec,
        ..PlatesRequest::default()
    };
    let answer = engine.client().await.plates(app(request)).await?;
    Ok(answer.into_inner().result.expect("a result"))
}

fn origin(task: Task, index: i32) -> BoxOrigin {
    BoxOrigin {
        task: task.into(),
        index,
    }
}

/// Each plate's vehicle and box.
#[track_caller]
fn hold(result: &pb::PlatesResult, wanted: &[(Option<BoxOrigin>, [f32; 4])]) {
    assert_eq!(result.plates.len(), wanted.len(), "{:?}", result.plates);
    for (plate, (vehicle, area)) in result.plates.iter().zip(wanted) {
        assert_eq!(plate.vehicle, *vehicle);
        let b = plate.r#box.expect("a box");
        for (g, w) in [b.x1, b.y1, b.x2, b.y2].iter().zip(area) {
            assert!((g - w).abs() < 1e-5, "{b:?} is not {area:?}");
        }
    }
}

fn ended(answer: &pb::AnalyzeResponse, task: Task) -> (TaskState, &str) {
    let found = answer.outcomes.iter().find(|o| o.task() == task);
    let outcome = found.expect("an outcome");
    (outcome.state(), &outcome.reason)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_are_the_products_search_of_the_whole_picture() {
    let engine = Engine::start().await;
    let result = plates(&engine, None).await.expect("plates");
    hold(&result, &[(None, [0.3, 0.7, 0.7, 0.9])]);
    let plate = &result.plates[0];
    assert_eq!((&*plate.text, plate.score), ("STUB0", 0.75));
    assert!((plate.detector_score - 0.9).abs() < 1e-6 && !result.truncated);
    let models: Vec<&str> = result.models.iter().map(|m| &*m.name).collect();
    assert_eq!(models, [PLATE_DETECTOR, PLATE_READER]);
    // no branch of the protocol runs: the plates are beside them, with the numbers of
    // `src/config/library_plates.py`
    let Sent { plan, boxes, .. } = engine.pipeline.last();
    assert_eq!((plan.branches.len(), boxes), (0, None));
    let sent = plan.plates.expect("plates");
    assert_eq!(
        (sent.inside, sent.if_detected),
        (PlateSearch::WholeFrame, None)
    );
    assert_eq!(
        (sent.detector.input_size, sent.detector.confidence_floor),
        (640, 0.5022)
    );
    assert_eq!((sent.reader.width, sent.reader.height), (128, 64));
    assert_eq!((sent.rules.per_vehicle, sent.rules.read_per_photo), (2, 16));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_are_searched_in_the_boxes_of_the_call() {
    let engine = Engine::start().await;
    // the second reaches over the edge: what is searched is its part in the picture
    let own = in_boxes(&[[0.1, 0.1, 0.5, 0.6], [0.5, 0.3, 1.5, 0.9]]);
    let result = plates(&engine, Some(own.clone())).await.expect("plates");
    let given = |index| Some(origin(Task::Unspecified, index));
    let wanted = [(given(0), ON_CAR), (given(1), [0.65, 0.72, 0.85, 0.84])];
    hold(&result, &wanted);
    // a detector beside them changes nothing: these boxes are not the crops' one list
    let beside = ask(Some(DetectSpec::default()), own);
    let answer = engine.analyze(beside).await.expect("an answer");
    hold(&answer.plates.expect("plates"), &wanted);
    let Sent { plan, boxes, .. } = engine.pipeline.last();
    assert_eq!((plan.branches, boxes), (vec!["detect".to_owned()], None));
    let PlateSearch::Boxes(searched) = plan.plates.expect("plates").inside else {
        panic!("the boxes of the call");
    };
    for (got, wanted) in searched[0].iter().zip(CAR) {
        assert!((got - wanted).abs() < 1e-6);
    }
    assert_eq!((searched.len(), searched[1][2]), (2, 1.0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_of_named_classes_name_the_answered_detection() {
    let engine = Engine::start().await;
    let row = |index| Some(origin(Task::Detect, index));
    let plates_of = async |detect, classes: &[&str]| {
        let answer = engine.analyze(ask(Some(detect), of_classes(classes)));
        answer.await.expect("an answer").plates.expect("plates")
    };
    let both = plates_of(DetectSpec::default(), &["car", "dog"]).await;
    hold(&both, &[(row(0), ON_CAR), (row(1), ON_DOG)]);
    let dog = plates_of(DetectSpec::default(), &["dog"]).await;
    hold(&dog, &[(row(1), ON_DOG)]);
    // the dog is the engine's second row and the first that is answered
    let filtered = plates_of(detecting(&["dog"], None), &["car", "dog"]).await;
    hold(&filtered, &[(row(0), ON_DOG)]);
    // a detection the limit leaves out has no place in the answer, nor has its plate
    let first = plates_of(detecting(&["car", "dog"], Some(1)), &["car", "dog"]).await;
    hold(&first, &[(row(0), ON_CAR)]);
    let none = plates_of(DetectSpec::default(), &["person"]).await;
    hold(&none, &[]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_that_fail_leave_the_rest_and_say_why() {
    let engine = Engine::start().await;
    let detect = || Some(DetectSpec::default());
    engine.pipeline.fail("plates");
    let answer = engine.analyze(ask(detect(), of_classes(&["car"]))).await;
    let answer = answer.expect("an answer");
    assert!(answer.detect.is_some() && answer.plates.is_none());
    let model_error = (TaskState::Failed, "MODEL_ERROR");
    assert_eq!(ended(&answer, Task::Plates), model_error);
    let alone = plates(&engine, None).await.expect_err("no plates");
    assert_eq!(refusal(&alone).0, "MODEL_ERROR");

    engine.pipeline.fail("detect");
    let by_class = engine.analyze(ask(detect(), of_classes(&["car"]))).await;
    let starved = (TaskState::Failed, "DEPENDENCY_FAILED");
    let by_class = by_class.expect("an answer");
    assert_eq!(ended(&by_class, Task::Plates), starved);
    let whole = engine.analyze(ask(detect(), PlatesSpec::default())).await;
    let whole = whole.expect("an answer");
    assert_eq!(ended(&whole, Task::Plates), (TaskState::Ok, ""));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_wait_for_their_condition() {
    let engine = Engine::start().await;
    let when = async |class: &str| {
        let mut request = ask(Some(detecting(&["dog"], None)), PlatesSpec::default());
        request.conditions = vec![Condition {
            task: Task::Plates.into(),
            class_names: vec![class.to_owned()],
        }];
        engine.analyze(request).await.expect("an answer")
    };
    let held = when("dog").await;
    hold(
        &held.plates.expect("plates"),
        &[(None, [0.3, 0.7, 0.7, 0.9])],
    );
    let sent = engine.pipeline.last().plan.plates.expect("plates");
    assert_eq!(sent.if_detected, Some([2].into()));
    let skipped = when("car").await;
    assert_eq!(ended(&skipped, Task::Plates), (TaskState::Skipped, ""));
    assert!(skipped.plates.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_without_a_place_to_look_are_refused_before_a_photo_is_run() {
    let engine = Engine::start().await;
    let malformed = Reason::RequestMalformed.as_str();
    let alone = plates(&engine, Some(of_classes(&["car"]))).await;
    let (reason, field, _) = refusal(&alone.expect_err("no detector in Plates"));
    assert_eq!((&*reason, &*field), (malformed, "spec.vehicle_classes"));
    let upside_down = plates(&engine, Some(in_boxes(&[[0.1, 0.9, 0.5, 0.6]]))).await;
    let (reason, field, _) = refusal(&upside_down.expect_err("no box"));
    assert_eq!((&*reason, &*field), (malformed, "spec.vehicle_boxes"));
    let unknown = Reason::ClassNameUnknown.as_str();
    for (request, wanted, at) in [
        (
            ask(None, of_classes(&["car"])),
            malformed,
            "plates.vehicle_classes",
        ),
        (
            ask(Some(DetectSpec::default()), of_classes(&["car", "tram"])),
            unknown,
            "plates.vehicle_classes",
        ),
        (
            ask(
                Some(DetectSpec::default()),
                in_boxes(&[[0.1, f32::NAN, 0.5, 0.6]]),
            ),
            malformed,
            "plates.vehicle_boxes",
        ),
    ] {
        let (reason, field, _) = refusal(&engine.analyze(request).await.expect_err(at));
        assert_eq!((&*reason, &*field), (wanted, at));
    }
    assert_eq!((engine.pipeline.photos(), engine.held()), (0, (0, 0)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_need_both_of_their_models() {
    for absent in [PLATE_DETECTOR, PLATE_READER] {
        let engine = Engine::start().await;
        let folder = engine.folder.path().join("models").join(absent);
        std::fs::remove_dir_all(folder).expect("the model goes");
        let missing = Reason::ModelNotInstalled.as_str();
        let mut client = engine.client().await;
        let said = client.capabilities(app(pb::CapabilitiesRequest {}));
        let said = said.await.expect("an answer").into_inner();
        let task = said.tasks.iter().find(|t| t.task() == Task::Plates);
        let task = task.expect("a task");
        assert_eq!((task.served, &*task.reason), (false, missing));
        let refused = plates(&engine, None).await.expect_err("no model");
        assert_eq!(refusal(&refused).0, missing);
        let part = engine.analyze(ask(Some(DetectSpec::default()), of_classes(&["car"])));
        let part = part.await.expect("an answer");
        assert!(part.detect.is_some());
        assert_eq!(ended(&part, Task::Plates), (TaskState::Disabled, missing));
    }
}

async fn under(env: &'static [(&'static str, &'static str)]) -> Engine {
    Engine::with(Setup {
        env,
        ..Setup::default()
    })
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_the_deployment_turns_off_are_disabled_and_run_nothing() {
    let engine = under(&[("OP_PLATE_TEXT_MAX_MODE", "Off")]).await;
    let off = Reason::TaskDisabled.as_str();
    let mut client = engine.client().await;
    let said = client.capabilities(app(pb::CapabilitiesRequest {}));
    let said = said.await.expect("an answer").into_inner();
    let task = |wanted: Task| {
        let found = said.tasks.iter().find(|t| t.task() == wanted);
        found.expect("a task")
    };
    let told = task(Task::Plates);
    assert_eq!((told.served, &*told.reason), (false, off));
    let states: Vec<_> = told.models.iter().map(pb::ModelCapability::state).collect();
    assert_eq!(states, [pb::ModelState::Off; 2]);
    let whole = &task(Task::Analyze).models;
    let named = |m: &pb::ModelCapability| m.model.as_ref().is_some_and(|m| m.name == PLATE_READER);
    assert!(!whole.iter().any(named));
    // the text of a picture is another task
    assert!(task(Task::Text).served);

    let refused = plates(&engine, None).await.expect_err("off");
    assert_eq!(
        (refused.code(), &*refusal(&refused).0),
        (Code::FailedPrecondition, off)
    );
    let alone = engine.analyze(ask(None, PlatesSpec::default())).await;
    let alone = alone.expect("an answer");
    assert_eq!(ended(&alone, Task::Plates), (TaskState::Disabled, off));
    assert_eq!(engine.pipeline.photos(), 0);
    let beside = ask(Some(DetectSpec::default()), of_classes(&["car"]));
    let beside = engine.analyze(beside).await.expect("an answer");
    assert_eq!(ended(&beside, Task::Plates), (TaskState::Disabled, off));
    assert!(beside.detect.is_some() && beside.plates.is_none());
    assert_eq!(engine.pipeline.last().plan.plates, None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plates_are_read_where_the_deployment_sets_nothing_else() {
    let modes: [&'static [_]; 3] = [
        &[("OP_PLATE_TEXT_MAX_MODE", "raw")],
        &[("OP_PLATE_TEXT_MAX_MODE", " RAW ")],
        &[("OP_PLATE_TEXT_MAX_MODE", "")],
    ];
    for set in modes {
        let engine = under(set).await;
        let result = plates(&engine, None).await;
        assert_eq!(result.expect("an answer").plates.len(), 1, "{set:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unknown_plate_mode_ends_the_start() {
    let folder = tempfile::tempdir().expect("a folder");
    for (mode, starts) in [("keyed", false), ("true", false), ("raw", true)] {
        let set = [("OP_PLATE_TEXT_MAX_MODE", Path::new(mode))];
        let mut process = Process::start(folder.path(), &set);
        let addr = process.addr;
        assert_eq!(process.listens(addr).await, starts, "{}", process.log());
        let why = format!("OP_PLATE_TEXT_MAX_MODE=\"{mode}\" is not one of off, raw");
        assert_eq!(process.log().contains(&why), !starts, "{}", process.log());
        assert_eq!(process.lives(), starts, "{mode}");
    }
}
