//! Every built method over the stub: what is answered, and the plan the engine was sent for it.

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    self as pb, BoxFilter, BoxOrigin, ClassifySpec, Condition, DetectSpec, EmbedBoxesSpec,
    FacesSpec, Task, TaskState,
};
use op_vision_proto::v1beta1::{AnalyzeRequest, DetectRequest};

use crate::host::{
    CLASSIFIER, DETECTOR, Engine, KEY, LITTLE, PHOTO, POSE, Sent, Setup, app, bytes, key, refusal,
};

/// The stub's two boxes on its 96 by 64 frame, as a share of it.
const FOUND: [[f32; 4]; 2] = [[0.1, 0.1, 0.5, 0.6], [0.5, 0.3, 0.9, 0.9]];

fn a_box([x1, y1, x2, y2]: [f32; 4]) -> pb::Box {
    pb::Box { x1, y1, x2, y2 }
}

#[track_caller]
fn near(got: Option<pb::Box>, wanted: [f32; 4]) {
    let b = got.expect("a box");
    for (g, w) in [b.x1, b.y1, b.x2, b.y2].iter().zip(wanted) {
        assert!((g - w).abs() < 1e-5, "{b:?} is not {wanted:?}");
    }
}

fn origin(task: Task, index: i32) -> BoxOrigin {
    BoxOrigin {
        task: task.into(),
        index,
    }
}

fn outcomes(answer: &pb::AnalyzeResponse) -> Vec<(Task, TaskState, &str)> {
    let each = answer.outcomes.iter();
    each.map(|o| (o.task(), o.state(), o.reason.as_str()))
        .collect()
}

fn of_class(names: &[&str]) -> BoxFilter {
    BoxFilter {
        class_names: names.iter().map(|n| (*n).to_owned()).collect(),
        ..BoxFilter::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn detect_answers_names_and_never_a_class_number() {
    let engine = Engine::start().await;
    let answer = engine
        .detect(DetectRequest {
            client_ref: "mine".to_owned(),
            image: Some(bytes(PHOTO)),
            spec: None,
        })
        .await
        .expect("an answer");
    assert_eq!(answer.client_ref, "mine");
    let size = answer.image.expect("the size");
    assert_eq!((size.width_px, size.height_px), (96, 64));
    let result = answer.result.expect("a result");
    let model = result.model.expect("a model");
    assert_eq!((model.name.as_str(), model.revision.len()), (DETECTOR, 64));
    let names: Vec<&str> = result.detections.iter().map(|d| &*d.class_name).collect();
    assert_eq!(names, ["car", "dog"]);
    for (found, wanted) in result.detections.iter().zip(FOUND) {
        near(found.r#box, wanted);
        assert!((found.score - 0.9).abs() < 1e-6);
    }
    // the plan is the product's own
    let Sent { plan, boxes, .. } = engine.pipeline.last();
    assert_eq!((plan.branches, boxes), (vec!["detect".to_owned()], None));
    let sent = plan.detector.expect("a detector");
    assert_eq!((sent.model.as_str(), sent.input_size), (DETECTOR, 640));
    assert_eq!((sent.letterbox_fill, sent.suppression), (114, None));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_named_detector_runs_at_its_own_size_with_its_own_names() {
    let engine = Engine::start().await;
    let ask = |filter| DetectRequest {
        image: Some(bytes(PHOTO)),
        spec: Some(DetectSpec {
            model: LITTLE.to_owned(),
            filter,
        }),
        ..DetectRequest::default()
    };
    let filter = BoxFilter {
        score_min: Some(0.4),
        max_results: Some(1),
        class_names: vec!["hen".to_owned()],
        ..BoxFilter::default()
    };
    let result = engine.detect(ask(Some(filter))).await.expect("an answer");
    let found = result.result.expect("a result");
    // the stub finds a sheep first: the engine's own limit of one row would have lost the hen
    assert_eq!(found.detections.len(), 1);
    assert_eq!(found.detections[0].class_name, "hen");
    let sent = engine.pipeline.last().plan.detector.expect("a detector");
    assert_eq!((sent.model.as_str(), sent.input_size), (LITTLE, 320));
    let suppression = sent.suppression.expect("a floor");
    assert!((suppression.conf.expect("a floor") - 0.4).abs() < 1e-6);
    assert_eq!(suppression.max_det, None);
    // a name of the other detector is refused here
    let refused = engine
        .detect(ask(Some(of_class(&["car"]))))
        .await
        .expect_err("no such class");
    assert_eq!(
        refusal(&refused),
        (
            "CLASS_NAME_UNKNOWN".to_owned(),
            "spec.filter.class_names".to_owned(),
            None
        )
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_other_built_method_answers() {
    let engine = Engine::start().await;
    let mut client = engine.client().await;
    let pose = pb::PoseRequest {
        image: Some(bytes(PHOTO)),
        ..pb::PoseRequest::default()
    };
    let pose = client.pose(app(pose)).await.expect("pose").into_inner();
    let result = pose.result.expect("a result");
    assert_eq!(result.model.expect("a model").name, POSE);
    assert_eq!(engine.pipeline.last().plan.branches, ["pose"]);

    let faces = pb::FacesRequest {
        image: Some(bytes(PHOTO)),
        spec: Some(FacesSpec {
            identity_vectors: true,
            expressions: true,
            ..FacesSpec::default()
        }),
        ..pb::FacesRequest::default()
    };
    let faces = client.faces(app(faces)).await.expect("faces").into_inner();
    let result = faces.result.expect("a result");
    assert_eq!((result.faces.len(), result.models.len()), (2, 4));
    let space = result.identity_space.expect("a space");
    assert_eq!(space.dimension, 512);
    assert_eq!(
        space.model.expect("a model").name,
        "arcface_w600k_r50_uint8"
    );
    assert!(result.faces.iter().all(|f| f.identity.is_some()));
    assert!(result.faces.iter().all(|f| f.expressions.is_some()));
    let branches = engine.pipeline.last().plan.branches;
    assert_eq!(branches, ["faces", "face_embed", "expressions"]);

    let image = pb::EmbedImageRequest {
        image: Some(bytes(PHOTO)),
        ..pb::EmbedImageRequest::default()
    };
    let image = client.embed_image(app(image)).await.expect("a vector");
    let result = image.into_inner().result.expect("a result");
    assert_eq!(result.space.expect("a space").name, "pe_core_l14_336_v1");
    assert_eq!(result.vector.expect("a vector").values.len(), 1024);
    let embed = engine.pipeline.last().plan.embed.expect("an encoder");
    assert_eq!(
        (embed.model.as_str(), embed.size),
        ("pe_image_encoder", 336)
    );

    let own = [[0.2, 0.2, 0.4, 0.4], [-0.5, 0.0, 1.5, 1.0]];
    let boxes = pb::EmbedBoxesRequest {
        image: Some(bytes(PHOTO)),
        spec: Some(EmbedBoxesSpec {
            space: String::new(),
            boxes: own.map(a_box).to_vec(),
        }),
        ..pb::EmbedBoxesRequest::default()
    };
    let boxes = client.embed_boxes(app(boxes)).await.expect("vectors");
    let result = boxes.into_inner().result.expect("a result");
    assert_eq!(result.vectors.len(), 2);
    near(result.vectors[0].r#box, own[0]);
    near(result.vectors[1].r#box, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(result.vectors[1].origin, Some(origin(Task::Unspecified, 1)));
    let Sent { plan, boxes, .. } = engine.pipeline.last();
    assert_eq!(boxes.expect("boxes").len(), 2);
    let crop = plan.crop_embed.expect("a crop encoder");
    assert_eq!((crop.size, crop.batch, crop.fill), (224, 32, 128));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn classify_is_about_the_picture_or_about_boxes() {
    let engine = Engine::start().await;
    let mut client = engine.client().await;
    let mut classify = async |spec| {
        let request = pb::ClassifyRequest {
            image: Some(bytes(PHOTO)),
            spec,
            ..pb::ClassifyRequest::default()
        };
        let answer = client.classify(app(request)).await.expect("classes");
        answer.into_inner().result.expect("a result")
    };
    let whole = classify(None).await;
    assert_eq!(whole.model.expect("a model").name, CLASSIFIER);
    let [region] = &whole.regions[..] else {
        panic!("one picture: {:?}", whole.regions);
    };
    assert_eq!((region.r#box, &region.origin), (None, &None));
    assert!(region.classified);
    let names: Vec<&str> = region.classes.iter().map(|c| &*c.class_name).collect();
    assert_eq!(names, ["cat"]);
    let Sent { plan, boxes, .. } = engine.pipeline.last();
    assert_eq!(boxes, Some(vec![[0.0, 0.0, 1.0, 1.0]]));
    // the batch the model takes, not the product's 32
    assert_eq!(plan.crop_classify.expect("a classifier").batch, 8);

    let spec = ClassifySpec {
        top_k: 2,
        boxes: vec![a_box([0.1, 0.1, 0.3, 0.3])],
        ..ClassifySpec::default()
    };
    let boxed = classify(Some(spec)).await;
    near(boxed.regions[0].r#box, [0.1, 0.1, 0.3, 0.3]);
    assert_eq!(boxed.regions[0].origin, Some(origin(Task::Unspecified, 0)));
    assert_eq!(boxed.regions[0].classes.len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_photo_by_key_is_answered_as_the_same_bytes_are() {
    let engine = Engine::start().await;
    let ask = |image| AnalyzeRequest {
        image: Some(image),
        detect: Some(DetectSpec::default()),
        faces: Some(FacesSpec::default()),
        embed_image: Some(pb::EmbedImageSpec::default()),
        embed_boxes: Some(EmbedBoxesSpec::default()),
        ..AnalyzeRequest::default()
    };
    let by_bytes = engine.analyze(ask(bytes(PHOTO))).await.expect("bytes");
    let by_key = engine
        .analyze(ask(key(KEY, PHOTO.len())))
        .await
        .expect("a key");
    assert_eq!(by_key, by_bytes);
    // the size is the claim: a file that has changed is not the one that was named
    let changed = engine
        .detect(DetectRequest {
            image: Some(key(KEY, PHOTO.len() + 1)),
            ..DetectRequest::default()
        })
        .await
        .expect_err("another file");
    let (reason, field, _) = refusal(&changed);
    assert_eq!((&*reason, &*field), ("SOURCE_CHANGED", "image"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn analyze_runs_every_task_from_one_photo() {
    let engine = Engine::start().await;
    let answer = engine
        .analyze(AnalyzeRequest {
            image: Some(bytes(PHOTO)),
            detect: Some(DetectSpec {
                filter: Some(of_class(&["dog"])),
                ..DetectSpec::default()
            }),
            pose: Some(pb::PoseSpec::default()),
            classify: Some(ClassifySpec::default()),
            faces: Some(FacesSpec::default()),
            embed_image: Some(pb::EmbedImageSpec::default()),
            embed_boxes: Some(EmbedBoxesSpec::default()),
            ..AnalyzeRequest::default()
        })
        .await
        .expect("an answer");
    assert_eq!(engine.pipeline.photos(), 1);
    let ok = |task| (task, TaskState::Ok, "");
    let all = [
        Task::Detect,
        Task::Pose,
        Task::Classify,
        Task::Faces,
        Task::EmbedImage,
        Task::EmbedBoxes,
    ];
    assert_eq!(outcomes(&answer), all.map(ok));
    // the engine cut a crop of the car too; the answer has the dog alone, from the second row
    let found = answer.detect.expect("detections").detections;
    assert_eq!(found.len(), 1);
    let vectors = answer.embed_boxes.expect("vectors").vectors;
    let [vector] = &vectors[..] else {
        panic!("one box: {}", vectors.len());
    };
    near(vector.r#box, FOUND[1]);
    assert_eq!(vector.origin, Some(origin(Task::Detect, 0)));
    // the stub's second vector begins with a negative value, its first with a positive one
    assert!(vector.vector.as_ref().expect("values").values[0] < 0.0);
    let regions = answer.classify.expect("classes").regions;
    assert_eq!(regions.len(), 1);
    near(regions[0].r#box, FOUND[1]);
    let Sent { plan, boxes, .. } = engine.pipeline.last();
    assert_eq!(boxes, None);
    let classes = plan.embed_classes.expect("a class list");
    assert_eq!(classes.into_iter().collect::<Vec<_>>(), [2]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_task_leaves_the_others_whole() {
    let engine = Engine::start().await;
    let ask = || AnalyzeRequest {
        image: Some(bytes(PHOTO)),
        detect: Some(DetectSpec::default()),
        faces: Some(FacesSpec::default()),
        embed_boxes: Some(EmbedBoxesSpec::default()),
        ..AnalyzeRequest::default()
    };
    let whole = engine.analyze(ask()).await.expect("an answer");
    engine.pipeline.fail("faces");
    let part = engine.analyze(ask()).await.expect("an answer");
    let failed = (Task::Faces, TaskState::Failed, "MODEL_ERROR");
    assert_eq!(outcomes(&part)[1], failed);
    assert_eq!(part.faces, None);
    assert_eq!(
        (&part.detect, &part.embed_boxes),
        (&whole.detect, &whole.embed_boxes)
    );
    // what feeds from a failed task has no source, and says so
    engine.pipeline.fail("detect");
    let part = engine.analyze(ask()).await.expect("an answer");
    assert_eq!(
        outcomes(&part),
        [
            (Task::Detect, TaskState::Failed, "MODEL_ERROR"),
            (Task::Faces, TaskState::Ok, ""),
            (Task::EmbedBoxes, TaskState::Failed, "DEPENDENCY_FAILED"),
        ]
    );
    assert_eq!(part.faces, whole.faces);
    // alone, the same failure is the refusal of the call
    let alone = engine
        .detect(DetectRequest {
            image: Some(bytes(PHOTO)),
            ..DetectRequest::default()
        })
        .await
        .expect_err("it failed");
    assert_eq!(refusal(&alone).0, "MODEL_ERROR");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_condition_that_does_not_hold_skips_its_task() {
    let engine = Engine::start().await;
    let ask = |class: &str| AnalyzeRequest {
        image: Some(bytes(PHOTO)),
        detect: Some(DetectSpec {
            // the rows a condition looks at are those that are answered: no car
            filter: Some(of_class(&["dog"])),
            ..DetectSpec::default()
        }),
        faces: Some(FacesSpec::default()),
        embed_image: Some(pb::EmbedImageSpec::default()),
        conditions: [Task::Faces, Task::EmbedImage]
            .map(|task| Condition {
                task: task.into(),
                class_names: vec![class.to_owned()],
            })
            .into(),
        ..AnalyzeRequest::default()
    };
    let held = engine.analyze(ask("dog")).await.expect("an answer");
    assert!(held.faces.is_some() && held.embed_image.is_some());
    assert_eq!(engine.pipeline.last().plan.if_detected["faces"], [2]);
    let skipped = engine.analyze(ask("car")).await.expect("an answer");
    assert_eq!((&skipped.faces, &skipped.embed_image), (&None, &None));
    let states: Vec<_> = outcomes(&skipped).into_iter().map(|o| (o.1, o.2)).collect();
    let skip = (TaskState::Skipped, "");
    assert_eq!(states, [(TaskState::Ok, ""), skip, skip]);
    let unknown = engine.analyze(ask("cat")).await.expect_err("no such class");
    let (reason, field, _) = refusal(&unknown);
    assert_eq!(reason, "CLASS_NAME_UNKNOWN");
    assert_eq!(field, "conditions.class_names");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn faces_that_are_off_are_disabled_and_run_nothing() {
    let engine = Engine::with(Setup {
        env: &[("OP_FACES_ENABLED", "false")],
        ..Setup::default()
    })
    .await;
    let answer = engine
        .analyze(AnalyzeRequest {
            image: Some(bytes(PHOTO)),
            faces: Some(FacesSpec::default()),
            ..AnalyzeRequest::default()
        })
        .await
        .expect("an answer");
    let off = (
        Task::Faces,
        TaskState::Disabled,
        Reason::TaskDisabled.as_str(),
    );
    assert_eq!(outcomes(&answer), [off]);
    assert_eq!((answer.image, engine.pipeline.photos()), (None, 0));
}
