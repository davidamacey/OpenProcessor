//! `EmbedText` and `Score`.

use std::time::Duration;

use op_vision_proto::v1beta1::{
    self as pb, EmbedImageSpec, EmbedTextRequest, ImageSource, ItemState, ScoreRequest,
};
use tonic::{Code, Status};

use crate::door_host::{LIMIT, PRODUCT, signed, within};
use crate::host::{Engine, KEY, PHOTO, app, bytes, key, out_of_time, reason, refusal};

/// The space of boxes alone: words are in it, whole pictures are not.
const BOXES: &str = "pe_core_l14_crop224_v1";

fn words(texts: &[&str]) -> EmbedTextRequest {
    EmbedTextRequest {
        texts: texts.iter().map(|text| (*text).to_owned()).collect(),
        ..EmbedTextRequest::default()
    }
}

fn many(count: usize) -> EmbedTextRequest {
    EmbedTextRequest {
        texts: (0..count).map(|n| format!("thing number {n}")).collect(),
        ..EmbedTextRequest::default()
    }
}

async fn embed(
    engine: &Engine,
    request: EmbedTextRequest,
) -> Result<pb::EmbedTextResponse, Status> {
    let mut client = engine.client().await;
    let answer = client.embed_text(app(request)).await;
    answer.map(tonic::Response::into_inner)
}

async fn score(engine: &Engine, request: ScoreRequest) -> Result<pb::ScoreResponse, Status> {
    let mut client = engine.client().await;
    let answer = client.score(app(request)).await;
    answer.map(tonic::Response::into_inner)
}

fn values(vector: &pb::TextVector) -> &[f32] {
    &vector.vector.as_ref().expect("a vector").values
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn words_get_the_same_vectors_alone_and_in_a_list_and_each_has_length_one() {
    let engine = Engine::start().await;
    let list = embed(&engine, many(64)).await.expect("vectors");
    assert_eq!(list.vectors.len(), 64);
    for (text, vector) in many(64).texts.into_iter().zip(&list.vectors) {
        let alone = EmbedTextRequest {
            texts: vec![text],
            ..EmbedTextRequest::default()
        };
        let alone = embed(&engine, alone).await.expect("a vector");
        assert_eq!(alone.vectors, std::slice::from_ref(vector));
        assert_eq!(alone.space, list.space);
        let length = dot(values(vector), values(vector)).sqrt();
        assert!((length - 1.0).abs() < 1e-6, "{length}");
        assert!(!vector.truncated);
    }
    // the rows of a call are those of its texts, in their order
    let distinct = |n: usize| list.vectors[..n].iter().any(|v| *v != list.vectors[n]);
    assert!((1..64).all(distinct));
    let space = list.space.expect("a space");
    assert_eq!(space.dimension, 1024);
    assert_eq!(values(&list.vectors[0]).len(), 1024);
    // a word's vector and a picture's say they may be compared: one name, one revision
    let picture = pb::EmbedImageRequest {
        image: Some(bytes(PHOTO)),
        ..pb::EmbedImageRequest::default()
    };
    let mut client = engine.client().await;
    let picture = client.embed_image(app(picture)).await.expect("a vector");
    let picture = picture.into_inner().result.expect("a result");
    assert_eq!(picture.space, Some(space));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_callers_take_turns_at_the_text_tower() {
    let engine = Engine::start().await;
    let held = engine.pipeline.hold_tensors().await;
    let mut first = engine.client().await;
    let mut second = engine.client().await;
    let first = tokio::spawn(async move { first.embed_text(app(many(32))).await });
    let second = tokio::spawn(async move {
        let request = signed("product", PRODUCT, many(32));
        second.embed_text(request).await
    });
    assert!(within(LIMIT, || engine.pipeline.tensor_calls() == 2).await);
    drop(held);
    first.await.expect("joined").expect("vectors");
    second.await.expect("joined").expect("vectors");
    let calls = engine.pipeline.tensors();
    // the tower's own batch of 8 rows
    assert_eq!(calls.iter().map(|c| c.rows).collect::<Vec<_>>(), [8; 8]);
    // each call is queued as its caller's, and neither caller runs two in a row
    assert!(calls.iter().all(|call| call.owner.is_some()));
    assert!(
        calls.windows(2).all(|two| two[0].owner != two[1].owner),
        "{calls:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_text_over_the_limit_is_refused_before_anything_reads_it() {
    let engine = Engine::start().await;
    let long = "a ".repeat(1025);
    let status = embed(&engine, words(&["a car", &long])).await;
    let status = status.expect_err("too long");
    assert_eq!(refusal(&status).0, "REQUEST_MALFORMED");
    let scored = ScoreRequest {
        images: vec![bytes(PHOTO)],
        texts: vec![long.clone()],
        ..ScoreRequest::default()
    };
    let status = score(&engine, scored).await.expect_err("too long");
    assert_eq!(refusal(&status).0, "REQUEST_MALFORMED");
    assert_eq!(engine.vision.texts_tokenized(), 0);
    assert_eq!(engine.pipeline.photos(), 0);
    // at the limit it is read, and cut to what the tower takes
    let answer = embed(&engine, words(&[&long[..2048], "a car"])).await;
    let cut: Vec<bool> = answer
        .expect("vectors")
        .vectors
        .iter()
        .map(|v| v.truncated)
        .collect();
    assert_eq!(cut, [true, false]);
    assert_eq!(engine.vision.texts_tokenized(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_cannot_be_compared_is_refused() {
    let engine = Engine::start().await;
    for texts in [&[][..], &["a car", "  \n"], &[""]] {
        let status = embed(&engine, words(texts)).await.expect_err("no text");
        let (word, field, _) = refusal(&status);
        assert_eq!(
            (&*word, &*field),
            ("REQUEST_MALFORMED", "texts"),
            "{texts:?}"
        );
    }
    let of = |space: &str| EmbedTextRequest {
        space: space.to_owned(),
        ..words(&["a car"])
    };
    for unknown in ["no_such_space", "arcface_w600k_r50_v1"] {
        let status = embed(&engine, of(unknown)).await.expect_err("no space");
        let (word, field, _) = refusal(&status);
        assert_eq!((&*word, &*field), ("SPACE_UNKNOWN", "space"), "{unknown}");
    }
    // a space whose models are not installed
    let status = embed(&engine, of("mobileclip2_s2_v2")).await;
    assert_eq!(
        reason(&status.expect_err("no tower")),
        "MODEL_NOT_INSTALLED"
    );
    let boxes = embed(&engine, of(BOXES)).await.expect("words for boxes");
    assert_eq!(boxes.space.expect("a space").name, BOXES);

    let scored = |images: Vec<ImageSource>, space: &str| ScoreRequest {
        images,
        texts: vec!["a car".to_owned()],
        space: space.to_owned(),
        ..ScoreRequest::default()
    };
    let status = score(&engine, scored(Vec::new(), "")).await;
    let (word, field, _) = refusal(&status.expect_err("no picture"));
    assert_eq!((&*word, &*field), ("REQUEST_MALFORMED", "images"));
    let status = score(&engine, scored(vec![bytes(PHOTO)], BOXES)).await;
    let (word, field, _) = refusal(&status.expect_err("no whole picture in it"));
    assert_eq!((&*word, &*field), ("SPACE_UNKNOWN", "space"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_score_is_the_cosine_of_the_vectors_the_other_methods_give() {
    let engine = Engine::start().await;
    let texts = ["a red car", "a dog", "a tree by the road"];
    let images = vec![
        bytes(PHOTO),
        bytes(b"stub:status=corrupt"),
        key(KEY, PHOTO.len()),
    ];
    let request = ScoreRequest {
        client_ref: "these".to_owned(),
        images: images.clone(),
        texts: texts.map(str::to_owned).into(),
        ..ScoreRequest::default()
    };
    let scored = score(&engine, request).await.expect("scores");
    assert_eq!(scored.client_ref, "these");
    let states: Vec<_> = scored
        .image_status
        .iter()
        .map(|s| (s.state(), s.reason.as_str()))
        .collect();
    let whole = (ItemState::Ok, "");
    assert_eq!(states, [whole, (ItemState::Failed, "IMAGE_CORRUPT"), whole]);
    assert_eq!(scored.similarities.len(), 9);
    assert_eq!(scored.similarities[3..6], [0.0; 3]);
    let embedded = embed(&engine, words(&texts)).await.expect("vectors");
    assert_eq!(scored.space, embedded.space);
    let mut client = engine.client().await;
    for at in [0, 2] {
        let request = pb::EmbedImageRequest {
            image: Some(images[at].clone()),
            spec: Some(EmbedImageSpec::default()),
            ..pb::EmbedImageRequest::default()
        };
        let picture = client.embed_image(app(request)).await.expect("a vector");
        let picture = picture.into_inner().result.expect("a result");
        let picture = picture.vector.expect("a vector").values;
        for (column, text) in embedded.vectors.iter().enumerate() {
            let cosine = dot(&picture, values(text));
            let given = f64::from(scored.similarities[at * 3 + column]);
            assert!((given - cosine).abs() < 1e-6, "{given} and {cosine}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn words_that_wait_for_their_tower_end_at_the_callers_deadline() {
    let engine = Engine::start().await;
    let held = engine.pipeline.hold_tensors().await;
    let status = out_of_time(async || {
        let mut request = app(words(&["a car"]));
        request.set_timeout(Duration::from_secs(1));
        engine.client().await.embed_text(request).await
    })
    .await;
    assert_eq!(status.code(), Code::DeadlineExceeded);
    assert_eq!(reason(&status), "DEADLINE");
    assert!(within(LIMIT, || engine.held() == (0, 0)).await);
    drop(held);
}
