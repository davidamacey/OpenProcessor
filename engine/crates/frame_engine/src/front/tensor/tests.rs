//! The tensor `ModelInfer` through the service trait, no network: a binary tensor round trip, each
//! refusal of the contract's table, the order of the checks, the statuses of a failing model and
//! an answer that breaks its own table. The wire is `tests/native/`'s.

use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use bytes::Bytes;
use gpu_frame::{CallError, CallTurn, OutputTensor, TurnClass};
use tokio::sync::Notify;
use tonic::{Code, Request, Response, Status};

use crate::front::door::let_in;
use crate::front::{Front, FrontConfig};
use crate::metrics::Metrics;
use crate::pipeline::{Photo, PhotoAnswer, Pipeline, PipelineError, TensorCall, call_failure};
use crate::proto::grpc_inference_service_server::GrpcInferenceService;
use crate::proto::model_infer_request::{InferInputTensor, InferRequestedOutputTensor};
use crate::proto::{
    InferTensorContents, ModelInferRequest, ModelInferResponse, ModelMetadataRequest,
    ModelReadyRequest,
};
use crate::stub::StubPipeline;

const PE: &str = "pe_text_encoder";
const CLIP: &str = "mobileclip2_s2_text_encoder";

fn tokens(rows: usize, width: usize) -> Vec<u8> {
    (0..rows * width)
        .flat_map(|k| i64::try_from(k % 50).unwrap_or(0).to_le_bytes())
        .collect()
}

fn request(model: &str, datatype: &str, shape: &[i64], raw: Vec<u8>) -> ModelInferRequest {
    ModelInferRequest {
        model_name: model.into(),
        id: "q-1".into(),
        inputs: vec![InferInputTensor {
            name: "text_tokens".into(),
            datatype: datatype.into(),
            shape: shape.to_vec(),
            ..Default::default()
        }],
        raw_input_contents: vec![Bytes::from(raw)],
        ..Default::default()
    }
}

fn pe_request(rows: usize, width: usize) -> ModelInferRequest {
    let shape = [
        i64::try_from(rows).unwrap_or(0),
        i64::try_from(width).unwrap_or(0),
    ];
    request(PE, "INT64", &shape, tokens(rows, width))
}

fn config() -> FrontConfig {
    FrontConfig {
        max_in_flight: 1,
        request_deadline_seconds: 30.0,
    }
}

pub(super) fn stub_front() -> Front<StubPipeline> {
    Front::new(Arc::new(StubPipeline::new(None)), Metrics::new(), config()).0
}

pub(super) async fn infer<P: Pipeline>(
    front: &Front<P>,
    r: ModelInferRequest,
) -> Result<ModelInferResponse, Status> {
    front.model_infer(let_in(r)).await.map(Response::into_inner)
}

pub(super) async fn refusal<P: Pipeline>(front: &Front<P>, r: ModelInferRequest) -> String {
    let status = infer(front, r).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
    status.message().to_owned()
}

pub(super) fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

#[tokio::test]
async fn a_binary_tensor_goes_in_and_the_embeddings_of_those_bytes_come_back() {
    let front = stub_front();
    let r = pe_request(2, 5);
    let raw = r.raw_input_contents[0].clone();
    let response = infer(&front, r).await.expect("answered");
    assert_eq!(
        (
            response.model_name.as_str(),
            response.model_version.as_str(),
            response.id.as_str()
        ),
        (PE, "1", "q-1")
    );
    let [out] = &response.outputs[..] else {
        panic!("one output: {:?}", response.outputs);
    };
    assert_eq!(
        (
            out.name.as_str(),
            out.datatype.as_str(),
            out.shape.as_slice()
        ),
        ("text_embeddings", "FP32", [2, 1024].as_slice())
    );
    let got = floats(&response.raw_output_contents[0]);
    assert_eq!(got.len(), 2 * 1024);
    // the stub's row r is (sum of the row's bytes + column) % 97 / 97: it moves with the bytes
    for (row, chunk) in raw.chunks(5 * 8).enumerate() {
        let seed: usize = chunk.iter().map(|b| usize::from(*b)).sum();
        for column in [0usize, 1, 500, 1023] {
            let want = f32::from(u8::try_from((seed + column) % 97).unwrap()) / 97.0;
            assert!(
                (got[row * 1024 + column] - want).abs() < 1e-6,
                "row {row} column {column}"
            );
        }
    }
    assert_ne!(
        got[..1024],
        got[1024..],
        "the two rows differ because their tokens differ"
    );
}

#[tokio::test]
async fn the_clip_tower_takes_its_fixed_width_and_answers_512_columns() {
    let front = stub_front();
    let r = request(CLIP, "INT64", &[3, 77], tokens(3, 77));
    let response = infer(&front, r).await.expect("answered");
    assert_eq!(response.outputs[0].shape, [3, 512]);
    assert_eq!(response.raw_output_contents[0].len(), 3 * 512 * 4);
}

#[tokio::test]
async fn a_wrong_shape_is_refused_with_the_contracts_message() {
    let front = stub_front();
    let r = request(CLIP, "INT64", &[1, 76], tokens(1, 76));
    assert_eq!(
        refusal(&front, r).await,
        "unexpected shape for input 'text_tokens' for model 'mobileclip2_s2_text_encoder'. \
         Expected [-1, 77], got [1, 76]"
    );
    let rank = request(PE, "INT64", &[5], tokens(1, 5));
    assert_eq!(
        refusal(&front, rank).await,
        "unexpected shape for input 'text_tokens' for model 'pe_text_encoder'. \
         Expected [-1, -1], got [5]"
    );
    let empty = request(PE, "INT64", &[1, 0], vec![]);
    assert!(
        refusal(&front, empty).await.starts_with("unexpected shape"),
        "a free dimension is at least one"
    );
}

#[tokio::test]
async fn a_wrong_datatype_is_refused_with_the_contracts_message() {
    let front = stub_front();
    let raw = vec![0u8; 5 * 4];
    let r = request(PE, "INT32", &[1, 5], raw);
    assert_eq!(
        refusal(&front, r).await,
        "inference input data-type is 'INT32', model expects 'INT64' for 'text_tokens'"
    );
}

#[tokio::test]
async fn an_unknown_model_is_not_found_and_answered_before_the_request_is_read() {
    let front = stub_front();
    let mut r = pe_request(1, 5);
    r.model_name = "no_such_tower".into();
    r.raw_input_contents.clear();
    let status = infer(&front, r).await.expect_err("refused");
    assert_eq!(
        (status.code(), status.message()),
        (Code::NotFound, "unknown model 'no_such_tower'")
    );
}

#[tokio::test]
async fn every_other_refusal_of_the_table_is_invalid_argument_with_its_message() {
    let front = stub_front();
    let mut typed = pe_request(1, 5);
    typed.inputs[0].contents = Some(InferTensorContents::default());
    assert_eq!(
        refusal(&front, typed).await,
        "every input must travel in raw_input_contents"
    );

    let mut none = pe_request(1, 5);
    none.raw_input_contents.clear();
    assert_eq!(
        refusal(&front, none).await,
        "every input must travel in raw_input_contents"
    );

    let mut twice = pe_request(1, 5);
    twice.inputs.push(twice.inputs[0].clone());
    twice
        .raw_input_contents
        .push(twice.raw_input_contents[0].clone());
    assert_eq!(
        refusal(&front, twice).await,
        "expected 1 inputs but got 2 inputs for model 'pe_text_encoder'"
    );

    let mut other = pe_request(1, 5);
    other.inputs[0].name = "ids".into();
    assert_eq!(
        refusal(&front, other).await,
        "unexpected inference input 'ids' for model 'pe_text_encoder'"
    );

    let mut batch = pe_request(9, 2);
    assert_eq!(
        refusal(&front, batch.clone()).await,
        "inference request batch-size must be from 1 to 8 for 'pe_text_encoder'"
    );
    batch.inputs[0].shape = vec![0, 2];
    batch.raw_input_contents[0] = Bytes::new();
    assert!(
        refusal(&front, batch)
            .await
            .contains("batch-size must be from 1 to 8")
    );

    let mut short = pe_request(2, 5);
    short.raw_input_contents[0] = short.raw_input_contents[0].slice(..79);
    assert_eq!(
        refusal(&front, short).await,
        "input byte size mismatch for input 'text_tokens' for model 'pe_text_encoder'. \
         Expected 80, got 79"
    );

    let mut asks = pe_request(1, 5);
    asks.outputs.push(InferRequestedOutputTensor {
        name: "logits".into(),
        ..Default::default()
    });
    assert_eq!(
        refusal(&front, asks).await,
        "unexpected inference output 'logits' for model 'pe_text_encoder'"
    );
}

#[tokio::test]
async fn the_requested_outputs_are_the_answer_and_a_text_query_takes_no_photo_slot() {
    let full = Front::new(
        Arc::new(StubPipeline::new(None)),
        Metrics::new(),
        FrontConfig {
            max_in_flight: 0,
            request_deadline_seconds: 30.0,
        },
    )
    .0;
    let mut r = pe_request(1, 5);
    r.outputs.push(InferRequestedOutputTensor {
        name: "text_embeddings".into(),
        ..Default::default()
    });
    let response = infer(&full, r)
        .await
        .expect("answered at a cap of zero photos");
    assert_eq!(response.outputs.len(), 1);
}

#[tokio::test]
async fn a_request_that_is_wrong_is_refused_before_the_engine_is_asked_whether_it_is_ready() {
    let blocked = std::env::temp_dir().join(format!("fe-tensor-order-{}", std::process::id()));
    std::fs::write(&blocked, b"").expect("create");
    let (front, _) = Front::new(
        Arc::new(StubPipeline::new(Some(blocked.clone()))),
        Metrics::new(),
        config(),
    );
    front.state.pipeline.check().await;
    std::fs::remove_file(&blocked).expect("remove");
    let wrong = request(PE, "INT32", &[1, 5], vec![0; 20]);
    assert!(refusal(&front, wrong).await.contains("data-type"));
    let status = infer(&front, pe_request(1, 5))
        .await
        .expect_err("not ready");
    assert_eq!(status.code(), Code::Unavailable, "{status:?}");
    assert_eq!(status.message(), "model 'pe_text_encoder' is not ready");
}

#[tokio::test]
async fn metadata_and_readiness_name_the_tower_with_the_batch_dimension_first() {
    let front = stub_front();
    let meta = front
        .model_metadata(Request::new(ModelMetadataRequest {
            name: CLIP.into(),
            ..Default::default()
        }))
        .await
        .expect("metadata")
        .into_inner();
    assert_eq!(meta.name, CLIP);
    assert_eq!(
        (
            meta.inputs[0].name.as_str(),
            meta.inputs[0].datatype.as_str(),
            meta.inputs[0].shape.as_slice()
        ),
        ("text_tokens", "INT64", [-1, 77].as_slice())
    );
    assert_eq!(meta.outputs[0].shape, [-1, 512]);
    for (name, version, ready) in [
        (PE, "", true),
        (PE, "1", true),
        (PE, "2", false),
        ("nope", "", false),
    ] {
        let answer = front
            .model_ready(Request::new(ModelReadyRequest {
                name: name.into(),
                version: version.into(),
            }))
            .await
            .expect("ready")
            .into_inner();
        assert_eq!(answer.ready, ready, "{name} {version:?}");
    }
}

/// A pipeline whose tensor call is a closure's answer, for the statuses of a failing model.
struct Fake {
    notify: Notify,
    answer: Box<dyn Fn() -> Result<Vec<OutputTensor>, PipelineError> + Send + Sync>,
    hang: bool,
    /// How the last call would ask the model's queue.
    turn: Mutex<Option<CallTurn>>,
}

impl Fake {
    fn answering(
        answer: impl Fn() -> Result<Vec<OutputTensor>, PipelineError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            notify: Notify::new(),
            answer: Box::new(answer),
            hang: false,
            turn: Mutex::new(None),
        }
    }
}

impl Pipeline for Fake {
    fn ready(&self) -> bool {
        true
    }
    fn lost(&self) -> bool {
        false
    }
    fn wake(&self) -> &Notify {
        &self.notify
    }
    async fn check(&self) {}
    fn tensor_model_ready(&self, _model: &str) -> bool {
        true
    }
    async fn infer_tensors(&self, call: TensorCall) -> Result<Vec<OutputTensor>, PipelineError> {
        *self.turn.lock().expect("turn") = Some(call.as_infer(&[], &[]).turn);
        if self.hang {
            std::future::pending::<()>().await;
        }
        (self.answer)()
    }
    async fn process(&self, _photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        Err(PipelineError::Engine("no photos".into()))
    }
}

fn fake_front(fake: Fake, deadline: f64) -> Front<Fake> {
    Front::new(
        Arc::new(fake),
        Metrics::new(),
        FrontConfig {
            max_in_flight: 1,
            request_deadline_seconds: deadline,
        },
    )
    .0
}

fn embeddings(datatype: &str, shape: &[i64], bytes: usize) -> OutputTensor {
    OutputTensor {
        name: "text_embeddings".into(),
        datatype: datatype.into(),
        shape: shape.to_vec(),
        data: Bytes::from(vec![0u8; bytes]),
    }
}

#[tokio::test]
async fn each_way_a_model_fails_has_the_status_the_photos_failures_have() {
    let cases: [(PipelineError, Code, &str); 4] = [
        (
            call_failure(
                PE,
                CallError::Overload {
                    retry_after: Duration::from_millis(50),
                    detail: "queue full".into(),
                },
            ),
            Code::ResourceExhausted,
            "overload: model: pe_text_encoder: model overloaded: queue full (retry after 50 ms)",
        ),
        (
            call_failure(PE, CallError::Unavailable("reset".into())),
            Code::Unavailable,
            "model server unavailable: pe_text_encoder: model server unavailable: reset",
        ),
        (
            call_failure(
                PE,
                CallError::Model {
                    code: "NotFound".into(),
                    message: "not loaded".into(),
                },
            ),
            Code::Unavailable,
            "model server unavailable: pe_text_encoder: model error NotFound: not loaded",
        ),
        (
            call_failure(
                PE,
                CallError::Model {
                    code: "Internal".into(),
                    message: "bad".into(),
                },
            ),
            Code::Internal,
            "frame engine: pe_text_encoder: model error Internal: bad",
        ),
    ];
    for (failure, code, message) in cases {
        let front = fake_front(Fake::answering(move || Err(failure.clone())), 30.0);
        let status = infer(&front, pe_request(1, 5)).await.expect_err("fails");
        assert_eq!((status.code(), status.message()), (code, message));
    }
}

#[tokio::test]
async fn a_tensor_call_carries_its_owner_and_class() {
    let answers = || Ok(vec![embeddings("FP32", &[1, 1024], 4096)]);
    let model = super::shipped(PE).expect("a shipped model");
    let person = CallTurn {
        owner: Some([7; 16]),
        class: TurnClass::Interactive,
        delay: None,
    };
    for turn in [person, CallTurn::default()] {
        let front = fake_front(Fake::answering(answers), 30.0);
        front
            .infer_tensor(model, pe_request(1, 5), Instant::now(), turn)
            .await
            .expect("answers");
        let asked = *front.state.pipeline.turn.lock().expect("turn");
        assert_eq!(asked, Some(turn), "what the model's queue is asked");
    }
}

#[tokio::test]
async fn an_answer_that_is_not_what_the_table_says_is_the_engines_fault() {
    let wrong = [
        embeddings("FP16", &[1, 1024], 2048),
        embeddings("FP32", &[1, 512], 2048),
        embeddings("FP32", &[1, 1024], 100),
    ];
    for answer in wrong {
        let front = fake_front(Fake::answering(move || Ok(vec![answer.clone()])), 30.0);
        let status = infer(&front, pe_request(1, 5)).await.expect_err("refused");
        assert_eq!(status.code(), Code::Internal, "{status:?}");
        assert!(
            status
                .message()
                .starts_with("frame engine: pe_text_encoder: output text_embeddings is"),
            "{}",
            status.message()
        );
    }
    let front = fake_front(Fake::answering(|| Ok(vec![])), 30.0);
    let status = infer(&front, pe_request(1, 5)).await.expect_err("missing");
    assert_eq!(status.code(), Code::Internal);
    assert!(
        status
            .message()
            .ends_with("output text_embeddings is missing")
    );
}

#[tokio::test]
async fn a_call_that_outlasts_the_request_deadline_is_deadline_exceeded() {
    let mut fake = Fake::answering(|| Ok(vec![]));
    fake.hang = true;
    let front = fake_front(fake, 0.05);
    let status = infer(&front, pe_request(1, 5)).await.expect_err("late");
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert_eq!(
        status.message(),
        "frame engine: no answer within 0.05 s (stage model)"
    );
    assert!(front.state.metrics.render().contains("stage=\"model\""));
}

#[tokio::test]
async fn a_pipeline_that_serves_no_tensor_models_answers_unavailable() {
    struct Photos(Notify);
    impl Pipeline for Photos {
        fn ready(&self) -> bool {
            true
        }
        fn lost(&self) -> bool {
            false
        }
        fn wake(&self) -> &Notify {
            &self.0
        }
        async fn check(&self) {}
        async fn process(&self, _photo: Photo) -> Result<PhotoAnswer, PipelineError> {
            Err(PipelineError::Engine("no".into()))
        }
    }
    let (front, _) = Front::new(Arc::new(Photos(Notify::new())), Metrics::new(), config());
    let status = infer(&front, pe_request(1, 5))
        .await
        .expect_err("not served");
    assert_eq!(status.code(), Code::Unavailable);
}

#[tokio::test]
async fn the_turn_is_the_doors_caller_and_never_what_the_metadata_says() {
    let answers = || Ok(vec![embeddings("FP32", &[1, 1024], 4096)]);
    let front = fake_front(Fake::answering(answers), 30.0);
    // the metadata the handler can still see says `live`; the door let the call in as `bulk`
    let mut request = let_in(pe_request(1, 5));
    let lie = "live".parse().expect("ascii");
    request.metadata_mut().insert("op-queue-class", lie);
    front.model_infer(request).await.expect("answers");
    let turn = front.state.pipeline.turn.lock().expect("turn").take();
    let turn = turn.expect("asked");
    assert_eq!(turn.class, TurnClass::Bulk);
    assert!(turn.owner.is_some(), "the client's fair share");
    let nobody = front.model_infer(Request::new(pe_request(1, 5))).await;
    let status = nobody.expect_err("no door stands before the front");
    assert_eq!(status.code(), Code::Internal, "{status}");
}
