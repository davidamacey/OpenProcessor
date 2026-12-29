//! The tensor route of a model the contract does not name, such as an uploaded classifier: the
//! model is loaded by name through the repository calls and `ModelInfer` is served from the
//! dimensions of its own `config.pbtxt`. The model is the stub family, so no card and no weights.

use std::sync::Arc;

use frame_engine::engine::native::stub_repository;
use frame_engine::front::door::let_in;
use frame_engine::front::{Front, FrontConfig};
use frame_engine::metrics::Metrics;
use frame_engine::pipeline::Pipeline;
use frame_engine::proto::grpc_inference_service_server::GrpcInferenceService;
use frame_engine::proto::model_infer_request::InferInputTensor;
use frame_engine::proto::{ModelInferRequest, RepositoryModelLoadRequest};
use frame_engine::stub::StubPipeline;
use tonic::{Code, Request};

const NAME: &str = "held_classifier";

/// A classifier's serving config: `images` UINT8 in, the probability of five classes out.
const CONFIG: &str = r#"name: "held_classifier"
platform: "op_native"
max_batch_size: 4
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 8, 8 ] } ]
output [ { name: "output0" data_type: TYPE_FP32 dims: [ 5 ] } ]
dynamic_batching { preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }
instance_group [ { count: 1 kind: KIND_GPU } ]
"#;

/// The bytes of one image of the config's input.
const IMAGE_BYTES: usize = 3 * 8 * 8;

/// Two images, every byte of the first 1 and of the second 2.
fn two_images() -> ModelInferRequest {
    let mut bytes = vec![1u8; IMAGE_BYTES];
    bytes.extend(vec![2u8; IMAGE_BYTES]);
    ModelInferRequest {
        model_name: NAME.into(),
        inputs: vec![InferInputTensor {
            name: "images".into(),
            datatype: "UINT8".into(),
            shape: vec![2, 3, 8, 8],
            ..Default::default()
        }],
        raw_input_contents: vec![bytes::Bytes::from(bytes)],
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_held_model_is_loaded_by_name_and_answers_a_row_of_its_declared_classes_per_image() {
    let dir = tempfile::tempdir().expect("a repository");
    std::fs::create_dir_all(dir.path().join(NAME).join("1")).expect("a version");
    std::fs::write(dir.path().join(NAME).join("config.pbtxt"), CONFIG).expect("the config");

    let metrics = Metrics::new();
    let repository = stub_repository(dir.path(), &[], &metrics.models).expect("a stub repository");
    let pipeline = Arc::new(StubPipeline::new(None).with_repository(Arc::new(repository)));
    let repository = pipeline.repository().expect("the stub serves one");
    let config = FrontConfig {
        max_in_flight: 4,
        request_deadline_seconds: 30.0,
    };
    let front = Front::with_repository(pipeline, metrics, config, repository).0;

    let unloaded = front
        .model_infer(let_in(two_images()))
        .await
        .expect_err("not loaded yet");
    assert_eq!(unloaded.code(), Code::Unavailable, "{unloaded}");

    front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: NAME.into(),
            ..Default::default()
        }))
        .await
        .expect("loads");
    let answer = front
        .model_infer(let_in(two_images()))
        .await
        .expect("answered")
        .into_inner();

    assert_eq!(answer.model_name, NAME);
    assert_eq!(answer.outputs.len(), 1);
    assert_eq!(answer.outputs[0].name, "output0");
    assert_eq!(answer.outputs[0].datatype, "FP32");
    assert_eq!(answer.outputs[0].shape, [2, 5]);
    let values: Vec<f32> = answer.raw_output_contents[0]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    // the stub's documented answer: element `c` of an image is `((sum of its bytes + c) % 97) / 97`,
    // and the two images sum to 192 and 384, so each row shows its own image arrived whole
    let expected: Vec<f32> = [95u8, 96, 0, 1, 2, 93, 94, 95, 96, 0]
        .into_iter()
        .map(|v| f32::from(v) / 97.0)
        .collect();
    assert_eq!(values, expected);
}

const ORIENTED: &str = "held_oriented";

/// An oriented-box model's serving config: 300 rows of seven values per image.
const ORIENTED_CONFIG: &str = r#"name: "held_oriented"
platform: "op_native"
max_batch_size: 4
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 8, 8 ] } ]
output [ { name: "output0" data_type: TYPE_FP32 dims: [ 300, 7 ] } ]
dynamic_batching { preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }
instance_group [ { count: 1 kind: KIND_GPU } ]
"#;

#[tokio::test(flavor = "multi_thread")]
async fn a_held_oriented_model_answers_three_hundred_rows_of_seven_values_per_image() {
    let dir = tempfile::tempdir().expect("a repository");
    std::fs::create_dir_all(dir.path().join(ORIENTED).join("1")).expect("a version");
    std::fs::write(
        dir.path().join(ORIENTED).join("config.pbtxt"),
        ORIENTED_CONFIG,
    )
    .expect("the config");

    let metrics = Metrics::new();
    let repository = stub_repository(dir.path(), &[], &metrics.models).expect("a stub repository");
    let pipeline = Arc::new(StubPipeline::new(None).with_repository(Arc::new(repository)));
    let repository = pipeline.repository().expect("the stub serves one");
    let config = FrontConfig {
        max_in_flight: 4,
        request_deadline_seconds: 30.0,
    };
    let front = Front::with_repository(pipeline, metrics, config, repository).0;
    front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: ORIENTED.into(),
            ..Default::default()
        }))
        .await
        .expect("loads");
    let mut request = two_images();
    request.model_name = ORIENTED.into();
    let answer = front
        .model_infer(let_in(request))
        .await
        .expect("answered")
        .into_inner();

    assert_eq!(answer.outputs.len(), 1);
    assert_eq!(answer.outputs[0].name, "output0");
    assert_eq!(answer.outputs[0].datatype, "FP32");
    assert_eq!(answer.outputs[0].shape, [2, 300, 7]);
    let values: Vec<f32> = answer.raw_output_contents[0]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(values.len(), 2 * 300 * 7);
    // the stub's documented answer again, over all 2100 values of an image: the first two rows of
    // the first image, and the first and last rows of the second
    for (row, firsts) in [
        (0, [95u8, 96, 0, 1, 2, 3, 4]),
        (1, [5, 6, 7, 8, 9, 10, 11]),
        (300, [93, 94, 95, 96, 0, 1, 2]),
        (599, [52, 53, 54, 55, 56, 57, 58]),
    ] {
        let expected: Vec<f32> = firsts.into_iter().map(|v| f32::from(v) / 97.0).collect();
        assert_eq!(&values[row * 7..(row + 1) * 7], expected, "row {row}");
    }
}
