//! A model the contract does not pin (a promoted model, a bake-off candidate) served as a tensor
//! model from its own `config.pbtxt`, through the front over the stub engine's repository: not found
//! before it is in the repository, refused while its config is unusable, not ready until loaded,
//! answering what its config declares once loaded, and unchanged for a shipped model whatever the
//! repository holds under that name. The wire is `tests/native/test_native_tensor_dynamic.py`'s.

use std::path::Path;

use bytes::Bytes;
use tonic::{Code, Request, Response, Status};

use super::tests::stub_front;
use crate::front::Front;
use crate::proto::grpc_inference_service_server::GrpcInferenceService;
use crate::proto::model_infer_request::InferInputTensor;
use crate::proto::{
    ModelInferRequest, ModelInferResponse, ModelMetadataRequest, RepositoryModelLoadRequest,
    RepositoryModelUnloadRequest,
};
use crate::stub::StubPipeline;

/// The config a promote writes (`src/domain/fused_detector_config.py`): uint8 pixels in, the fused
/// `[300, 6]` rows out.
const PROMOTED: &str = r#"
name: "NAME"
platform: "tensorrt_plan"
max_batch_size: 8

input [
  {
    name: "images"
    data_type: TYPE_UINT8
    dims: [ 3, 32, 32 ]
  }
]

output [
  {
    name: "output0"
    data_type: TYPE_FP32
    dims: [ 300, 6 ]
  }
]

dynamic_batching {
  preferred_batch_size: [ 8 ]
  max_queue_delay_microseconds: 5000
}

instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [ 0 ]
  }
]
"#;

const NAME: &str = "promoted_detector";

/// Write `name` the way a promote leaves it: a config beside a numbered version folder holding the
/// manifest and the weights (the stub family reads neither).
fn place(dir: &Path, name: &str, config: &str) {
    let model = dir.join(name);
    std::fs::create_dir_all(model.join("1")).expect("version dir");
    std::fs::write(model.join("1/model.json"), r#"{"architecture": "yolo26"}"#).expect("manifest");
    std::fs::write(model.join("1/model.safetensors"), b"").expect("weights");
    std::fs::write(model.join("config.pbtxt"), config).expect("config");
}

fn request(name: &str, rows: i64) -> ModelInferRequest {
    let len = usize::try_from(rows).unwrap_or(0) * 3 * 32 * 32;
    let raw: Vec<u8> = (0..len)
        .map(|k| u8::try_from(k % 251).unwrap_or(0))
        .collect();
    ModelInferRequest {
        model_name: name.into(),
        inputs: vec![InferInputTensor {
            name: "images".into(),
            datatype: "UINT8".into(),
            shape: vec![rows, 3, 32, 32],
            ..Default::default()
        }],
        raw_input_contents: vec![Bytes::from(raw)],
        ..Default::default()
    }
}

async fn infer(
    front: &Front<StubPipeline>,
    r: ModelInferRequest,
) -> Result<ModelInferResponse, Status> {
    front
        .model_infer(Request::new(r))
        .await
        .map(Response::into_inner)
}

async fn load(front: &Front<StubPipeline>, name: &str) {
    front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: name.into(),
            ..Default::default()
        }))
        .await
        .expect("loads");
}

async fn unload(front: &Front<StubPipeline>, name: &str) {
    front
        .repository_model_unload(Request::new(RepositoryModelUnloadRequest {
            model_name: name.into(),
            ..Default::default()
        }))
        .await
        .expect("unloads");
}

async fn metadata_of(
    front: &Front<StubPipeline>,
    name: &str,
) -> Result<crate::proto::ModelMetadataResponse, Status> {
    front
        .model_metadata(Request::new(ModelMetadataRequest {
            name: name.into(),
            version: String::new(),
        }))
        .await
        .map(Response::into_inner)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_added_after_the_start_is_not_found_then_listed_loaded_and_answers_its_config() {
    let dir = tempfile::tempdir().expect("a repository");
    let front = stub_front(dir.path(), &[]);

    let missing = infer(&front, request(NAME, 1)).await.expect_err("unknown");
    assert_eq!(missing.code(), Code::NotFound, "{missing:?}");
    assert_eq!(
        metadata_of(&front, NAME).await.expect_err("unknown").code(),
        Code::NotFound
    );

    place(dir.path(), NAME, &PROMOTED.replace("NAME", NAME));

    // a request the table refuses is refused before readiness, as for a shipped model
    let mut wrong = request(NAME, 1);
    wrong.inputs[0].datatype = "FP32".into();
    let refused = infer(&front, wrong).await.expect_err("wrong datatype");
    assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
    let too_many = infer(&front, request(NAME, 9)).await.expect_err("batch");
    assert_eq!(too_many.code(), Code::InvalidArgument, "{too_many:?}");

    let waiting = infer(&front, request(NAME, 1)).await.expect_err("unloaded");
    assert_eq!(waiting.code(), Code::Unavailable, "{waiting:?}");
    assert_eq!(
        waiting.message(),
        format!("model '{NAME}' is not ready"),
        "the shipped models' text"
    );

    load(&front, NAME).await;
    let meta = metadata_of(&front, NAME).await.expect("metadata");
    let shape = |t: &crate::proto::model_metadata_response::TensorMetadata| t.shape.clone();
    assert_eq!(meta.inputs[0].shape, [-1, 3, 32, 32]);
    assert_eq!(shape(&meta.outputs[0]), [-1, 300, 6]);
    assert_eq!(meta.outputs[0].datatype, "FP32");

    let response = infer(&front, request(NAME, 2)).await.expect("answered");
    assert_eq!(response.model_name, NAME);
    let out = &response.outputs[0];
    assert_eq!(
        (out.name.as_str(), out.datatype.as_str(), out.shape.clone()),
        ("output0", "FP32", vec![2, 300, 6])
    );
    assert_eq!(response.raw_output_contents[0].len(), 2 * 300 * 6 * 4);

    unload(&front, NAME).await;
    let gone = infer(&front, request(NAME, 1)).await.expect_err("unloaded");
    assert_eq!(gone.code(), Code::Unavailable, "{gone:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_loaded_model_keeps_the_table_it_loaded_with_until_it_is_loaded_again() {
    let dir = tempfile::tempdir().expect("a repository");
    place(dir.path(), NAME, &PROMOTED.replace("NAME", NAME));
    let front = stub_front(dir.path(), &[NAME.to_owned()]);
    place(
        dir.path(),
        NAME,
        &PROMOTED.replace("NAME", NAME).replace("300, 6", "10, 6"),
    );
    let served = infer(&front, request(NAME, 1)).await.expect("answered");
    assert_eq!(served.outputs[0].shape, [1, 300, 6], "the loaded config's");

    unload(&front, NAME).await;
    load(&front, NAME).await;
    let reloaded = infer(&front, request(NAME, 1)).await.expect("answered");
    assert_eq!(reloaded.outputs[0].shape, [1, 10, 6], "the new config's");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_config_that_cannot_be_tabled_or_names_another_model_is_refused() {
    let dir = tempfile::tempdir().expect("a repository");
    let no_output = "name: \"no_output\"\nmax_batch_size: 4\ninput [ { name: \"images\" data_type: TYPE_UINT8 dims: [ 3, 32, 32 ] } ]\n";
    place(dir.path(), "no_output", no_output);
    place(
        dir.path(),
        "renamed",
        &PROMOTED.replace("NAME", "someone_else"),
    );
    place(
        dir.path(),
        "outside_subset",
        &format!(
            "{}\nensemble_scheduling {{ }}\n",
            PROMOTED.replace("NAME", "outside_subset")
        ),
    );
    let front = stub_front(dir.path(), &[]);
    for name in ["no_output", "renamed", "outside_subset"] {
        let refused = infer(&front, request(name, 1)).await.expect_err(name);
        assert_eq!(refused.code(), Code::InvalidArgument, "{name}: {refused:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_name_the_contract_pins_keeps_the_shipped_table_whatever_the_repository_holds() {
    let dir = tempfile::tempdir().expect("a repository");
    // a config under a shipped name that tables another shape: the contract wins
    place(
        dir.path(),
        "pe_text_encoder",
        &PROMOTED.replace("NAME", "pe_text_encoder"),
    );
    let front = stub_front(dir.path(), &["pe_text_encoder".to_owned()]);
    let shipped = metadata_of(&front, "pe_text_encoder")
        .await
        .expect("metadata");
    assert_eq!(shipped.inputs[0].name, "text_tokens");
    assert_eq!(shipped.inputs[0].datatype, "INT64");
    let refused = infer(&front, request("pe_text_encoder", 1))
        .await
        .expect_err("the images input is not the tower's");
    assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
}
