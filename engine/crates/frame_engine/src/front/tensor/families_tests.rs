//! The tensor `ModelInfer` for every model of the native families (detectors, faces, OCR, the
//! image encoders, the plate reader), through the service trait on the stub pipeline: a round trip
//! per model from the contract's table, the outputs each family answers, and the refusals the
//! table makes for a tensor that is not the model's. The wire is `tests/native/`'s.

use bytes::Bytes;

use super::tests::{floats, infer, refusal, stub_front};
use crate::models::job::datatype_size;
use crate::proto::ModelInferRequest;
use crate::proto::model_infer_request::{InferInputTensor, InferRequestedOutputTensor};
use crate::wire::contract::{Tensor, TensorModel, contract};

/// What a free dimension of an input is in these tests (a multiple of 32, as the detector wants).
const FREE: i64 = 32;

fn dims(declared: &Tensor) -> Vec<i64> {
    declared
        .shape
        .iter()
        .map(|&d| if d < 0 { FREE } else { d })
        .collect()
}

/// The bytes of one input: a pattern that differs from row to row and byte to byte, so the stub's
/// answer shows whether the tensor arrived whole.
fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|k| u8::try_from((k * 31 + k / 251 + 7) % 251).unwrap_or(0))
        .collect()
}

fn size_of(datatype: &str, shape: &[i64]) -> usize {
    shape.iter().fold(datatype_size(datatype).unwrap(), |n, d| {
        n * usize::try_from(*d).unwrap()
    })
}

fn input(declared: &Tensor, batch: i64) -> (InferInputTensor, Bytes) {
    let shape: Vec<i64> = std::iter::once(batch).chain(dims(declared)).collect();
    let raw = Bytes::from(pattern(size_of(&declared.datatype, &shape)));
    let tensor = InferInputTensor {
        name: declared.name.clone(),
        datatype: declared.datatype.clone(),
        shape,
        ..Default::default()
    };
    (tensor, raw)
}

/// A valid request for `model` with `batch` rows of every input.
fn valid(model: &TensorModel, batch: i64) -> ModelInferRequest {
    let (inputs, raw): (Vec<_>, Vec<_>) = model.inputs.iter().map(|t| input(t, batch)).unzip();
    ModelInferRequest {
        model_name: model.name.clone(),
        inputs,
        raw_input_contents: raw,
        ..Default::default()
    }
}

fn model(name: &str) -> &'static TensorModel {
    contract()
        .tensor_model(name)
        .unwrap_or_else(|| panic!("the contract tables {name}"))
}

fn ask(request: &mut ModelInferRequest, outputs: &[&str]) {
    request.outputs = outputs
        .iter()
        .map(|name| InferRequestedOutputTensor {
            name: (*name).into(),
            ..Default::default()
        })
        .collect();
}

/// The stub's value of element `column` of a row: the row's byte sum plus the column, mod 97.
fn stub_value(row: &[u8], column: usize) -> usize {
    (row.iter().map(|b| usize::from(*b)).sum::<usize>() + column) % 97
}

#[tokio::test]
async fn every_tabled_model_round_trips_its_bytes_through_the_stub() {
    let front = stub_front();
    let tabled = &contract().tensor_models;
    assert!(tabled.len() >= 15, "{} models", tabled.len());
    for model in tabled {
        let batch = model.max_batch_size.min(2);
        let r = valid(model, batch);
        let first = r.raw_input_contents[0].clone();
        let first_shape = r.inputs[0].shape.clone();
        let response = infer(&front, r)
            .await
            .unwrap_or_else(|e| panic!("{}: {e:?}", model.name));
        assert_eq!(response.model_name, model.name);
        assert_eq!(
            response.outputs.len(),
            model.outputs.len(),
            "{}",
            model.name
        );
        let row_bytes = first.len() / usize::try_from(batch).unwrap();
        for (k, declared) in model.outputs.iter().enumerate() {
            let out = &response.outputs[k];
            let raw = &response.raw_output_contents[k];
            assert_eq!(
                (out.name.as_str(), out.datatype.as_str()),
                (declared.name.as_str(), declared.datatype.as_str())
            );
            // a free output dimension is the input's dimension in the same place from the end
            let want: Vec<i64> = std::iter::once(batch)
                .chain(declared.shape.iter().enumerate().map(|(i, &d)| {
                    if d >= 0 {
                        d
                    } else {
                        first_shape[first_shape.len() - (declared.shape.len() - i)]
                    }
                }))
                .collect();
            assert_eq!(out.shape, want, "{}.{}", model.name, declared.name);
            assert_eq!(raw.len(), size_of(&out.datatype, &out.shape));
            let per_row = raw.len() / usize::try_from(batch).unwrap();
            for (row, bytes) in first.chunks(row_bytes).enumerate() {
                // the first, the second and the last column of the row (a one-column output has one)
                let width = per_row / 4;
                for column in [0, 1.min(width - 1), width - 1] {
                    let at = (row * per_row) + column * 4;
                    let word: [u8; 4] = raw[at..at + 4].try_into().unwrap();
                    let want = stub_value(bytes, column);
                    match out.datatype.as_str() {
                        "FP32" => {
                            let got = f32::from_le_bytes(word);
                            let one = f32::from(u8::try_from(want).unwrap()) / 97.0;
                            assert!((got - one).abs() < 1e-6, "{} row {row}", model.name);
                        }
                        "INT32" => {
                            assert_eq!(i32::from_le_bytes(word), i32::try_from(want).unwrap());
                        }
                        other => panic!("{}: a stub output of {other}", model.name),
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn each_family_answers_the_outputs_its_configuration_declares() {
    let front = stub_front();
    // (model, batch, [(output, datatype, shape after the batch)])
    type Row = (
        &'static str,
        i64,
        Vec<(&'static str, &'static str, Vec<i64>)>,
    );
    let cases: Vec<Row> = vec![
        (
            "yolov11_small_trt_end2end",
            2,
            vec![("output0", "FP32", vec![300, 6])],
        ),
        (
            "yolo26_small_trt",
            1,
            vec![("output0", "FP32", vec![300, 6])],
        ),
        ("plate_detector", 2, vec![("output0", "FP32", vec![300, 6])]),
        (
            "scrfd_10g_bnkps_uint8",
            1,
            vec![
                ("score_8", "FP32", vec![12800, 1]),
                ("score_16", "FP32", vec![3200, 1]),
                ("score_32", "FP32", vec![800, 1]),
                ("bbox_8", "FP32", vec![12800, 4]),
                ("bbox_16", "FP32", vec![3200, 4]),
                ("bbox_32", "FP32", vec![800, 4]),
                ("kps_8", "FP32", vec![12800, 10]),
                ("kps_16", "FP32", vec![3200, 10]),
                ("kps_32", "FP32", vec![800, 10]),
            ],
        ),
        (
            "arcface_w600k_r50_uint8",
            3,
            vec![("output", "FP32", vec![512])],
        ),
        (
            "paddleocr_det_trt_uint8",
            1,
            vec![("fetch_name_0", "FP32", vec![1, FREE, FREE])],
        ),
        (
            "paddleocr_rec_trt_uint8",
            2,
            vec![
                ("indices", "INT32", vec![FREE]),
                ("scores", "FP32", vec![FREE]),
            ],
        ),
        (
            "pe_image_encoder",
            2,
            vec![("image_embeddings", "FP32", vec![1024])],
        ),
        (
            "pe_crop_encoder",
            2,
            vec![("image_embeddings", "FP32", vec![1024])],
        ),
        (
            "mobileclip2_s2_image_encoder",
            2,
            vec![("image_embeddings", "FP32", vec![512])],
        ),
        (
            "plate_reader",
            2,
            vec![("indices", "INT32", vec![10]), ("scores", "FP32", vec![10])],
        ),
    ];
    for (name, batch, outputs) in cases {
        let response = infer(&front, valid(model(name), batch))
            .await
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let got: Vec<(&str, &str, Vec<i64>)> = response
            .outputs
            .iter()
            .map(|o| (o.name.as_str(), o.datatype.as_str(), o.shape[1..].to_vec()))
            .collect();
        let want: Vec<(&str, &str, Vec<i64>)> = outputs
            .iter()
            .map(|(n, d, s)| (*n, *d, s.clone()))
            .collect();
        assert_eq!(got, want, "{name}");
        assert!(response.outputs.iter().all(|o| o.shape[0] == batch));
    }
}

#[tokio::test]
async fn the_outputs_filter_picks_and_orders_the_outputs_of_a_family() {
    let front = stub_front();
    let mut r = valid(model("scrfd_10g_bnkps_uint8"), 1);
    ask(&mut r, &["kps_8", "score_32"]);
    let response = infer(&front, r).await.expect("answered");
    let names: Vec<&str> = response.outputs.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["kps_8", "score_32"]);
    assert_eq!(floats(&response.raw_output_contents[1]).len(), 800);
}

#[tokio::test]
async fn a_tensor_that_is_not_the_models_is_refused_with_the_contracts_message() {
    let front = stub_front();

    // a detector takes uint8 planes of 640 x 640, not float ones
    let mut r = valid(model("yolov11_small_trt_end2end"), 1);
    r.inputs[0].datatype = "FP32".into();
    assert_eq!(
        refusal(&front, r).await,
        "inference input data-type is 'FP32', model expects 'UINT8' for 'images'"
    );

    let mut r = valid(model("yolo26_small_trt"), 1);
    r.inputs[0].shape = vec![1, 3, 640, 639];
    assert_eq!(
        refusal(&front, r).await,
        "unexpected shape for input 'images' for model 'yolo26_small_trt'. \
         Expected [-1, 3, 640, 640], got [1, 3, 640, 639]"
    );

    // the batch is checked before the bytes: no tensor is built for a batch the model refuses
    let mut r = valid(model("yolo26_small_trt"), 1);
    r.inputs[0].shape[0] = 17;
    r.raw_input_contents[0] = Bytes::new();
    assert_eq!(
        refusal(&front, r).await,
        "inference request batch-size must be from 1 to 16 for 'yolo26_small_trt'"
    );

    let mut r = valid(model("paddleocr_det_trt_uint8"), 1);
    r.inputs[0].shape[0] = 2;
    r.raw_input_contents[0] = Bytes::new();
    assert_eq!(
        refusal(&front, r).await,
        "inference request batch-size must be from 1 to 1 for 'paddleocr_det_trt_uint8'"
    );

    // a recogniser line is 48 high, any width
    let mut r = valid(model("paddleocr_rec_trt_uint8"), 1);
    r.inputs[0].shape[2] = 32;
    assert!(
        refusal(&front, r)
            .await
            .ends_with("Expected [-1, 3, 48, -1], got [1, 3, 32, 32]")
    );

    // the float and the uint8 ArcFace are different models with different input names
    let mut r = valid(model("arcface_w600k_r50_uint8"), 1);
    r.inputs[0].name = "input".into();
    assert_eq!(
        refusal(&front, r).await,
        "unexpected inference input 'input' for model 'arcface_w600k_r50_uint8'"
    );
    let mut r = valid(model("arcface_w600k_r50"), 1);
    r.inputs[0].datatype = "UINT8".into();
    assert_eq!(
        refusal(&front, r).await,
        "inference input data-type is 'UINT8', model expects 'FP32' for 'input'"
    );

    let mut r = valid(model("pe_crop_encoder"), 2);
    r.raw_input_contents[0] = r.raw_input_contents[0].slice(..2 * 3 * 224 * 224 - 1);
    assert_eq!(
        refusal(&front, r).await,
        "input byte size mismatch for input 'images' for model 'pe_crop_encoder'. \
         Expected 301056, got 301055"
    );

    let mut r = valid(model("scrfd_10g_bnkps_uint8"), 1);
    ask(&mut r, &["landmarks"]);
    assert_eq!(
        refusal(&front, r).await,
        "unexpected inference output 'landmarks' for model 'scrfd_10g_bnkps_uint8'"
    );

    let mut r = valid(model("mobileclip2_s2_image_encoder"), 1);
    r.inputs.clear();
    r.raw_input_contents.clear();
    assert_eq!(
        refusal(&front, r).await,
        "expected 1 inputs but got 0 inputs for model 'mobileclip2_s2_image_encoder'"
    );
}

#[tokio::test]
async fn a_family_model_is_ready_and_has_metadata_with_the_batch_first() {
    use crate::proto::grpc_inference_service_server::GrpcInferenceService;
    use crate::proto::{ModelMetadataRequest, ModelReadyRequest};
    let front = stub_front();
    for model in &contract().tensor_models {
        let ready = front
            .model_ready(tonic::Request::new(ModelReadyRequest {
                name: model.name.clone(),
                version: String::new(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert!(ready.ready, "{}", model.name);
        let meta = front
            .model_metadata(tonic::Request::new(ModelMetadataRequest {
                name: model.name.clone(),
                version: String::new(),
            }))
            .await
            .unwrap()
            .into_inner();
        let got: Vec<(String, String, Vec<i64>)> = meta
            .inputs
            .iter()
            .map(|t| (t.name.clone(), t.datatype.clone(), t.shape.clone()))
            .collect();
        let want: Vec<(String, String, Vec<i64>)> = model
            .inputs
            .iter()
            .map(|t| {
                let shape = std::iter::once(-1).chain(t.shape.iter().copied()).collect();
                (t.name.clone(), t.datatype.clone(), shape)
            })
            .collect();
        assert_eq!(got, want, "{}", model.name);
    }
}
