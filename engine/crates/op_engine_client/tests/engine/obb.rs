//! The answer of the branch `obb`, written value by value: the frozen goldens were written before
//! the branch existed.

use bytes::Bytes;
use op_engine_client::proto::{ModelInferResponse, model_infer_response::InferOutputTensor};
use op_engine_client::{Answer, AnswerError, EnginePlan};

use crate::answers::response_with;

const PLAN: &str = r#"{"version": 1, "branches": ["obb"], "obb": {"model": "turned", "input_size": 1024, "letterbox_fill": 114}}"#;

/// Two rows of one box across the left edge of the photo: the corners are not clamped, the upright
/// bounds are.
const CORNERS: [f32; 16] = [
    0.5, 0.5, 0.5, 0.25, -0.125, 0.25, -0.125, 0.5, //
    0.5, 0.5, 0.5, 0.25, -0.125, 0.25, -0.125, 0.5,
];
const BOXES: [f32; 8] = [0.0, 0.25, 0.5, 0.5, 0.0, 0.25, 0.5, 0.5];

fn put(response: &mut ModelInferResponse, name: &str, datatype: &str, shape: &[i64], raw: Vec<u8>) {
    response.outputs.push(InferOutputTensor {
        name: name.to_owned(),
        datatype: datatype.to_owned(),
        shape: shape.to_vec(),
        ..Default::default()
    });
    response.raw_output_contents.push(Bytes::from(raw));
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn ints(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The answer to [`PLAN`]: two rows, in the model's order. `boxes` is how many rows `obb_boxes`
/// claims.
pub fn obb_response(boxes: usize) -> ModelInferResponse {
    let mut response = response_with("ok", "gpu", r#"{"obb": {"status": "ok"}}"#);
    put(&mut response, "size", "INT32", &[2], ints(&[640, 480]));
    put(&mut response, "frame", "INT32", &[1], ints(&[1]));
    put(
        &mut response,
        "obb_corners",
        "FP32",
        &[2, 8],
        floats(&CORNERS),
    );
    put(
        &mut response,
        "obb_boxes",
        "FP32",
        &[i64::try_from(boxes).unwrap(), 4],
        floats(&BOXES[..boxes * 4]),
    );
    put(
        &mut response,
        "obb_scores",
        "FP32",
        &[2],
        floats(&[0.5, 0.25]),
    );
    put(&mut response, "obb_classes", "INT32", &[2], ints(&[9, 10]));
    response
}

#[test]
fn the_rotated_boxes_are_read_row_by_row_in_the_answers_order() {
    let plan: EnginePlan = serde_json::from_str(PLAN).unwrap();
    let answer = Answer::parse(&obb_response(2), &plan).unwrap();
    assert!(answer.ok());
    let oriented = answer.oriented.expect("oriented");
    assert_eq!(oriented.corners.as_flattened(), CORNERS);
    assert_eq!(oriented.boxes.as_flattened(), BOXES);
    assert_eq!(oriented.scores, [0.5, 0.25]);
    assert_eq!(oriented.classes, [9, 10]);
}

#[test]
fn rows_that_do_not_pair_are_refused() {
    let plan: EnginePlan = serde_json::from_str(PLAN).unwrap();
    assert!(matches!(
        Answer::parse(&obb_response(1), &plan),
        Err(AnswerError::Shape { .. })
    ));
    let mut narrow = obb_response(2);
    let at = narrow
        .outputs
        .iter()
        .position(|o| o.name == "obb_corners")
        .unwrap();
    narrow.outputs[at].shape = vec![4, 4];
    assert!(matches!(
        Answer::parse(&narrow, &plan),
        Err(AnswerError::Shape { .. })
    ));
    let mut partial = obb_response(2);
    partial.outputs.remove(at);
    partial.raw_output_contents.remove(at);
    assert!(Answer::parse(&partial, &plan).is_err());
}
