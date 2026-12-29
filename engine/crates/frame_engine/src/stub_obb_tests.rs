//! What the stub answers for a plan with the branch `obb`: it finds no box.

use super::*;

const WITH_DETECT: &str = r#"{"version": 1, "branches": ["detect", "obb"], "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "obb": {"model": "o", "input_size": 1024, "letterbox_fill": 114}}"#;
const OWN_CROPS: &str = r#"{"version": 1, "branches": ["obb", "embed_crops"], "crops": "inline", "obb": {"model": "o", "input_size": 1024, "letterbox_fill": 114}, "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;

#[tokio::test]
async fn an_obb_plan_gets_its_four_tensors_empty_and_the_branch_ok() {
    let stub = StubPipeline::new(None);
    let p = photo(b"\xff\xd8x", WITH_DETECT, None);
    let expected = p.plan.expected_outputs();
    let answer = stub.process(p).await.expect("answer");
    assert_eq!(answer.branches["obb"], BranchState::Ok);
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(&names[2..], expected.as_slice());
    let shape_of = |name: &str| match answer.outputs.iter().find(|(n, _)| n == name) {
        Some((_, Tensor::Fp32 { shape, .. } | Tensor::Int32 { shape, .. })) => shape.clone(),
        other => panic!("{name}: {other:?}"),
    };
    assert_eq!(shape_of("obb_corners"), [0, 8]);
    assert_eq!(shape_of("obb_boxes"), [0, 4]);
    assert_eq!(shape_of("obb_scores"), [0]);
    assert_eq!(shape_of("obb_classes"), [0]);
    for (name, tensor) in &answer.outputs {
        let declared = contract().tensor(name).expect("a protocol tensor");
        assert_eq!(tensor.datatype(), declared.datatype, "{name}");
    }
}

/// With no detector the crops are cut from what `obb` finds: in the stub, nothing.
#[tokio::test]
async fn an_obb_only_plan_with_crops_answers_empty_crop_rows_and_the_frames_blur_row() {
    let answer = StubPipeline::new(None)
        .process(photo(b"\xff\xd8x", OWN_CROPS, None))
        .await
        .expect("answer");
    let shape_of = |name: &str| match answer.outputs.iter().find(|(n, _)| n == name) {
        Some((_, Tensor::Fp32 { shape, .. } | Tensor::Int64 { shape, .. })) => shape.clone(),
        Some((_, Tensor::Bytes(data))) => vec![data.len() as i64],
        other => panic!("{name}: {other:?}"),
    };
    assert_eq!(
        shape_of("crop_embeddings"),
        [0, super::super::ENCODER_DIM as i64]
    );
    assert_eq!(shape_of("crop_jpegs"), [0]);
    assert_eq!(shape_of("blur_sums"), [1, 3]);
    assert_eq!(shape_of("box_exposure"), [1, 3]);
}
