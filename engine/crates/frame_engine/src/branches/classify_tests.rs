use bytes::Bytes;

use super::*;
use crate::kernels::Filter;

/// The plane of one 224 square, and the three planes of one.
const PLANE: i64 = 224 * 224;
const SQUARE: usize = 3 * 224 * 224;

fn spec(batch: u32, crop_recipe: &str) -> CropClassifySpec {
    CropClassifySpec {
        model: "cls".into(),
        size: 224,
        batch,
        crop_recipe: crop_recipe.into(),
        top_k: 1,
    }
}

fn answer(shape: &[i64], values: &[f32]) -> Vec<OutputTensor> {
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: shape.to_vec(),
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }]
}

/// The sizes and windows are torchvision 0.29's `Resize(224)` and `CenterCrop(224)` of a
/// 100 x 133 and a 300 x 200 picture: the longer side is cut, not rounded (297, not the 298 the
/// encoder's square takes).
#[test]
fn a_box_is_cut_where_torchvision_cuts_it_antialiased() {
    let rects = [[10, 20, 110, 153], [0, 0, 300, 200]];
    let plan = crop_plan(&spec(32, "center_crop_antialias"), &rects).expect("plan");
    assert_eq!(plan.picked, [true, true]);
    assert_eq!(plan.chunks.len(), 1);
    let chunk = &plan.chunks[0];
    assert_eq!(
        chunk.input,
        super::super::InputSpec {
            name: "images",
            shape: [2, 3, 224, 224]
        }
    );
    let [tall, wide] = chunk.resamples.as_slice() else {
        panic!("two resamples")
    };
    assert_eq!(tall.roi, [10, 20, 100, 133]);
    assert_eq!(tall.size, [224, 297]);
    assert_eq!(tall.window, [0, 36, 224, 224]);
    assert_eq!(
        (tall.dst_offset, tall.plane, tall.row_stride),
        (0, PLANE, 224)
    );
    assert_eq!(tall.filter, Filter::Antialias);
    assert_eq!(wide.size, [336, 224]);
    assert_eq!(wide.window, [56, 0, 224, 224]);
    assert_eq!(wide.dst_offset, SQUARE);
}

#[test]
fn more_boxes_than_the_batch_go_in_calls_of_the_batch() {
    let rects = [[0, 0, 224, 224]; 5];
    let plan = crop_plan(&spec(2, "center_crop_antialias"), &rects).expect("plan");
    let shapes: Vec<[i64; 4]> = plan.chunks.iter().map(|c| c.input.shape).collect();
    assert_eq!(
        shapes,
        [[2, 3, 224, 224], [2, 3, 224, 224], [1, 3, 224, 224]]
    );
    // each call's squares start at its own input's first byte
    let offsets: Vec<usize> = plan
        .chunks
        .iter()
        .flat_map(|c| c.resamples.iter().map(|r| r.dst_offset))
        .collect();
    assert_eq!(offsets, [0, SQUARE, 0, SQUARE, 0]);
}

#[test]
fn a_box_with_no_pixel_is_not_sent_and_takes_no_square() {
    let rects = [[5, 5, 5, 50], [0, 0, 10, 10], [3, 7, 9, 7]];
    let plan = crop_plan(&spec(32, "center_crop_antialias"), &rects).expect("plan");
    assert_eq!(plan.picked, [false, true, false]);
    assert_eq!(plan.chunks.len(), 1);
    assert_eq!(plan.chunks[0].input.shape, [1, 3, 224, 224]);
    assert_eq!(plan.chunks[0].resamples[0].dst_offset, 0);
}

#[test]
fn a_recipe_outside_the_contract_is_refused() {
    assert!(crop_plan(&spec(32, "squash"), &[[0, 0, 10, 10]]).is_err());
    assert!(crop_plan(&spec(32, "letterbox"), &[[0, 0, 10, 10]]).is_ok());
}

type Table = (Vec<i64>, Vec<i32>, Vec<i64>, Vec<f32>, Vec<bool>);

fn table(out: [(&'static str, Tensor); 3]) -> Table {
    let [(a, ids), (b, scores), (c, classified)] = out;
    assert_eq!(
        [a, b, c],
        ["crop_class_ids", "crop_class_scores", "crop_classified"]
    );
    let (
        Tensor::Int32 { shape, data },
        Tensor::Fp32 {
            shape: score_shape,
            data: score_data,
        },
        Tensor::Bool { data: flags, .. },
    ) = (ids, scores, classified)
    else {
        panic!("INT32, FP32, BOOL")
    };
    (shape, data, score_shape, score_data, flags)
}

#[test]
fn each_box_gets_its_best_classes_ties_to_the_lower_column_and_an_unsent_box_zeros() {
    let first = [0.1, 0.4, 0.4, 0.1];
    let second = [0.05, 0.05, 0.2, 0.7];
    let one_call = [(2, answer(&[2, 4], &[first, second].concat()))];
    let two_calls = [(1, answer(&[1, 4], &first)), (1, answer(&[1, 4], &second))];
    for calls in [&one_call[..], &two_calls[..]] {
        let (shape, ids, score_shape, scores, flags) =
            table(outputs(&[true, false, true], 3, calls).expect("outputs"));
        assert_eq!((shape, score_shape), (vec![3, 3], vec![3, 3]));
        assert_eq!(ids, [1, 2, 0, 0, 0, 0, 3, 2, 0]);
        assert_eq!(scores, [0.4, 0.4, 0.1, 0.0, 0.0, 0.0, 0.7, 0.2, 0.05]);
        assert_eq!(flags, [true, false, true]);
    }
}

#[test]
fn a_photo_with_no_box_gets_empty_rows_of_the_asked_width() {
    let (shape, ids, score_shape, scores, flags) = table(outputs(&[], 2, &[]).expect("outputs"));
    assert_eq!((shape, score_shape), (vec![0, 2], vec![0, 2]));
    assert!(ids.is_empty() && scores.is_empty() && flags.is_empty());
}

#[test]
fn an_answer_that_is_not_a_classifiers_is_refused() {
    let refused = |answer_of: Vec<OutputTensor>, top_k: usize, what: &str| {
        let Err(why) = outputs(&[true], top_k, &[(1, answer_of)]) else {
            panic!("{what} was accepted")
        };
        assert!(why.contains(what), "{why}");
    };
    // a detector's rows
    refused(answer(&[1, 2, 6], &[0.5; 12]), 1, "not [crops, classes]");
    refused(answer(&[2, 3], &[0.5; 6]), 1, "2 rows for 1 crops");
    refused(answer(&[1, 3], &[0.5; 3]), 4, "3 classes");
    refused(answer(&[1, 2], &[0.5, f32::NAN]), 1, "not finite");
    refused(Vec::new(), 1, "no output output0");
}
