use bytes::Bytes;

use super::*;

const RECTS: [[i64; 4]; 3] = [[158, 84, 470, 502], [0, 0, 48, 16], [938, 656, 1000, 750]];

fn crop_spec(batch: u32) -> CropEmbedSpec {
    CropEmbedSpec {
        model: "pe_crop_encoder".into(),
        size: 224,
        batch,
        crop_recipe: "letterbox".into(),
        fill: 128,
    }
}

fn answer(rows: usize, dim: usize, first: f32) -> Vec<OutputTensor> {
    let data: Vec<u8> = (0..rows * dim)
        .flat_map(|i| (first + i as f32).to_le_bytes())
        .collect();
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: vec![rows as i64, dim as i64],
        data: Bytes::from(data),
    }]
}

#[test]
fn the_frame_square_is_the_centre_of_the_shorter_edge_fit() {
    let spec = EmbedSpec {
        model: "pe".into(),
        size: 336,
        frame_recipe: "whole_frame".into(),
    };
    let (input, r) = frame_square(&spec, 1000, 750).expect("square");
    assert_eq!(input.shape, [1, 3, 336, 336]);
    // whole_square_geometry(1000, 750, 336): 448 x 336, the window from column 56
    assert_eq!((r.size, r.window), ([448, 336], [56, 0, 336, 336]));
    assert_eq!((r.dst_offset, r.plane, r.row_stride), (0, 336 * 336, 336));
    assert_eq!(r.extent(), Some(input.bytes()));
}

#[test]
fn crops_go_in_chunks_of_the_plan_batch_each_square_letterboxed_in_its_slot() {
    let plan = crop_plan(
        &crop_spec(2),
        &[None],
        &RECTS,
        Some(&[2, 7, 16]),
        &[0, 0, 0],
    )
    .expect("plan");
    assert_eq!(plan.picked, [true, true, true]);
    let sizes: Vec<[i64; 4]> = plan.chunks.iter().map(|c| c.input.shape).collect();
    assert_eq!(sizes, [[2, 3, 224, 224], [1, 3, 224, 224]]);
    let square = 3 * 224 * 224;
    let [first, second] = &plan.chunks[0].resamples[..] else {
        panic!("two squares in the first call");
    };
    // letterbox_geometry(312, 418, 224) = 167 x 224 at left 28; (48, 16) = 224 x 75 at top 74
    assert_eq!(first.roi, [158, 84, 312, 418]);
    assert_eq!((first.size, first.dst_offset), ([167, 224], 28));
    assert_eq!(second.roi, [0, 0, 48, 16]);
    assert_eq!(
        (second.size, second.dst_offset),
        ([224, 75], square + 74 * 224)
    );
    let third = &plan.chunks[1].resamples[0];
    assert_eq!(
        (third.roi, third.size, third.dst_offset),
        ([938, 656, 62, 94], [148, 224], 38)
    );
    for c in &plan.chunks {
        assert_eq!(c.fill, 128);
        for r in &c.resamples {
            assert!(r.extent().expect("extent") <= c.input.bytes());
        }
    }
    let one = crop_plan(&crop_spec(32), &[None], &RECTS, None, &[]).expect("plan");
    assert_eq!(one.chunks.len(), 1);
    assert!(
        crop_plan(&crop_spec(32), &[None], &[], None, &[])
            .expect("plan")
            .chunks
            .is_empty()
    );
}

#[test]
fn embed_classes_picks_the_wanted_detections_only() {
    let wanted = BTreeSet::from([2, 16]);
    let plan = crop_plan(
        &crop_spec(32),
        &[Some(&wanted)],
        &RECTS,
        Some(&[2, 7, 16]),
        &[0, 0, 0],
    )
    .expect("plan");
    assert_eq!(plan.picked, [true, false, true]);
    let rois: Vec<[i64; 4]> = plan.chunks[0].resamples.iter().map(|r| r.roi).collect();
    assert_eq!(rois, [[158, 84, 312, 418], [938, 656, 62, 94]]);
}

#[test]
fn each_detectors_own_set_picks_its_own_boxes_and_a_detector_with_no_set_keeps_all() {
    let main = BTreeSet::from([2]);
    let second = BTreeSet::from([16]);
    // classes 2, 7, 16 of the main detector, then 2, 16, 7 of the second, then 2, 7, 16 of a third
    // with no set
    let classes = [2, 7, 16, 2, 16, 7, 2, 7, 16];
    let rects = [RECTS[0], RECTS[1], RECTS[2]].repeat(3);
    let sources = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    let plan = crop_plan(
        &crop_spec(32),
        &[Some(&main), Some(&second), None],
        &rects,
        Some(&classes),
        &sources,
    )
    .expect("plan");
    assert_eq!(
        plan.picked,
        [true, false, false, false, true, false, true, true, true],
        "class 2 only of the main, class 16 only of the second, all of the third"
    );
}

#[test]
fn the_vectors_of_every_call_are_joined_and_nothing_picked_is_zero_by_zero() {
    let [vectors, embedded] = crop_outputs(
        &[true, false, true],
        &[answer(1, 4, 0.0), answer(1, 4, 10.0)],
    )
    .expect("outputs");
    assert_eq!(
        vectors,
        (
            "crop_embeddings",
            Tensor::Fp32 {
                shape: vec![2, 4],
                data: vec![0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0]
            }
        )
    );
    assert_eq!(
        embedded.1,
        Tensor::Bool {
            shape: vec![3],
            data: vec![true, false, true]
        }
    );
    let [none, _] = crop_outputs(&[false], &[]).expect("outputs");
    assert_eq!(
        none.1,
        Tensor::Fp32 {
            shape: vec![0, 0],
            data: vec![]
        }
    );
    assert!(crop_outputs(&[true, true], &[answer(1, 4, 0.0), answer(1, 8, 0.0)]).is_err());
    assert_eq!(
        whole_embedding(&answer(1, 3, 5.0)).expect("vector"),
        Tensor::Fp32 {
            shape: vec![3],
            data: vec![5.0, 6.0, 7.0]
        }
    );
    assert!(whole_embedding(&answer(0, 3, 0.0)).is_err());
}

fn frame_spec(recipe: &str) -> EmbedSpec {
    EmbedSpec {
        model: "m".into(),
        size: 256,
        frame_recipe: recipe.into(),
    }
}

#[test]
fn whole_frame_stays_antialiased_and_whole_frame_bilinear_is_the_plain_triangle() {
    let (_, kept) = frame_square(&frame_spec("whole_frame"), 1000, 750).expect("square");
    let (_, plain) = frame_square(&frame_spec("whole_frame_bilinear"), 1000, 750).expect("square");
    assert_eq!(kept.filter, Filter::Antialias);
    assert_eq!(plain.filter, Filter::Bilinear);
    assert_eq!(
        Resample {
            filter: Filter::Antialias,
            ..plain
        },
        kept,
        "only the filter differs"
    );
    assert!(frame_square(&frame_spec("whole"), 1000, 750).is_err());
}

#[test]
fn center_crop_bilinear_writes_the_whole_centred_square_of_each_box_and_needs_no_fill() {
    let mut spec = crop_spec(2);
    spec.size = 256;
    spec.crop_recipe = "center_crop_bilinear".into();
    spec.fill = 0;
    let plan = crop_plan(&spec, &[None], &RECTS, None, &[]).expect("plan");
    let square = 3 * 256 * 256;
    let [first, second] = &plan.chunks[0].resamples[..] else {
        panic!("two squares in the first call");
    };
    // whole_square_geometry(312, 418, 256): 256 x 343 (rounded half to even), the window from row 43
    assert_eq!(first.roi, [158, 84, 312, 418]);
    assert_eq!((first.size, first.window), ([256, 343], [0, 43, 256, 256]));
    assert_eq!((first.dst_offset, first.filter), (0, Filter::Bilinear));
    // (48, 16) is 768 x 256 scaled, the window from column 256
    assert_eq!(second.size, [768, 256]);
    assert_eq!(second.window, [256, 0, 256, 256]);
    assert_eq!(second.dst_offset, square);
    for r in plan.chunks.iter().flat_map(|c| &c.resamples) {
        assert_eq!((r.plane, r.row_stride), (256 * 256, 256));
        assert_eq!(
            r.extent(),
            Some(r.dst_offset + square),
            "every byte written"
        );
    }
}

#[test]
fn letterbox_keeps_its_fill_window_and_antialias() {
    let plan = crop_plan(&crop_spec(32), &[None], &RECTS, None, &[]).expect("plan");
    for r in &plan.chunks[0].resamples {
        assert_eq!(r.filter, Filter::Antialias);
        assert_eq!(r.window[..2], [0, 0]);
    }
    assert_eq!(plan.chunks[0].fill, 128);
}

#[test]
fn an_unknown_recipe_is_refused() {
    let mut spec = crop_spec(32);
    spec.crop_recipe = "centre".into();
    assert!(crop_plan(&spec, &[None], &RECTS, None, &[]).is_err());
}
