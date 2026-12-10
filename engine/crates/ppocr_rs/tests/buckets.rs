//! Shape-bucket planning (batches only among equal shapes) and the decoders of the answers.

use ppocr_rs::buckets::{Batch, Shape, batch_limit, plan_batches};
use ppocr_rs::decode::{best_classes, unshuffle_map};
use ppocr_rs::graph::lower_det;

mod common;

fn det(h: usize, w: usize) -> Shape {
    Shape::det(h, w).expect("a bucket")
}

#[test]
fn only_calls_of_one_shape_share_a_batch() {
    let requests = [
        det(64, 96),
        det(32, 32),
        det(64, 96),
        det(96, 64),
        det(64, 96),
        det(32, 32),
    ];
    let batches = plan_batches(&requests, 8);
    // In order of the first call of each shape; each call in exactly one batch, in request order.
    assert_eq!(
        batches,
        vec![
            Batch {
                shape: det(64, 96),
                indices: vec![0, 2, 4]
            },
            Batch {
                shape: det(32, 32),
                indices: vec![1, 5]
            },
            Batch {
                shape: det(96, 64),
                indices: vec![3]
            },
        ]
    );
    for b in &batches {
        assert!(b.indices.iter().all(|&i| requests[i] == b.shape));
    }
    // 64x96 and 96x64 hold as many pixels and are still not one shape.
    assert_ne!(det(64, 96), det(96, 64));
}

#[test]
fn a_group_past_the_cap_is_cut_and_a_zero_cap_is_one() {
    let requests = vec![Shape::rec(320).expect("a bucket"); 5];
    let sizes = |cap| {
        plan_batches(&requests, cap)
            .iter()
            .map(|b| b.indices.len())
            .collect::<Vec<_>>()
    };
    assert_eq!(sizes(2), [2, 2, 1]);
    assert_eq!(sizes(16), [5]);
    assert_eq!(sizes(0), [1, 1, 1, 1, 1]);
    assert!(plan_batches(&[], 4).is_empty());
}

#[test]
fn the_recogniser_widths_are_not_merged_or_padded_here() {
    let batches = plan_batches(
        &[
            Shape::Rec { w: 320 },
            Shape::Rec { w: 321 },
            Shape::Rec { w: 320 },
        ],
        8,
    );
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].indices, [0, 2]);
}

#[test]
fn a_shape_that_is_not_a_bucket_is_refused() {
    for (h, w) in [(33, 32), (32, 31), (0, 32), (1952, 32), (32, 2048)] {
        assert!(Shape::det(h, w).is_err(), "{h}x{w}");
    }
    for w in [0, 15, 2049] {
        assert!(Shape::rec(w).is_err(), "{w}");
    }
    assert_eq!(det(64, 96).input_bytes(), 3 * 64 * 96);
    assert_eq!(Shape::Rec { w: 72 }.input_bytes(), 3 * 48 * 72);
}

#[test]
fn the_batch_limit_is_the_most_images_whose_plan_fits_the_budget() {
    let (_, spec, _) = common::tiny_det();
    let program = lower_det(&spec, (64, 96)).expect("a bucket").program;
    let one = ppocr_rs::plan::arena(&program, 1)
        .expect("a plan")
        .total_bytes;
    let three = ppocr_rs::plan::arena(&program, 3)
        .expect("a plan")
        .total_bytes;
    assert_eq!(batch_limit(&program, one, 8).expect("a limit"), 1);
    assert_eq!(batch_limit(&program, three, 8).expect("a limit"), 3);
    assert_eq!(batch_limit(&program, three, 2).expect("a limit"), 2);
    // A budget below one image still serves one: the governor refuses, not the planner.
    assert_eq!(batch_limit(&program, 0, 8).expect("a limit"), 1);
}

#[test]
fn the_cells_of_the_detector_are_put_where_the_transposed_convolutions_wrote_them() {
    // One 4 x 4 cell: channel (dy1 * 2 + dx1) * 4 + (dy2 * 2 + dx2) is pixel (2 dy1 + dy2, 2 dx1 + dx2).
    let raw: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let map = unshuffle_map(&raw, (4, 4));
    let mut want = [0.0f32; 16];
    for dy1 in 0..2 {
        for dx1 in 0..2 {
            for dy2 in 0..2 {
                for dx2 in 0..2 {
                    want[(2 * dy1 + dy2) * 4 + 2 * dx1 + dx2] =
                        ((dy1 * 2 + dx1) * 4 + dy2 * 2 + dx2) as f32;
                }
            }
        }
    }
    assert_eq!(map, want);
    // Two cells side by side: the second cell is columns 4 to 7.
    let raw: Vec<f32> = (0..32).map(|v| v as f32).collect();
    let map = unshuffle_map(&raw, (4, 8));
    assert_eq!(map[4], 16.0);
    assert_eq!(map[3 * 8 + 7], 31.0);
}

#[test]
fn the_best_class_of_a_column_is_the_first_maximum_of_the_real_classes() {
    // Rows of 8 with 6 classes: the two pad columns hold a larger value that must not be read.
    let rows = [
        0.1, 0.5, 0.5, 0.2, 0.0, 0.0, 9.0, 9.0, // a tie: the first maximum
        0.9, 0.0, 0.0, 0.0, 0.0, 0.05, 9.0, 9.0,
    ];
    let (indices, scores) = best_classes(&rows, (6, 8));
    assert_eq!(indices, [1, 0]);
    assert_eq!(scores, [0.5, 0.9]);
}

#[test]
fn a_shape_not_loaded_is_made_on_its_first_call_and_the_loaded_ones_stay() {
    use ppocr_rs::buckets::{MAX_LAZY, ShapeSlots};
    let mut slots = ShapeSlots::new([(det(64, 96), "warm")]);
    let made = std::cell::Cell::new(0);
    let make = |v| {
        made.set(made.get() + 1);
        Ok::<_, ()>(v)
    };
    assert_eq!(
        slots.get_or_make(det(64, 96), || make("late")),
        Ok(&mut "warm")
    );
    assert_eq!(made.get(), 0);
    assert_eq!(
        slots.get_or_make(det(736, 992), || make("new")),
        Ok(&mut "new")
    );
    assert_eq!(
        slots.get_or_make(det(736, 992), || make("again")),
        Ok(&mut "new")
    );
    assert_eq!(made.get(), 1);
    // more shapes than MAX_LAZY: the least recently used go, the loaded one never does
    for i in 0..MAX_LAZY + 4 {
        let shape = det(96 + 32 * i, 32);
        slots
            .get_or_make(shape, || Ok::<_, ()>("lazy"))
            .expect("made");
    }
    assert!(slots.get(det(64, 96)).is_some());
    assert!(slots.get(det(736, 992)).is_none());
    assert_eq!(slots.shapes().len(), 1 + MAX_LAZY);
    assert!(slots.get(det(96 + 32 * (MAX_LAZY + 3), 32)).is_some());
}

#[test]
fn a_shape_that_fails_to_be_made_is_not_held() {
    use ppocr_rs::buckets::ShapeSlots;
    let mut slots: ShapeSlots<u8> = ShapeSlots::new([]);
    assert_eq!(slots.get_or_make(det(64, 96), || Err("no")), Err("no"));
    assert!(slots.get(det(64, 96)).is_none());
}

#[test]
fn every_size_of_the_range_reads_the_weights_of_one_program() {
    use ppocr_rs::graph::lower_rec;
    let (_, spec, _) = common::tiny_det();
    let base = lower_det(&spec, (64, 96)).expect("lowers").weights;
    for hw in [(32, 32), (96, 64), (736, 992), (992, 736), (1920, 1920)] {
        assert_eq!(
            lower_det(&spec, hw).expect("lowers").weights,
            base,
            "{hw:?}"
        );
    }
    let (_, spec, _) = common::tiny_rec();
    let base = lower_rec(&spec, 72).expect("lowers").weights;
    for w in [16, 75, 356, 1488, 2048] {
        assert_eq!(lower_rec(&spec, w).expect("lowers").weights, base, "{w}");
    }
}
