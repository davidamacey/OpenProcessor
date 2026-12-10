//! The OCR buckets as profiles and the readers of an engine's rows.

use gpu_nn::net::cuda::DeviceSource;
use gpu_runtime::Fault;

use super::*;
use crate::models::wired::{Forward, test_support::job_of};

fn buckets() -> Vec<Shape> {
    vec![
        Shape::det(64, 96).expect("det"),
        Shape::rec(160).expect("rec"),
        Shape::det(96, 64).expect("det"),
        Shape::rec(96).expect("rec"),
    ]
}

#[test]
fn each_network_serves_its_own_buckets_in_order() {
    assert_eq!(shapes(true, &buckets()), [(64, 96), (96, 64)]);
    assert_eq!(
        shapes(false, &buckets()),
        [(REC_HEIGHT, 160), (REC_HEIGHT, 96)]
    );
    assert!(shapes(true, &[]).is_empty());
}

/// Rows `0, 1, 2, ...`: an image's row `k` is `k`, so a reordering shows.
struct Ramp {
    per_image: usize,
}

impl RowsRun for Ramp {
    fn rows(
        &mut self,
        _trailing: &[i64],
        batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        Ok((0..batch * self.per_image)
            .map(|k| (k % self.per_image) as f32)
            .collect())
    }
}

#[test]
fn the_detector_map_is_the_engines_rows_pixel_after_pixel() {
    let (h, w) = (8usize, 12usize);
    let job = job_of(1, &[2, 3, h as i64, w as i64], 0);
    let mut engine = det_forward(Ramp { per_image: h * w });
    let out = engine.forward(&[&job]).expect("answers");
    let map = &out[0][0];
    assert_eq!(map.shape, [2, 1, h as i64, w as i64]);
    let first: Vec<f32> = map
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .take(h * w)
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(first, (0..h * w).map(|k| k as f32).collect::<Vec<_>>());

    // the `rust` executor's cells are put in place, which would reorder the same rows
    let mut kernel = OcrDetForward::new(Ramp { per_image: h * w });
    let shuffled = kernel.forward(&[&job]).expect("answers");
    assert_ne!(shuffled[0][0].data, map.data);
}

#[test]
#[ignore = "red until the TensorRT rows session answers best_rows (the next commit)"]
fn the_recogniser_reads_class_rows_without_padding() {
    let (steps, classes) = (5usize, 4usize);
    // each step's row is [0, 1, 2, 3] / 10 with the best class last
    struct Steps(usize, usize);
    impl RowsRun for Steps {
        fn rows(
            &mut self,
            _trailing: &[i64],
            batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            Ok((0..batch * self.0 * self.1)
                .map(|k| (k % self.1) as f32 / 10.0)
                .collect())
        }
    }
    let job = job_of(1, &[3, 3, REC_HEIGHT as i64, 160], 0);
    let mut engine = rec_forward(Steps(steps, classes), classes);
    let out = engine.forward(&[&job]).expect("answers");
    let indices = &out[0][0];
    assert_eq!(indices.name, "indices");
    assert_eq!(indices.shape, [3, steps as i64]);
    let read: Vec<i32> = indices
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    assert!(read.iter().all(|&i| i == classes as i32 - 1), "{read:?}");
}
