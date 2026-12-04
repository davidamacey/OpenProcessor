use super::*;
use crate::kernels::Filter;

#[test]
fn a_frame_within_the_long_edge_is_the_picture() {
    for (w, h) in [(2048, 1536), (640, 480), (1, 1), (2048, 2048)] {
        assert_eq!(
            plan(w, h).expect("plan"),
            Picture {
                size: (w, h),
                resample: None
            },
            "{w} x {h}"
        );
    }
}

#[test]
fn a_larger_frame_is_resampled_with_lanczos_into_planar_rgb_that_is_then_interleaved() {
    let picture = plan(4000, 3000).expect("plan");
    assert_eq!(picture.size, (2048, 1536));
    assert_eq!(
        picture.resample,
        Some(Resample {
            roi: [0, 0, 4000, 3000],
            size: [2048, 1536],
            window: [0, 0, 2048, 1536],
            dst_offset: 0,
            plane: 2048 * 1536,
            row_stride: 2048,
            filter: Filter::Lanczos,
        })
    );
    // a portrait frame fits the same edge on its height
    assert_eq!(plan(3000, 4000).expect("plan").size, (1536, 2048));
}

#[test]
fn the_row_is_pixels_then_the_laplacian_pair_then_the_exposure_pair() {
    assert_eq!(row(12, [-3, 99], [4, 5]), [12, -3, 99, 4, 5]);
}

#[test]
fn the_outputs_are_an_int64_row_of_five_and_two_rows_of_twelve() {
    let whole: [i64; 12] = std::array::from_fn(|k| k as i64 + 1);
    let centre: [i64; 12] = std::array::from_fn(|k| 100 + k as i64);
    let [(name, tensor), (colour_name, colours)] = outputs(Signals {
        sums: [6, 1, 2, 3, 4],
        colours: [whole, centre],
    });
    assert_eq!(name, "quality_sums");
    assert_eq!(
        tensor,
        Tensor::Int64 {
            shape: vec![1, 5],
            data: vec![6, 1, 2, 3, 4]
        }
    );
    assert_eq!(colour_name, "colour_counts");
    assert_eq!(
        colours,
        Tensor::Int64 {
            shape: vec![2, 12],
            data: (1..=12).chain(100..112).collect()
        }
    );
}
