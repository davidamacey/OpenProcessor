//! The host references against values worked out by hand or by Python's `math`, one case per
//! behaviour a kernel promises: an oracle that is wrong would move every limit built on it.

use gpu_nn::reference::elementwise::{
    channel_of, gelu_erf, im2col, nchw_to_nhwc, nhwc_to_nchw, prelu, relu, silu,
};
use gpu_nn::reference::norm::{layernorm, softmax};
use gpu_nn::reference::select::{NONE, argmax, argmax_small, topk};
use gpu_nn::shape::{Im2colShape, ShapeError};

fn close(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} against {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tolerance, "{got:?} against {want:?}");
    }
}

#[test]
fn silu_and_gelu_match_python_math() {
    let silu_of = |x: &[f64]| x.iter().map(|v| silu(*v)).collect::<Vec<_>>();
    close(
        &silu_of(&[0.0, 1.0, -1.0, 2.0, -8.0]),
        &[
            0.0,
            0.731_058_578_630_004_9,
            -0.268_941_421_369_995_1,
            1.761_594_155_955_764_6,
            -0.002_682_801_043_731_825,
        ],
        1e-15,
    );
    let gelu_of = |x: &[f64]| x.iter().map(|v| gelu_erf(*v)).collect::<Vec<_>>();
    close(
        &gelu_of(&[0.0, 1.0, -1.0, 0.5, -3.0]),
        &[
            0.0,
            0.841_344_746_068_542_9,
            -0.158_655_253_931_457_07,
            0.345_731_230_637_006_56,
            -0.004_049_694_094_890_31,
        ],
        1e-15,
    );
}

#[test]
fn relu_and_prelu_keep_the_sign_rules() {
    assert_eq!(relu(-1.5), 0.0);
    assert_eq!(relu(2.5), 2.5);
    assert!(relu(f64::NAN).is_nan());
    assert_eq!(prelu(-2.0, 0.25), -0.5);
    assert_eq!(prelu(3.0, 0.25), 3.0);
    // Zero is not negative: it stays itself, whatever the slope.
    assert_eq!(prelu(0.0, 0.25), 0.0);
}

#[test]
fn the_channel_of_an_element_follows_the_plane_size() {
    // NCHW with 2 channels of 3 pixels, two images: channel 0 0 0 1 1 1 0 0 0 1 1 1.
    let channels: Vec<usize> = (0..12).map(|i| channel_of(i, 3, 2)).collect();
    assert_eq!(channels, [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]);
    // A matrix whose columns are the channels: plane 1.
    let channels: Vec<usize> = (0..6).map(|i| channel_of(i, 1, 3)).collect();
    assert_eq!(channels, [0, 1, 2, 0, 1, 2]);
}

#[test]
fn layout_transposes_by_hand() {
    // One image, 2 channels, 2 x 3 pixels: channel 0 is 0..5, channel 1 is 6..11.
    let nchw: Vec<u32> = (0..12).collect();
    let nhwc = vec![0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11];
    assert_eq!(nchw_to_nhwc(&nchw, 2, 2, 3), nhwc);
    assert_eq!(nhwc_to_nchw(&nhwc, 2, 2, 3), nchw);
    // The batch follows from the length: a second image is the first, plus 12.
    let two: Vec<u32> = (0..24).collect();
    let two_nhwc: Vec<u32> = nhwc
        .iter()
        .copied()
        .chain(nhwc.iter().map(|v| v + 12))
        .collect();
    assert_eq!(nchw_to_nhwc(&two, 2, 2, 3), two_nhwc);
    assert_eq!(nhwc_to_nchw(&two_nhwc, 2, 2, 3), two);
}

fn shape(h: usize, w: usize, c: usize, kernel: (usize, usize)) -> Im2colShape {
    Im2colShape {
        batch: 1,
        h,
        w,
        c,
        kernel,
        stride: (1, 1),
        pad: (0, 0),
        dilation: (1, 1),
    }
}

#[test]
fn im2col_without_padding() {
    let image: Vec<i32> = (1..=9).collect();
    let s = shape(3, 3, 1, (2, 2));
    assert_eq!(s.out_size(), Ok((2, 2)));
    assert_eq!(
        im2col(&image, &s, 0),
        [1, 2, 4, 5, 2, 3, 5, 6, 4, 5, 7, 8, 5, 6, 8, 9]
    );
}

#[test]
fn im2col_pads_with_the_zero_value() {
    let image = [1, 2, 3, 4];
    let s = Im2colShape {
        pad: (1, 1),
        ..shape(2, 2, 1, (3, 3))
    };
    assert_eq!(s.out_size(), Ok((2, 2)));
    #[rustfmt::skip]
    let want = [
        0, 0, 0, 0, 1, 2, 0, 3, 4,
        0, 0, 0, 1, 2, 0, 3, 4, 0,
        0, 1, 2, 0, 3, 4, 0, 0, 0,
        1, 2, 0, 3, 4, 0, 0, 0, 0,
    ];
    assert_eq!(im2col(&image, &s, 0), want);
}

#[test]
fn im2col_is_tap_major_and_honours_stride_and_dilation() {
    // Two channels: a tap's channels are contiguous, then the next tap.
    let s = shape(1, 2, 2, (1, 2));
    assert_eq!(im2col(&[1, 2, 3, 4], &s, 0), [1, 2, 3, 4]);
    // Dilation 2 along the width reads pixels 0 and 2, then 1 and 3, then 2 and 4.
    let s = Im2colShape {
        dilation: (1, 2),
        ..shape(1, 5, 1, (1, 2))
    };
    assert_eq!(s.out_size(), Ok((1, 3)));
    assert_eq!(im2col(&[1, 2, 3, 4, 5], &s, 0), [1, 3, 2, 4, 3, 5]);
    // Stride 2 with a 3-wide kernel: windows start at 0 and 2.
    let s = Im2colShape {
        stride: (1, 2),
        ..shape(1, 5, 1, (1, 3))
    };
    assert_eq!(s.out_size(), Ok((1, 2)));
    assert_eq!(im2col(&[1, 2, 3, 4, 5], &s, 0), [1, 2, 3, 3, 4, 5]);
}

#[test]
fn a_batch_adds_rows_in_image_order() {
    let s = Im2colShape {
        batch: 2,
        ..shape(1, 2, 1, (1, 2))
    };
    assert_eq!((s.input_len(), s.output_len()), (Ok(4), Ok(4)));
    assert_eq!(im2col(&[1, 2, 3, 4], &s, 0), [1, 2, 3, 4]);
}

#[test]
fn degenerate_shapes_are_refused() {
    let zero_stride = Im2colShape {
        stride: (0, 1),
        ..shape(3, 3, 1, (2, 2))
    };
    assert_eq!(zero_stride.out_size(), Err(ShapeError::Zero("stride")));
    let zero_dilation = Im2colShape {
        dilation: (1, 0),
        ..shape(3, 3, 1, (2, 2))
    };
    assert_eq!(zero_dilation.out_size(), Err(ShapeError::Zero("dilation")));
    assert_eq!(
        shape(0, 3, 1, (2, 2)).out_size(),
        Err(ShapeError::Zero("height"))
    );
    assert_eq!(
        shape(2, 3, 1, (4, 1)).out_size(),
        Err(ShapeError::KernelTooLarge("height"))
    );
    assert_eq!(
        shape(3, 2, 1, (1, 3)).out_size(),
        Err(ShapeError::KernelTooLarge("width"))
    );
}

#[test]
fn layernorm_uses_the_biased_variance() {
    // mean 2.5, biased variance 1.25; (x - 2.5) / sqrt(1.25 + 1e-5).
    let x = [1.0, 2.0, 3.0, 4.0];
    let unit = layernorm(&x, &[1.0; 4], &[0.0; 4], 1e-5);
    close(
        &unit,
        &[
            -1.341_635_419_968_926_9,
            -0.447_211_806_656_309,
            0.447_211_806_656_309,
            1.341_635_419_968_926_9,
        ],
        1e-15,
    );
    let scaled = layernorm(&x, &[2.0; 4], &[0.5; 4], 1e-5);
    close(
        &scaled,
        &[
            -2.183_270_839_937_853_8,
            -0.394_423_613_312_618,
            1.394_423_613_312_618,
            3.183_270_839_937_853_8,
        ],
        1e-15,
    );
    // Two rows are normalised independently.
    let rows = layernorm(
        &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        &[1.0; 4],
        &[0.0; 4],
        1e-5,
    );
    close(&rows[..4], &unit, 1e-15);
    assert!((rows[4] + 1.341_6).abs() < 1e-3);
}

#[test]
fn softmax_subtracts_the_maximum() {
    close(
        &softmax(&[1.0, 2.0, 3.0], 3),
        &[
            0.090_030_573_170_380_46,
            0.244_728_471_054_797_64,
            0.665_240_955_774_821_8,
        ],
        1e-15,
    );
    // Equal logits split evenly, however large; without the maximum this is inf / inf.
    assert_eq!(softmax(&[1000.0, 1000.0], 2), [0.5, 0.5]);
    // Rows are independent.
    assert_eq!(softmax(&[0.0, 0.0, 5.0, 5.0], 2), [0.5, 0.5, 0.5, 0.5]);
}

#[test]
fn argmax_takes_the_lowest_index_of_a_tie_and_skips_nan() {
    let rows = [
        1.0,
        3.0,
        3.0,
        2.0, //
        f32::NAN,
        -1.0,
        -2.0,
        f32::NAN, //
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN, //
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    assert_eq!(
        argmax(&rows, 4),
        [(1, 3.0), (1, -1.0), NONE, (0, f32::NEG_INFINITY)]
    );
    // Zeros of either sign tie; the first one's own bits come back.
    let zeros = argmax(&[-0.0, 0.0, 0.0, -0.0], 2);
    assert_eq!(zeros[0].0, 0);
    assert_eq!(zeros[0].1.to_bits(), (-0.0f32).to_bits());
    assert_eq!(zeros[1].0, 0);
    assert_eq!(zeros[1].1.to_bits(), 0.0f32.to_bits());
}

#[test]
fn the_narrow_argmax_answers_the_worked_rows() {
    let nan = f32::NAN;
    let low = f32::NEG_INFINITY;
    let rows = [
        0.5, 0.75, 0.75, 0.25, // a tie: the lower index
        -3.0, -1.0, -2.0, -1.0, // negative scores order by value
        nan, -0.0, 0.0, -1.0, // a NaN is never selected; the zeros tie and keep their bits
        0.0, -0.0, nan, low, // as above, the other zero first
        nan, nan, nan, nan, // nothing to select
        nan, nan, nan, low, // minus infinity is a score, not nothing
        low, nan, low, low,
    ];
    let got: Vec<(u32, u32)> = argmax_small(&rows, 4)
        .iter()
        .map(|(index, score)| (*index, score.to_bits()))
        .collect();
    let want: Vec<(u32, u32)> = [
        (1, 0.75f32),
        (1, -1.0),
        (1, -0.0),
        (0, 0.0),
        (u32::MAX, low),
        (3, low),
        (0, low),
    ]
    .iter()
    .map(|(index, score)| (*index, score.to_bits()))
    .collect();
    assert_eq!(got, want);
}

#[test]
fn topk_orders_by_score_then_index_and_pads() {
    assert_eq!(topk(&[3.0, 1.0, 3.0, 2.0], 4, 2), [(0, 3.0), (2, 3.0)]);
    // A NaN is never selected; a row short of k selectable scores pads.
    assert_eq!(
        topk(&[f32::NAN, 5.0, f32::NAN, 1.0], 4, 3),
        [(1, 5.0), (3, 1.0), NONE]
    );
    // Rows are independent; k larger than d pads the rest.
    assert_eq!(
        topk(&[1.0, 2.0, 9.0, 8.0], 2, 3),
        [(1, 2.0), (0, 1.0), NONE, (0, 9.0), (1, 8.0), NONE]
    );
}
