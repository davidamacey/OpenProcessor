//! The host references of the `conv` and `yolo` areas against values worked out by hand: the
//! padding and stride rules, the epilogue order, the pool window, the DFL expectation, attention
//! with equal scores and the end-to-end decode's coordinates.

use gpu_nn::reference::conv::{ConvOperands, Residual, conv, conv_first_u8, dwconv};
use gpu_nn::reference::segpose::rows_extra;
use gpu_nn::reference::yolo::{
    attn_oracle, avgpool, decode_rows, dfl, gather_scores, maxpool5, upsample2,
};
use gpu_nn::shape::{Activation, AttnShape, ConvShape, Layout, Levels, MapShape};

fn shape(
    batch: usize,
    hw: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> ConvShape {
    ConvShape {
        batch,
        h: hw,
        w: hw,
        c_in,
        c_out,
        k,
        stride,
        pad,
    }
}

fn plain<'a>(
    src: &'a [f64],
    layout: Layout,
    weight: &'a [f64],
    bias: &'a [f64],
) -> ConvOperands<'a, f64> {
    ConvOperands {
        src,
        src_layout: layout,
        weight,
        wc: 1,
        bias,
        act: Activation::None,
        residual: None,
    }
}

#[test]
fn a_3x3_box_filter_sums_its_zero_padded_neighbourhood() {
    let src: Vec<f64> = (1..=9).map(f64::from).collect();
    let s = shape(1, 3, 1, 1, 3, 1, 1);
    let out = conv(&s, &plain(&src, Layout::dense(3, 3, 1), &[1.0; 9], &[0.5]));
    // The corner sees 1 + 2 + 4 + 5, the centre everything.
    assert_eq!(out[0], 12.5);
    assert_eq!(out[4], 45.5);
    assert_eq!(out[8], 5.0 + 6.0 + 8.0 + 9.0 + 0.5);
}

/// The dense convolution of one pixel over `src` with unit weights, in the kernel's FP32 order.
fn unit_sum_f32(src: &[f32]) -> f32 {
    let c = src.len();
    let s = shape(1, 1, c, 1, 1, 1, 0);
    let weight = vec![1.0f32; c];
    let operands = ConvOperands {
        src,
        src_layout: Layout::dense(1, 1, c),
        weight: &weight,
        wc: c,
        bias: &[0.0f32],
        act: Activation::None,
        residual: None,
    };
    conv(&s, &operands)[0]
}

#[test]
fn the_dense_sum_adds_sixteen_channels_to_a_block_sum_first() {
    // 2^24 followed by 39 ones. One sequential FP32 sum loses every one (2^24 + 1 rounds back to
    // 2^24); in blocks of 16 the first block loses its 15, the second adds up to 16 and the third
    // to 8, and the block sums 2^24, 16 and 8 are exact: 16 777 240 (the exact sum is 16 777 255).
    let mut src = vec![1.0f32; 40];
    src[0] = 16_777_216.0;
    assert_eq!(unit_sum_f32(&src), 16_777_240.0);
}

#[test]
fn the_dense_sum_adds_sixteen_block_sums_to_a_group_sum_first() {
    // 2^24 in channel 0 and a one at the start of each of the 19 blocks after it, 320 channels. The
    // first group (blocks 0 to 15) loses its 15 ones next to 2^24; the second holds the remaining
    // 4 ones whole, and the total is 2^24 + 4 = 16 777 220 (sequentially 2^24; exact 16 777 235).
    let mut src = vec![0.0f32; 320];
    src[0] = 16_777_216.0;
    for block in 1..20 {
        src[16 * block] = 1.0;
    }
    assert_eq!(unit_sum_f32(&src), 16_777_220.0);
}

/// The global mean of a one-channel map of one row of `src.len()` pixels, in the kernel's FP32 order.
fn mean_f32(src: &[f32]) -> f32 {
    let shape = MapShape {
        batch: 1,
        h: 1,
        w: src.len(),
        c: 1,
    };
    avgpool(&shape, src, Layout::dense(1, src.len(), 1))[0]
}

#[test]
fn the_global_mean_adds_sixteen_pixels_to_a_block_sum_first() {
    // 2^24 followed by 39 ones: the blocks of 16 give 2^24, 16 and 8, the sum 16 777 240, the mean
    // 419 431 (a sequential sum keeps 2^24 and gives 419 430.4).
    let mut src = vec![1.0f32; 40];
    src[0] = 16_777_216.0;
    assert_eq!(mean_f32(&src), 419_431.0);
}

#[test]
fn the_global_mean_adds_sixteen_block_sums_to_a_group_sum_first() {
    // 2^24 and a one at the start of each of the 19 blocks after it, 320 pixels: the first group of
    // 256 pixels loses its 15 ones next to 2^24, the second keeps its 4, the sum is 2^24 + 4 and the
    // mean 52 428.8125 (sequentially 2^24 / 320 = 52 428.8).
    let mut src = vec![0.0f32; 320];
    src[0] = 16_777_216.0;
    for block in 1..20 {
        src[16 * block] = 1.0;
    }
    assert_eq!(mean_f32(&src), 16_777_220.0 / 320.0);
}

#[test]
fn stride_two_with_padding_one_halves_the_map_and_keeps_the_top_left_alignment() {
    let src: Vec<f64> = (0..16).map(f64::from).collect();
    let s = shape(1, 4, 1, 1, 3, 2, 1);
    assert_eq!(s.out_size(), Ok((2, 2)));
    // Weights pick the centre tap only: output (y, x) reads input (2y, 2x).
    let mut w = [0.0; 9];
    w[4] = 1.0;
    let out = conv(&s, &plain(&src, Layout::dense(4, 4, 1), &w, &[0.0]));
    assert_eq!(out, [0.0, 2.0, 8.0, 10.0]);
}

#[test]
fn the_residual_is_added_after_the_activation_and_the_bias_before_it() {
    let s = shape(1, 1, 1, 1, 1, 1, 0);
    let residual = [10.0];
    let operands = ConvOperands {
        act: Activation::Sigmoid,
        residual: Some(Residual {
            data: &residual,
            layout: Layout::dense(1, 1, 1),
        }),
        ..plain(&[0.0], Layout::dense(1, 1, 1), &[1.0], &[0.0])
    };
    assert_eq!(conv(&s, &operands), [10.5]);
    // x = 1 + 1: silu(2) = 2 / (1 + e^-2).
    let silu = ConvOperands {
        act: Activation::Silu,
        ..plain(&[1.0], Layout::dense(1, 1, 1), &[1.0], &[1.0])
    };
    let got = conv(&s, &silu)[0];
    assert!((got - 2.0 / (1.0 + (-2.0f64).exp())).abs() < 1e-15);
}

#[test]
fn a_view_with_a_wider_pixel_stride_reads_its_own_channels() {
    // Two pixels of a 4-channel buffer; the view starts at channel 1 and reads 2 channels.
    let buffer: Vec<f64> = (0..8).map(f64::from).collect();
    let s = ConvShape {
        batch: 1,
        h: 1,
        w: 2,
        c_in: 2,
        c_out: 1,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let view = &buffer[1..];
    let out = conv(
        &s,
        &plain_wc(view, Layout { pix: 4, img: 8 }, &[1.0, 10.0], 2, &[0.0]),
    );
    assert_eq!(out, [1.0 + 20.0, 5.0 + 60.0]);
}

fn plain_wc<'a>(
    src: &'a [f64],
    layout: Layout,
    weight: &'a [f64],
    wc: usize,
    bias: &'a [f64],
) -> ConvOperands<'a, f64> {
    ConvOperands {
        wc,
        ..plain(src, layout, weight, bias)
    }
}

#[test]
fn the_first_layer_divides_each_byte_by_255_and_reads_planes() {
    let s = ConvShape {
        batch: 1,
        h: 1,
        w: 1,
        c_in: 3,
        c_out: 1,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let out = conv_first_u8(
        &s,
        &[255, 0, 51],
        &[1.0f64, 2.0, 3.0],
        3,
        &[0.0],
        Activation::None,
        false,
    );
    assert!((out[0] - 1.6).abs() < 1e-15);
}

#[test]
fn a_depthwise_convolution_filters_each_channel_alone() {
    // 2 channels, a 1x2 map, 1x1 kernels: channel 0 doubles, channel 1 negates.
    let s = ConvShape {
        batch: 1,
        h: 1,
        w: 2,
        c_in: 2,
        c_out: 2,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let src = [1.0, 2.0, 3.0, 4.0];
    let out = dwconv(
        &s,
        &ConvOperands {
            wc: 2,
            ..plain(&src, Layout::dense(1, 2, 2), &[2.0, -1.0], &[0.0, 0.0])
        },
    );
    assert_eq!(out, [2.0, -2.0, 6.0, -4.0]);
}

#[test]
fn the_pool_window_is_5x5_and_pads_with_negative_infinity() {
    let mut src = vec![-1.0f64; 49];
    src[3 * 7 + 3] = 9.0;
    let out = maxpool5(
        &MapShape {
            batch: 1,
            h: 7,
            w: 7,
            c: 1,
        },
        &src,
        Layout::dense(7, 7, 1),
    );
    for y in 0..7usize {
        for x in 0..7usize {
            let inside = y.abs_diff(3) <= 2 && x.abs_diff(3) <= 2;
            assert_eq!(
                out[y * 7 + x],
                if inside { 9.0 } else { -1.0 },
                "({y}, {x})"
            );
        }
    }
    // Padding is -inf, not zero: an all-negative map keeps its negative maxima at the border.
    let corner = maxpool5(
        &MapShape {
            batch: 1,
            h: 1,
            w: 1,
            c: 1,
        },
        &[-3.0f64],
        Layout::dense(1, 1, 1),
    );
    assert_eq!(corner, [-3.0]);
}

#[test]
fn upsample_repeats_each_pixel_into_a_2x2_block() {
    let out = upsample2(
        &MapShape {
            batch: 1,
            h: 1,
            w: 2,
            c: 1,
        },
        &[1, 2],
        Layout::dense(1, 2, 1),
    );
    assert_eq!(out, [1, 1, 2, 2, 1, 1, 2, 2]);
}

#[test]
fn the_dfl_is_the_expected_bin_of_each_side() {
    // Bins [0, ln 3]: probabilities 1/4 and 3/4, expectation 3/4. Other sides are flat: 1/2.
    let three = 3.0f64.ln();
    let src = [0.0, three, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let out = dfl(
        &MapShape {
            batch: 1,
            h: 1,
            w: 1,
            c: 8,
        },
        &src,
        Layout::dense(1, 1, 8),
        2,
    );
    assert!((out[0] - 0.75).abs() < 1e-15);
    assert!(out[1..].iter().all(|v| (v - 0.5).abs() < 1e-15));
}

#[test]
fn equal_scores_average_the_values_and_the_value_channels_are_copied() {
    // 2 tokens, one head, key_dim 1, head_dim 1: q = k = 0 so both weights are 1/2.
    let qkv = [0.0, 0.0, 10.0, 0.0, 0.0, 20.0];
    let shape = AttnShape {
        batch: 1,
        tokens: 2,
        heads: 1,
        key_dim: 1,
        head_dim: 1,
        scale: 1.0,
    };
    let out = attn_oracle::<f64>(&shape, &qkv, Layout::dense(1, 2, 3));
    assert_eq!(out.ctx, [15.0, 15.0]);
    assert_eq!(out.v, [10.0, 20.0]);
}

#[test]
fn attention_follows_the_larger_score() {
    // Query 0 matches key 1 strongly: its weights are softmax([0, 20]).
    let qkv = [1.0, 0.0, 10.0, 1.0, 20.0, 20.0];
    let shape = AttnShape {
        batch: 1,
        tokens: 2,
        heads: 1,
        key_dim: 1,
        head_dim: 1,
        scale: 1.0,
    };
    let out = attn_oracle::<f64>(&shape, &qkv, Layout::dense(1, 2, 3));
    let p1 = 1.0 / (1.0 + (-20.0f64).exp());
    assert!((out.ctx[0] - (10.0 * (1.0 - p1) + 20.0 * p1)).abs() < 1e-12);
}

#[test]
fn the_decode_places_a_box_at_its_cell_centre_in_input_pixels() {
    // P3 is 2x2 (anchors 0..3), P4 and P5 are 1x1 (anchors 4 and 5); two classes, one image.
    let levels = Levels {
        widths: [2, 1, 1],
        offsets: [0, 4, 5],
        strides: [8.0, 16.0, 32.0],
    };
    let anchors = 6;
    let mut boxes = vec![0.0f32; anchors * 4];
    boxes[3 * 4..3 * 4 + 4].copy_from_slice(&[0.5, 0.25, 1.0, 2.0]);
    boxes[5 * 4..5 * 4 + 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
    // First selection ranked anchors 5 then 3; second picks candidates 1 (anchor 5, class 1) and
    // 2 (anchor 3, class 0), the candidates being rank-major `[rank][class]`.
    let first = [vec![(5u32, 0.9f32), (3, 0.8)]];
    let second = [vec![(1u32, 0.9f32), (2, 0.7)]];
    let rows = decode_rows(&boxes, anchors, 2, &levels, (&first, &second));
    // Anchor 5: cell (0, 0) of P5, centre 0.5; box (0.5 - 1, 0.5 - 1, 0.5 + 1, 0.5 + 1) * 32.
    assert_eq!(rows[..6], [-16.0, -16.0, 48.0, 48.0, 0.9, 1.0]);
    // Anchor 3: cell (x 1, y 1) of P3, centre 1.5; (1.0, 1.25, 2.5, 3.5) * 8.
    assert_eq!(rows[6..], [8.0, 10.0, 20.0, 28.0, 0.7, 0.0]);
}

#[test]
fn the_gather_lists_each_ranked_anchors_class_scores() {
    let cls: Vec<f32> = (0..12).map(|v| v as f32).collect();
    // One image of 4 anchors with 3 classes; ranks pick anchors 2 then 0.
    assert_eq!(
        gather_scores(&cls, 4, 3, &[vec![2, 0]]),
        [6.0, 7.0, 8.0, 0.0, 1.0, 2.0]
    );
}

/// A selection with nothing to select ranks `NONE` (an image whose FP16 pass overflowed leaves
/// NaN scores, which are never selected).
const NONE_ID: u32 = u32::MAX;

#[test]
fn a_rank_with_nothing_selected_gathers_nan_and_decodes_to_a_zero_row() {
    let cls: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let gathered = gather_scores(&cls, 4, 3, &[vec![2, NONE_ID]]);
    assert_eq!(gathered[..3], [6.0, 7.0, 8.0]);
    assert!(gathered[3..].iter().all(|v| v.is_nan()));

    let levels = Levels {
        widths: [2, 1, 1],
        offsets: [0, 4, 5],
        strides: [8.0, 16.0, 32.0],
    };
    let boxes = vec![1.0f32; 6 * 4];
    let first = [vec![(5u32, 0.9f32), (NONE_ID, f32::NEG_INFINITY)]];
    let second = [vec![(1u32, 0.9f32), (NONE_ID, f32::NEG_INFINITY)]];
    let rows = decode_rows(&boxes, 6, 2, &levels, (&first, &second));
    assert_eq!(rows[..6], [-16.0, -16.0, 48.0, 48.0, 0.9, 1.0]);
    assert_eq!(
        rows[6..],
        [0.0; 6],
        "the missing rank is a zero row, not a lookup"
    );
}

#[test]
fn a_rank_with_nothing_selected_has_zero_extras() {
    // One image, two anchors with two extras each, two ranks.
    let rows6 = [1.0f32; 12];
    let extra = [10.0f32, 11.0, 12.0, 13.0];
    let first = [vec![(1u32, 0.9f32), (NONE_ID, f32::NEG_INFINITY)]];
    let second = [vec![(0u32, 0.9f32), (NONE_ID, f32::NEG_INFINITY)]];
    let out = rows_extra((&rows6, &extra), (2, 1, 2, 2), (&first, &second));
    assert_eq!(out[6..8], [12.0, 13.0], "rank 0 reads anchor 1's extras");
    assert_eq!(out[14..], [0.0, 0.0], "rank 1 has none");
}
