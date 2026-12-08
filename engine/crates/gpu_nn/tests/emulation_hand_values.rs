//! The emulations (each kernel's arithmetic as written) against values worked out by hand: the
//! storage rounding, the reduction order, the sign and channel rules.

use gpu_nn::reference::emulate::{
    ROW_THREADS, bias, block_sum, gelu_erf, layernorm, prelu, relu, residual, silu, softmax,
};
use half::f16;

fn halves(values: &[f32]) -> Vec<f16> {
    values.iter().map(|v| f16::from_f32(*v)).collect()
}

fn bits(values: &[f16]) -> Vec<u16> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len(), "{got:?} against {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tolerance, "{got:?} against {want:?}");
    }
}

#[test]
fn the_block_has_the_kernels_thread_count() {
    // The device constant is gpu_nn's launcher's; the kernel crate's is checked by kernel_abi.
    assert_eq!(ROW_THREADS, 256);
}

#[test]
fn block_sum_adds_in_the_butterfly_order_not_in_sequence() {
    // 1e8 + 1 loses the 1 in FP32, so a sequential sum of [1e8, 1, -1e8] is 0. The butterfly pairs
    // lane 0 with lane 2 first (1e8 - 1e8 = 0), then adds lane 1's 1: the sum is 1.
    let mut values = vec![0.0f32; 64];
    values[0] = 1e8;
    values[1] = 1.0;
    values[2] = -1e8;
    assert_eq!(values.iter().sum::<f32>(), 0.0);
    assert_eq!(block_sum(&values), 1.0);
    // Exact sums stay exact across several warps.
    let ramp: Vec<f32> = (0..ROW_THREADS).map(|i| i as f32).collect();
    assert_eq!(block_sum(&ramp), 32640.0);
    assert_eq!(block_sum(&[]), 0.0);
}

#[test]
fn relu_keeps_nan_and_negative_zero_and_clamps_the_rest() {
    let got = relu(&halves(&[-1.5, 0.0, 2.5, -0.0, f32::NAN]));
    assert_eq!(
        &bits(&got)[..4],
        [0, 0, f16::from_f32(2.5).to_bits(), 0x8000]
    );
    assert!(got[4].is_nan());
    assert_eq!(relu(&[-3.0f32, 3.0]), [0.0, 3.0]);
}

#[test]
fn silu_and_gelu_round_once_to_the_storage_type() {
    // 0.7310586 sits between FP16 0.73095703125 and 0.731445...: the nearer is the first.
    assert_eq!(silu(&halves(&[1.0]))[0].to_f32(), 0.730_957_03);
    // 0.8413447 against 0.84130859375 and 0.841796875.
    assert_eq!(gelu_erf(&halves(&[1.0]))[0].to_f32(), 0.841_308_6);
    close(&silu(&[1.0f32, -1.0]), &[0.731_058_6, -0.268_941_4], 2e-7);
    close(
        &gelu_erf(&[1.0f32, -1.0, 0.0]),
        &[0.841_344_7, -0.158_655_25, 0.0],
        2e-7,
    );
}

#[test]
fn prelu_and_bias_follow_the_channel_of_each_element() {
    // Planes of 2, two channels: elements 0-1 are channel 0, 2-3 channel 1, then again.
    let x = [-1.0f32; 8];
    assert_eq!(
        prelu(&x, &[0.5, 0.25], 2, 2),
        [-0.5, -0.5, -0.25, -0.25, -0.5, -0.5, -0.25, -0.25]
    );
    // A positive element ignores its slope.
    assert_eq!(prelu(&[2.0f32, -2.0], &[0.5], 1, 1), [2.0, -1.0]);
    // Bias on a 3-channel NCHW buffer with planes of 2, two images.
    assert_eq!(
        bias(&[0.0f32; 12], &[1.0, 2.0, 3.0], 2, 3),
        [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    );
    // On a matrix whose columns are the channels, plane 1.
    assert_eq!(
        bias(&[10.0f32; 4], &[1.0, 2.0], 1, 2),
        [11.0, 12.0, 11.0, 12.0]
    );
}

#[test]
fn residual_is_the_correctly_rounded_sum() {
    // 1.0 + 2^-12 is closer to 1.0 than to the next FP16 (1 + 2^-10); 1.0 + 3 * 2^-12 is not.
    let x = halves(&[1.0, 1.0]);
    let r = halves(&[2f32.powi(-12), 3.0 * 2f32.powi(-12)]);
    assert_eq!(residual(&x, &r)[0].to_f32(), 1.0);
    assert_eq!(residual(&x, &r)[1].to_f32(), 1.000_976_6);
    assert_eq!(residual(&[1.5f32, -2.0], &[0.25, 2.0]), [1.75, 0.0]);
}

#[test]
fn layernorm_and_softmax_agree_with_python_math() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    close(
        &layernorm(&x, &[1.0; 4], &[0.0; 4], 1e-5),
        &[-1.341_635_4, -0.447_211_8, 0.447_211_8, 1.341_635_4],
        2e-6,
    );
    close(
        &layernorm(&x, &[2.0; 4], &[0.5; 4], 1e-5),
        &[-2.183_270_8, -0.394_423_6, 1.394_423_6, 3.183_270_8],
        4e-6,
    );
    close(
        &softmax(&[1.0f32, 2.0, 3.0], 3),
        &[0.090_030_57, 0.244_728_47, 0.665_240_96],
        2e-7,
    );
    // The maximum is subtracted: huge equal logits do not overflow.
    assert_eq!(softmax(&[1000.0f32, 1000.0], 2), [0.5, 0.5]);
    // FP16 rows round the probabilities once.
    assert_eq!(softmax(&halves(&[0.0, 0.0]), 2)[0].to_f32(), 0.5);
}

#[test]
fn a_row_wider_than_the_block_reduces_each_thread_stride_in_order() {
    // 300 elements: threads 0..43 hold two each (i and i + 256). Mean of 0..299 is 149.5.
    let row: Vec<f32> = (0..300).map(|i| i as f32).collect();
    let out = layernorm(&row, &vec![1.0; 300], &vec![0.0; 300], 0.0);
    let mean: f32 = out.iter().sum::<f32>() / 300.0;
    assert!(mean.abs() < 1e-5, "{mean}");
    // Biased variance of 0..299 is (300^2 - 1) / 12 = 7499.916...; its square root normalises.
    let expected = (0.0 - 149.5) / (7_499.916_7f32).sqrt();
    assert!(
        (out[0] - expected).abs() < 1e-5,
        "{} against {expected}",
        out[0]
    );
}
