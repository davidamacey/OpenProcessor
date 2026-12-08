//! Hand-computed cases of the agreement metrics: every expected number below is worked out on paper
//! from the FP16 format (10 mantissa bits, so one step in `[2^e, 2^(e+1))` is `2^(e-10)`, and
//! `2^-24` below `2^-14`).

use gpu_parity::{ParityError, Scale, compare_f16, compare_f32, scaled_excess, ulp_distance_f16};
use half::f16;

fn h(x: f64) -> f16 {
    f16::from_f64(x)
}

#[test]
fn ulp_distance_counts_representable_steps() {
    assert_eq!(ulp_distance_f16(h(1.0), h(1.0)), 0);
    assert_eq!(
        ulp_distance_f16(h(1.0), f16::from_bits(h(1.0).to_bits() + 1)),
        1
    );
    assert_eq!(ulp_distance_f16(f16::ZERO, f16::NEG_ZERO), 0);
    // The smallest subnormals either side of zero are two steps apart.
    assert_eq!(
        ulp_distance_f16(f16::from_bits(0x0001), f16::from_bits(0x8001)),
        2
    );
}

#[test]
fn nan_never_agrees_with_a_number_but_equal_bits_agree() {
    assert_eq!(ulp_distance_f16(f16::NAN, h(1.0)), u32::MAX);
    assert_eq!(ulp_distance_f16(h(1.0), f16::NAN), u32::MAX);
    assert_eq!(ulp_distance_f16(f16::NAN, f16::NAN), 0);
}

#[test]
fn scaled_excess_ignores_the_final_rounding_flip() {
    let one = h(1.0);
    assert!(scaled_excess(one, one, 1.0).abs() < f64::EPSILON);
    // One step away is the rounding's own flip, not an error.
    let next = f16::from_bits(one.to_bits() + 1);
    assert!(scaled_excess(next, one, 1.0).abs() < f64::EPSILON);
}

#[test]
fn scaled_excess_is_the_error_beyond_one_step_over_the_scale() {
    // 1.0 + 3 steps: error 3 * 2^-10, minus one step 2^-10, over 0.5 -> 2^-8.
    let three_up = f16::from_bits(h(1.0).to_bits() + 3);
    assert!((scaled_excess(three_up, h(1.0), 0.5) - 2f64.powi(-8)).abs() < 1e-18);
    // Below zero the same, by symmetry.
    let three_down = f16::from_bits(h(-1.0).to_bits() + 3);
    assert!((scaled_excess(three_down, h(-1.0), 0.5) - 2f64.powi(-8)).abs() < 1e-18);
    // At 2.0 the step is 2^-9: two steps up leaves one step, 2^-9, over a scale of 1.
    let two_up = f16::from_bits(h(2.0).to_bits() + 2);
    assert!((scaled_excess(two_up, h(2.0), 1.0) - 2f64.powi(-9)).abs() < 1e-18);
}

#[test]
fn scaled_excess_uses_the_subnormal_step_below_two_to_the_minus_14() {
    // Expected 2^-24 (the smallest subnormal), actual four of them: excess 2 * 2^-24 over 2^-20.
    let want = f16::from_bits(0x0001);
    let got = f16::from_bits(0x0004);
    assert!((scaled_excess(got, want, 2f64.powi(-20)) - 0.125).abs() < 1e-18);
}

#[test]
fn scaled_excess_is_infinite_when_it_cannot_be_judged() {
    let off = f16::from_bits(h(1.0).to_bits() + 3);
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            scaled_excess(off, h(1.0), scale).is_infinite(),
            "scale {scale}"
        );
    }
    assert!(scaled_excess(f16::NAN, h(1.0), 1.0).is_infinite());
}

#[test]
fn compare_f32_matches_the_hand_computation() {
    let a = compare_f32(&[1.0, 2.0, 3.0, 4.0], &[1.0, 2.0, 3.0, 5.0]).unwrap();
    assert_eq!((a.n, a.differing), (4, 1));
    assert!((a.differing_fraction() - 0.25).abs() < f64::EPSILON);
    assert!((a.max_abs - 1.0).abs() < f64::EPSILON);
    // |diff|2 = 1, |expected|2 = sqrt(1 + 4 + 9 + 25).
    assert!((a.rel_l2 - 1.0 / 39f64.sqrt()).abs() < 1e-15);
    assert_eq!(a.max_ulp, None);
    assert_eq!(a.max_scaled_excess, None);
}

#[test]
fn compare_f32_edges() {
    let zeros = compare_f32(&[0.0, 0.0], &[0.0, 0.0]).unwrap();
    assert!(zeros.rel_l2.abs() < f64::EPSILON);
    let only_oracle_is_zero = compare_f32(&[1.0], &[0.0]).unwrap();
    assert!(only_oracle_is_zero.rel_l2.is_infinite());
    let nan = compare_f32(&[f32::NAN, 1.0], &[0.0, 1.0]).unwrap();
    assert!(nan.max_abs.is_nan());
    // The same NaN bits on both sides agree.
    let same_nan = compare_f32(&[f32::NAN], &[f32::NAN]).unwrap();
    assert_eq!(same_nan.differing, 0);
    assert_eq!(
        compare_f32(&[], &[])
            .unwrap()
            .differing_fraction()
            .to_bits(),
        0f64.to_bits()
    );
}

#[test]
fn length_mismatches_are_errors_not_truncations() {
    assert!(matches!(
        compare_f32(&[1.0], &[1.0, 2.0]),
        Err(ParityError::LengthMismatch {
            actual: 1,
            expected: 2
        })
    ));
    assert!(matches!(
        compare_f16(&[h(1.0)], &[h(1.0), h(2.0)], Scale::Plain),
        Err(ParityError::LengthMismatch { .. })
    ));
    assert!(matches!(
        compare_f16(&[h(1.0)], &[h(1.0)], Scale::PerElement(&[1.0, 1.0])),
        Err(ParityError::LengthMismatch {
            actual: 2,
            expected: 1
        })
    ));
}

#[test]
fn compare_f16_reports_ulp_and_scaled_excess() {
    let want = [h(1.0), h(2.0), h(0.5)];
    let three_up = f16::from_bits(h(1.0).to_bits() + 3);
    let got = [three_up, h(2.0), h(0.5)];
    let plain = compare_f16(&got, &want, Scale::Plain).unwrap();
    assert_eq!(plain.max_ulp, Some(3));
    assert_eq!(plain.max_scaled_excess, None);
    assert_eq!(plain.differing, 1);
    let scaled = compare_f16(&got, &want, Scale::PerElement(&[0.5, 1.0, 1.0])).unwrap();
    assert!((scaled.max_scaled_excess.unwrap() - 2f64.powi(-8)).abs() < 1e-18);
}
