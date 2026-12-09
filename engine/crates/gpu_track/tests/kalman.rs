//! The bbox Kalman filter against values worked out by hand (Kalman 1960 recursion; state, noise
//! and parametrisation from the Gst-nvtracker documentation, "State Estimator").
//!
//! Setup: box (10, 20, 30, 40), measurement variance 4, process noise 1 (location), 2 (size),
//! 0.5 (velocity). The initial covariance is 4 on every diagonal entry (velocity included).

use gpu_track::BBox;
use gpu_track::kalman::{BboxKalman, NoiseParams};

const NOISE: NoiseParams = NoiseParams {
    process_loc: 1.0,
    process_size: 2.0,
    process_vel: 0.5,
};
const R: f64 = 4.0;

fn start() -> BboxKalman {
    BboxKalman::initiate(BBox::new(10.0, 20.0, 30.0, 40.0), NOISE, R)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

#[test]
fn initiate_sets_the_box_zero_velocity_and_the_measurement_variance() {
    let k = start();
    assert_eq!(k.state(), [10.0, 20.0, 30.0, 40.0, 0.0, 0.0]);
    let p = k.covariance();
    for (i, row) in p.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            close(*value, if i == j { 4.0 } else { 0.0 });
        }
    }
}

#[test]
fn predict_adds_velocity_to_the_corner_and_inflates_the_covariance() {
    let mut k = start();
    k.predict();
    // F P F^T + Q: var(x + dx) = 4 + 4 + 1, cov(x + dx, dx) = 4, var(dx) = 4 + 0.5, sizes 4 + 2.
    assert_eq!(k.state(), [10.0, 20.0, 30.0, 40.0, 0.0, 0.0]);
    let p = k.covariance();
    close(p[0][0], 9.0);
    close(p[1][1], 9.0);
    close(p[2][2], 6.0);
    close(p[3][3], 6.0);
    close(p[4][4], 4.5);
    close(p[5][5], 4.5);
    close(p[0][4], 4.0);
    close(p[4][0], 4.0);
    close(p[1][5], 4.0);
    close(p[0][1], 0.0);
}

#[test]
fn update_moves_the_state_by_the_gain_times_the_innovation() {
    let mut k = start();
    k.predict();
    k.update(BBox::new(12.0, 20.0, 30.0, 44.0), R);
    // Innovation (2, 0, 0, 4); S = diag(13, 13, 10, 10); gains 9/13 (x), 4/13 (dx), 6/10 (h).
    let s = k.state();
    close(s[0], 10.0 + 18.0 / 13.0);
    close(s[1], 20.0);
    close(s[2], 30.0);
    close(s[3], 42.4);
    close(s[4], 8.0 / 13.0);
    close(s[5], 0.0);
    // P' = (I - K H) P: xx = 9 - 81/13, x-dx = 4 - 36/13, dx-dx = 4.5 - 16/13, hh = 6 - 3.6.
    let p = k.covariance();
    close(p[0][0], 36.0 / 13.0);
    close(p[0][4], 16.0 / 13.0);
    close(p[4][0], 16.0 / 13.0);
    close(p[4][4], 4.5 - 16.0 / 13.0);
    close(p[3][3], 2.4);
}

#[test]
fn a_second_predict_carries_the_learned_velocity() {
    let mut k = start();
    k.predict();
    k.update(BBox::new(12.0, 20.0, 30.0, 44.0), R);
    k.predict();
    // 18/13 + 8/13 = 2, so the corner is exactly 12; the velocity is unchanged.
    let s = k.state();
    close(s[0], 12.0);
    close(s[4], 8.0 / 13.0);
    let b = k.bbox();
    assert!((b.left - 12.0).abs() < 1e-5);
}

#[test]
fn the_box_never_has_a_negative_size() {
    let k = BboxKalman::initiate(BBox::new(0.0, 0.0, -3.0, 5.0), NOISE, R);
    assert_eq!(k.bbox().width, 0.0);
    assert_eq!(k.bbox().height, 5.0);
}
