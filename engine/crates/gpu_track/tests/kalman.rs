//! The bbox Kalman filters against values worked out by hand (Kalman 1960 recursion; state, noise
//! and parametrisation from the Gst-nvtracker documentation, "State Estimator") and, for the
//! height-proportional aspect-ratio filter, against the `DeepSORT` filter's numbers
//! (`fixtures/kalman_regular.json`, provenance in its header).
//!
//! Setup: box (10, 20, 30, 40), measurement variance 4, process noise 1 (location), 2 (size),
//! 0.5 (velocity). The initial covariance is 4 on every diagonal entry (velocity included).

use gpu_track::BBox;
use gpu_track::kalman::{BboxKalman, EstimatorKind, HeightNoise, NoiseParams};
use serde::Deserialize;

const NOISE: NoiseParams = NoiseParams {
    kind: EstimatorKind::Simple,
    process_loc: 1.0,
    process_size: 2.0,
    process_vel: 0.5,
    height: None,
};
const REGULAR: NoiseParams = NoiseParams {
    kind: EstimatorKind::Regular,
    ..NOISE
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

fn regular() -> BboxKalman {
    BboxKalman::initiate(BBox::new(10.0, 20.0, 30.0, 40.0), REGULAR, R)
}

#[test]
fn the_simple_filter_keeps_six_states_and_the_regular_one_eight() {
    assert_eq!(start().state().len(), 6);
    assert_eq!(start().kind(), EstimatorKind::Simple);
    assert_eq!(regular().state().len(), 8);
    assert_eq!(regular().kind(), EstimatorKind::Regular);
    assert_eq!(regular().covariance().len(), 8);
}

#[test]
fn the_regular_filter_predicts_a_growing_box_forward() {
    let mut simple = start();
    let mut regular = regular();
    for step in 1..=4 {
        let grown = BBox::new(
            10.0,
            20.0,
            30.0 + 2.0 * step as f32,
            40.0 + 4.0 * step as f32,
        );
        for k in [&mut simple, &mut regular] {
            k.predict();
            k.update(grown, R);
        }
    }
    simple.predict();
    regular.predict();
    // The last measurement was 38 x 56; the simple filter keeps that size, the regular one has
    // learned that the box grows 2 and 4 pixels a frame and carries it on.
    assert!(simple.bbox().height < 56.5, "{:?}", simple.bbox());
    assert!(regular.bbox().width > 39.0, "{:?}", regular.bbox());
    assert!(regular.bbox().height > 58.0, "{:?}", regular.bbox());
}

#[test]
fn the_regular_filter_has_the_hand_worked_covariance() {
    let mut k = regular();
    k.predict();
    // F P F^T + Q with P = 4 I: var(x) = 4 + 4 + 1, var(w) = 4 + 4 + 2, var(dx) = 4 + 0.5 and the
    // size velocities get the velocity noise too.
    let p = k.covariance();
    close(p[0][0], 9.0);
    close(p[2][2], 10.0);
    close(p[3][3], 10.0);
    close(p[4][4], 4.5);
    close(p[6][6], 4.5);
    close(p[7][7], 4.5);
    close(p[2][6], 4.0);
}

fn height_noise() -> NoiseParams {
    NoiseParams {
        height: Some(HeightNoise {
            loc: 0.05,
            vel: 0.00625,
        }),
        ..NOISE
    }
}

#[test]
fn the_aspect_ratio_filter_returns_the_box_it_was_given_and_keeps_width_as_ratio_times_height() {
    let noise = NoiseParams {
        kind: EstimatorKind::RegularAspect,
        ..height_noise()
    };
    let mut k = BboxKalman::initiate(BBox::new(10.0, 20.0, 30.0, 40.0), noise, R);
    let s = k.state();
    assert_eq!(s.len(), 8);
    close(s[0], 25.0); // the centre
    close(s[1], 40.0);
    close(s[2], 0.75); // the ratio
    close(s[3], 40.0);
    let b = k.bbox();
    for (got, want) in [
        (b.left, 10.0),
        (b.top, 20.0),
        (b.width, 30.0),
        (b.height, 40.0),
    ] {
        assert!((got - want).abs() < 1e-4, "{b:?}");
    }
    for step in 1..=3 {
        k.predict();
        k.update(
            BBox::new(
                10.0,
                20.0,
                30.0 + 3.0 * step as f32,
                40.0 + 4.0 * step as f32,
            ),
            R,
        );
    }
    k.predict();
    let (s, b) = (k.state(), k.bbox());
    assert!(
        (f64::from(b.width) - s[2] * s[3]).abs() < 1e-3,
        "{b:?} {s:?}"
    );
    assert!((f64::from(b.height) - s[3]).abs() < 1e-3);
    // The centre is the state's, whatever the size.
    assert!((f64::from(b.left + b.width / 2.0) - s[0]).abs() < 1e-3);
    assert!((f64::from(b.top + b.height / 2.0) - s[1]).abs() < 1e-3);
}

#[test]
fn height_proportional_noise_is_four_times_the_variance_for_a_box_twice_as_tall() {
    for kind in [
        EstimatorKind::Simple,
        EstimatorKind::Regular,
        EstimatorKind::RegularAspect,
    ] {
        let noise = NoiseParams {
            kind,
            ..height_noise()
        };
        let mut short = BboxKalman::initiate(BBox::new(0.0, 0.0, 20.0, 50.0), noise, R);
        let mut tall = BboxKalman::initiate(BBox::new(0.0, 0.0, 40.0, 100.0), noise, R);
        let (a, b) = (short.covariance(), tall.covariance());
        close(b[0][0], 4.0 * a[0][0]);
        close(b[4][4], 4.0 * a[4][4]);
        close(b[3][3], 4.0 * a[3][3]);
        short.predict();
        tall.predict();
        let (a, b) = (short.covariance(), tall.covariance());
        for i in [0, 1, 3, 4, 5] {
            assert!(
                (b[i][i] - 4.0 * a[i][i]).abs() <= 1e-9 * b[i][i],
                "{kind:?} state {i}: {} against {}",
                b[i][i],
                a[i][i]
            );
        }
    }
}

#[test]
fn height_proportional_noise_ignores_the_fixed_variances() {
    let heavy = NoiseParams {
        process_loc: 500.0,
        process_size: 500.0,
        process_vel: 500.0,
        ..height_noise()
    };
    let mut a = BboxKalman::initiate(BBox::new(10.0, 20.0, 30.0, 40.0), heavy, 1000.0);
    let mut b = BboxKalman::initiate(BBox::new(10.0, 20.0, 30.0, 40.0), height_noise(), R);
    a.predict();
    b.predict();
    a.update(BBox::new(12.0, 20.0, 30.0, 44.0), 1000.0);
    b.update(BBox::new(12.0, 20.0, 30.0, 44.0), R);
    assert_eq!(a.state(), b.state());
    assert_eq!(a.covariance(), b.covariance());
}

#[test]
fn the_gating_distance_is_the_squared_mahalanobis_distance_to_the_predicted_box() {
    let mut k = start();
    k.predict();
    // The innovation covariance is diag(9 + 4, 9 + 4, 6 + 4, 6 + 4) over the box entries.
    close(
        k.gating_distance(BBox::new(10.0, 20.0, 30.0, 40.0), R)
            .unwrap(),
        0.0,
    );
    close(
        k.gating_distance(BBox::new(13.0, 20.0, 30.0, 40.0), R)
            .unwrap(),
        9.0 / 13.0,
    );
    close(
        k.gating_distance(BBox::new(10.0, 20.0, 34.0, 40.0), R)
            .unwrap(),
        16.0 / 10.0,
    );
    // The measurement variance is part of the covariance.
    close(
        k.gating_distance(BBox::new(13.0, 20.0, 30.0, 40.0), 12.0)
            .unwrap(),
        9.0 / 21.0,
    );
}

#[derive(Deserialize)]
struct Fixture {
    weights: Weights,
    scenarios: Vec<Scenario>,
}

#[derive(Deserialize)]
struct Weights {
    position: f64,
    velocity: f64,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    op: String,
    #[serde(rename = "box")]
    bbox: Option<[f32; 4]>,
    mean: Option<Vec<f64>>,
    cov: Option<Vec<Vec<f64>>>,
    boxes: Option<Vec<[f32; 4]>>,
    distances: Option<Vec<f64>>,
}

fn rect(b: [f32; 4]) -> BBox {
    BBox::new(b[0], b[1], b[2], b[3])
}

fn near(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
        "{what}: {got} != {want}"
    );
}

#[test]
fn the_aspect_ratio_filter_matches_the_deepsort_filter() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("fixtures/kalman_regular.json")).unwrap();
    let noise = NoiseParams {
        kind: EstimatorKind::RegularAspect,
        height: Some(HeightNoise {
            loc: fixture.weights.position,
            vel: fixture.weights.velocity,
        }),
        ..NOISE
    };
    for scenario in &fixture.scenarios {
        let mut k: Option<BboxKalman> = None;
        for (n, step) in scenario.steps.iter().enumerate() {
            let at = |what: &str| format!("{} step {n} ({}) {what}", scenario.name, step.op);
            match step.op.as_str() {
                "initiate" => k = Some(BboxKalman::initiate(rect(step.bbox.unwrap()), noise, R)),
                "predict" => k.as_mut().unwrap().predict(),
                "update" => k.as_mut().unwrap().update(rect(step.bbox.unwrap()), R),
                "gate" => {
                    let k = k.as_ref().unwrap();
                    let want = step.distances.as_ref().unwrap();
                    for (b, d) in step.boxes.as_ref().unwrap().iter().zip(want) {
                        near(k.gating_distance(rect(*b), R).unwrap(), *d, &at("distance"));
                    }
                    continue;
                }
                other => panic!("unknown op {other}"),
            }
            let k = k.as_ref().unwrap();
            for (i, want) in step.mean.as_ref().unwrap().iter().enumerate() {
                near(k.state()[i], *want, &at(&format!("mean {i}")));
            }
            for (i, row) in step.cov.as_ref().unwrap().iter().enumerate() {
                for (j, want) in row.iter().enumerate() {
                    near(k.covariance()[i][j], *want, &at(&format!("cov {i},{j}")));
                }
            }
        }
    }
}
