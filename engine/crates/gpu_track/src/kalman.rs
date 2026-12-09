//! The "simple bbox" Kalman filter of the Gst-nvtracker documentation (State Estimator).
//!
//! The state is `{x, y, w, h, dx, dy}` (top-left corner, size, corner velocity per frame) and the
//! measurement `{x, y, w, h}`; the model is constant velocity with one frame per step. The
//! recursion is the standard one (Kalman 1960; Bewley et al., "Simple Online and Realtime
//! Tracking", 2016, section 2.1 for its use on boxes). The documentation names the noise inputs
//! (`processNoiseVar4Loc`, `processNoiseVar4Size`, `processNoiseVar4Vel`,
//! `measurementNoiseVar4Detector`) but not the initial covariance: here it is the measurement
//! variance on every state, velocity included (a velocity is a difference of two positions), which
//! the black-box comparison on captured tracks (plan section 9.3) is to confirm.

use nalgebra::{SMatrix, SVector};

use crate::BBox;

type State = SVector<f64, 6>;
type Cov = SMatrix<f64, 6, 6>;
type Meas = SVector<f64, 4>;

/// Process noise variances, in the configuration's own terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseParams {
    /// Process noise variance of the box's top-left corner.
    pub process_loc: f64,
    /// Process noise variance of the box's width and height.
    pub process_size: f64,
    /// Process noise variance of the velocity.
    pub process_vel: f64,
}

/// A target's filter: state `{x, y, w, h, dx, dy}` and its covariance.
#[derive(Debug, Clone)]
pub struct BboxKalman {
    state: State,
    cov: Cov,
    process: Cov,
    transition: Cov,
}

impl BboxKalman {
    /// Starts a filter on a first detection, whose box variance is `measurement_var`.
    #[must_use]
    pub fn initiate(bbox: BBox, noise: NoiseParams, measurement_var: f64) -> Self {
        let state = State::new(
            f64::from(bbox.left),
            f64::from(bbox.top),
            f64::from(bbox.width),
            f64::from(bbox.height),
            0.0,
            0.0,
        );
        let mut transition = Cov::identity();
        transition[(0, 4)] = 1.0;
        transition[(1, 5)] = 1.0;
        let process = Cov::from_diagonal(&State::new(
            noise.process_loc,
            noise.process_loc,
            noise.process_size,
            noise.process_size,
            noise.process_vel,
            noise.process_vel,
        ));
        Self {
            state,
            cov: Cov::identity() * measurement_var,
            process,
            transition,
        }
    }

    /// Moves the state one frame forward: the corner advances by its velocity.
    pub fn predict(&mut self) {
        self.state = self.transition * self.state;
        self.cov = self.transition * self.cov * self.transition.transpose() + self.process;
    }

    /// Corrects the state with a measured box of variance `measurement_var`.
    ///
    /// The innovation covariance is the sum of a covariance block and a positive diagonal, so it is
    /// positive definite and invertible whenever `measurement_var` is above zero; with zero it can
    /// be singular and the update is skipped.
    pub fn update(&mut self, z: BBox, measurement_var: f64) {
        let measured = Meas::new(
            f64::from(z.left),
            f64::from(z.top),
            f64::from(z.width),
            f64::from(z.height),
        );
        let h = SMatrix::<f64, 4, 6>::identity();
        let innovation_cov =
            h * self.cov * h.transpose() + SMatrix::<f64, 4, 4>::identity() * measurement_var;
        let Some(inverse) = innovation_cov.try_inverse() else {
            return;
        };
        let gain = self.cov * h.transpose() * inverse;
        self.state += gain * (measured - h * self.state);
        self.cov = (Cov::identity() - gain * h) * self.cov;
    }

    /// The state `{x, y, w, h, dx, dy}`.
    #[must_use]
    pub fn state(&self) -> [f64; 6] {
        self.state.into()
    }

    /// The 6x6 state covariance, row by row.
    #[must_use]
    pub fn covariance(&self) -> [[f64; 6]; 6] {
        let mut rows = [[0.0; 6]; 6];
        for (i, row) in rows.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = self.cov[(i, j)];
            }
        }
        rows
    }

    /// The state's box, with a negative size clamped to zero.
    #[must_use]
    pub fn bbox(&self) -> BBox {
        BBox::new(
            self.state[0] as f32,
            self.state[1] as f32,
            self.state[2].max(0.0) as f32,
            self.state[3].max(0.0) as f32,
        )
    }
}
