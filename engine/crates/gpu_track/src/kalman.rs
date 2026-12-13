//! The bbox Kalman filters of the Gst-nvtracker documentation (State Estimator).
//!
//! Three estimator kinds ([`EstimatorKind`]) share one recursion (Kalman 1960; Bewley et al.,
//! "Simple Online and Realtime Tracking", 2016, section 2.1 for its use on boxes), a constant
//! velocity model with one frame per step and a box measurement:
//!
//! - **Simple**: state `{x, y, w, h, dx, dy}`, `(x, y)` the top-left corner; the box's size is
//!   constant between measurements.
//! - **Regular**: state `{x, y, w, h, dx, dy, dw, dh}`, so the size has a velocity too.
//! - **Regular with the aspect ratio**: state `{x, y, a, h, dx, dy, da, dh}` with `a = w / h` and
//!   `(x, y)` the box **centre**, the form of the `DeepSORT` filter (Wojke, Bewley and Paulus, "Simple
//!   Online and Realtime Tracking with a Deep Association Metric", ICIP 2017, arXiv 1703.07402),
//!   whose reference `kalman_filter.py` (`nwojke/deep_sort` at `f08cf1dc470e`) is the oracle of
//!   `tests/fixtures/kalman_regular.json`. The documentation says only that `useAspectRatio` uses
//!   "the aspect ratio `a` and its velocity in place of `w` and `dw`"; centre against corner is this
//!   filter's choice, because a growing box then keeps its centre.
//!
//! The documentation names the fixed noise inputs (`processNoiseVar4Loc`, `processNoiseVar4Size`,
//! `processNoiseVar4Vel`, `measurementNoiseVar4Detector`) but not the initial covariance: here it
//! is the measurement variance on every state, velocity included (a velocity is a difference of two
//! positions), which the black-box comparison on captured tracks (plan section 9.3) is to confirm.
//!
//! **Height-proportional noise** ([`HeightNoise`], `noiseWeightVar4Loc` and `noiseWeightVar4Vel`):
//! the documentation says the weights make the noise proportional to the box height and that the
//! fixed process and measurement variances are then ignored; it gives no formula. The form here is
//! `DeepSORT`'s: a standard deviation of `weight * h` for the position, size and measurement
//! entries and of `velocity weight * h` for the velocities, the initial standard deviations 2 and
//! 10 times those, and fixed small values for the aspect ratio entries.

use nalgebra::{SMatrix, SVector};

use crate::BBox;

type Meas = SVector<f64, 4>;
type MeasCov = SMatrix<f64, 4, 4>;

/// A box under this height (in pixels) scales the height-proportional noise as if it had it, so a
/// collapsed or negative predicted height never gives a zero variance.
const MIN_HEIGHT: f64 = 1.0;

/// Fixed standard deviations of the aspect-ratio entries of the aspect-ratio state (the values
/// of the `DeepSORT` reference filter; the ratio is a pure number, so a box height cannot scale them).
const ASPECT_PROCESS_STD: f64 = 1e-2;
const ASPECT_VELOCITY_PROCESS_STD: f64 = 1e-5;
const ASPECT_MEASUREMENT_STD: f64 = 1e-1;
const ASPECT_INITIAL_STD: f64 = 1e-2;
const ASPECT_VELOCITY_INITIAL_STD: f64 = 1e-5;

/// Initial standard deviations are these multiples of the process ones (`DeepSORT`'s 2 and 10).
const INITIAL_POSITION_SCALE: f64 = 2.0;
const INITIAL_VELOCITY_SCALE: f64 = 10.0;

/// Which filter a target runs (`stateEstimatorType` and `useAspectRatio`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimatorKind {
    /// `SIMPLE` (1): six states, `{x, y, w, h, dx, dy}`.
    Simple,
    /// `REGULAR` (2): eight states, `{x, y, w, h, dx, dy, dw, dh}`.
    Regular,
    /// `REGULAR` with `useAspectRatio: 1`: `{x, y, a, h, dx, dy, da, dh}`, `(x, y)` the centre.
    RegularAspect,
}

/// `noiseWeightVar4Loc` and `noiseWeightVar4Vel`: the noise's standard deviations per pixel of
/// box height. Both are above zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightNoise {
    /// `noiseWeightVar4Loc`: position, size and measurement noise.
    pub loc: f64,
    /// `noiseWeightVar4Vel`: velocity noise.
    pub vel: f64,
}

/// A target's filter settings, in the configuration's own terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseParams {
    /// Which filter runs.
    pub kind: EstimatorKind,
    /// Process noise variance of the box's top-left corner (the fixed form).
    pub process_loc: f64,
    /// Process noise variance of the box's width and height (the fixed form).
    pub process_size: f64,
    /// Process noise variance of the velocities (the fixed form).
    pub process_vel: f64,
    /// When set, the noise is proportional to the box height and the three fixed variances above,
    /// and the measurement variance given to the filter, are not used.
    pub height: Option<HeightNoise>,
}

/// The recursion over `N` states and the box measurement; it knows nothing of the noise model.
#[derive(Debug, Clone)]
struct Core<const N: usize> {
    state: SVector<f64, N>,
    cov: SMatrix<f64, N, N>,
    transition: SMatrix<f64, N, N>,
}

impl<const N: usize> Core<N> {
    /// `velocity_of` lists the `(state, its velocity)` index pairs.
    fn new(
        state: SVector<f64, N>,
        cov: SMatrix<f64, N, N>,
        velocity_of: &[(usize, usize)],
    ) -> Self {
        let mut transition = SMatrix::<f64, N, N>::identity();
        for &(position, velocity) in velocity_of {
            transition[(position, velocity)] = 1.0;
        }
        Self {
            state,
            cov,
            transition,
        }
    }

    fn predict(&mut self, process: &SVector<f64, N>) {
        self.state = self.transition * self.state;
        self.cov = self.transition * self.cov * self.transition.transpose()
            + SMatrix::<f64, N, N>::from_diagonal(process);
    }

    /// The innovation covariance of the state's box entries with measurement variances `noise`.
    fn innovation_cov(&self, noise: &Meas) -> MeasCov {
        self.cov.fixed_view::<4, 4>(0, 0).into_owned() + MeasCov::from_diagonal(noise)
    }

    fn measured(&self) -> Meas {
        self.state.fixed_rows::<4>(0).into_owned()
    }

    fn update(&mut self, z: &Meas, noise: &Meas) {
        let Some(inverse) = self.innovation_cov(noise).try_inverse() else {
            return;
        };
        let gain = self.cov.fixed_view::<N, 4>(0, 0).into_owned() * inverse;
        self.state += gain * (z - self.measured());
        let mut gain_h = SMatrix::<f64, N, N>::zeros();
        gain_h.fixed_view_mut::<N, 4>(0, 0).copy_from(&gain);
        self.cov = (SMatrix::<f64, N, N>::identity() - gain_h) * self.cov;
    }

    fn gating_distance(&self, z: &Meas, noise: &Meas) -> Option<f64> {
        let d = z - self.measured();
        let solved = self.innovation_cov(noise).cholesky()?.solve(&d);
        Some(d.dot(&solved))
    }

    fn set_velocity(&mut self, dx: f64, dy: f64) {
        self.state[4] = dx;
        self.state[5] = dy;
    }

    fn state_row(&self) -> Vec<f64> {
        self.state.iter().copied().collect()
    }

    fn cov_rows(&self) -> Vec<Vec<f64>> {
        (0..N)
            .map(|i| (0..N).map(|j| self.cov[(i, j)]).collect())
            .collect()
    }
}

#[derive(Debug, Clone)]
enum Inner {
    Six(Box<Core<6>>),
    Eight(Box<Core<8>>),
}

/// The entries of a noise model, by box coordinate: `position` for `{x, y, w or a, h}`, `velocity`
/// for their velocities (a six-state filter uses the first two).
struct Parts {
    position: Meas,
    velocity: Meas,
}

/// A target's filter.
#[derive(Debug, Clone)]
pub struct BboxKalman {
    noise: NoiseParams,
    inner: Inner,
}

impl BboxKalman {
    /// Starts a filter on a first detection. `measurement_var` is the box's measurement variance
    /// (`measurementNoiseVar4Detector`), unused with height-proportional noise.
    #[must_use]
    pub fn initiate(bbox: BBox, noise: NoiseParams, measurement_var: f64) -> Self {
        let z = measurement_of(noise.kind, bbox);
        let initial = noise.initial_parts(z[3], measurement_var);
        let inner = match noise.kind {
            EstimatorKind::Simple => {
                let state = SVector::<f64, 6>::from_iterator(z.iter().copied().chain([0.0, 0.0]));
                let diagonal = SVector::<f64, 6>::from_iterator(
                    initial
                        .position
                        .iter()
                        .copied()
                        .chain(initial.velocity.iter().copied().take(2)),
                );
                Inner::Six(Box::new(Core::new(
                    state,
                    SMatrix::from_diagonal(&diagonal),
                    &[(0, 4), (1, 5)],
                )))
            }
            EstimatorKind::Regular | EstimatorKind::RegularAspect => {
                let state = SVector::<f64, 8>::from_iterator(z.iter().copied().chain([0.0; 4]));
                let diagonal = SVector::<f64, 8>::from_iterator(
                    initial
                        .position
                        .iter()
                        .copied()
                        .chain(initial.velocity.iter().copied()),
                );
                Inner::Eight(Box::new(Core::new(
                    state,
                    SMatrix::from_diagonal(&diagonal),
                    &[(0, 4), (1, 5), (2, 6), (3, 7)],
                )))
            }
        };
        Self { noise, inner }
    }

    /// Moves the state one frame forward: each state advances by its velocity.
    pub fn predict(&mut self) {
        let parts = self.noise.process_parts(self.height_state());
        match &mut self.inner {
            Inner::Six(core) => core.predict(&SVector::<f64, 6>::from_iterator(
                parts
                    .position
                    .iter()
                    .copied()
                    .chain(parts.velocity.iter().copied().take(2)),
            )),
            Inner::Eight(core) => core.predict(&SVector::<f64, 8>::from_iterator(
                parts
                    .position
                    .iter()
                    .copied()
                    .chain(parts.velocity.iter().copied()),
            )),
        }
    }

    /// Corrects the state with a measured box of variance `measurement_var`.
    ///
    /// The innovation covariance is the sum of a covariance block and a positive diagonal, so it is
    /// positive definite and invertible whenever the measurement variance is above zero; with zero
    /// it can be singular and the update is skipped.
    pub fn update(&mut self, z: BBox, measurement_var: f64) {
        let z = measurement_of(self.noise.kind, z);
        let noise = self
            .noise
            .measurement_noise(self.height_state(), measurement_var);
        match &mut self.inner {
            Inner::Six(core) => core.update(&z, &noise),
            Inner::Eight(core) => core.update(&z, &noise),
        }
    }

    /// The squared Mahalanobis distance of a measured box to the filter's predicted measurement,
    /// with the innovation covariance an update would use (the gate of Nv`DeepSORT`, `DeepSORT`'s
    /// `gating_distance`; four degrees of freedom). Meant for a state that was predicted for the
    /// frame the box was measured in. `None` when the innovation covariance is not positive
    /// definite.
    #[must_use]
    pub fn gating_distance(&self, z: BBox, measurement_var: f64) -> Option<f64> {
        let z = measurement_of(self.noise.kind, z);
        let noise = self
            .noise
            .measurement_noise(self.height_state(), measurement_var);
        match &self.inner {
            Inner::Six(core) => core.gating_distance(&z, &noise),
            Inner::Eight(core) => core.gating_distance(&z, &noise),
        }
    }

    /// Sets the velocity of the box's position, in pixels per frame, right and down (the same index in
    /// every kind: `dx` and `dy` follow the four box entries).
    pub fn set_velocity(&mut self, dx: f64, dy: f64) {
        match &mut self.inner {
            Inner::Six(core) => core.set_velocity(dx, dy),
            Inner::Eight(core) => core.set_velocity(dx, dy),
        }
    }

    /// Which filter this is.
    #[must_use]
    pub fn kind(&self) -> EstimatorKind {
        self.noise.kind
    }

    /// The state vector, in the kind's own order (see [`EstimatorKind`]).
    #[must_use]
    pub fn state(&self) -> Vec<f64> {
        match &self.inner {
            Inner::Six(core) => core.state_row(),
            Inner::Eight(core) => core.state_row(),
        }
    }

    /// The state covariance, row by row.
    #[must_use]
    pub fn covariance(&self) -> Vec<Vec<f64>> {
        match &self.inner {
            Inner::Six(core) => core.cov_rows(),
            Inner::Eight(core) => core.cov_rows(),
        }
    }

    /// The state's box, with a negative size clamped to zero.
    #[must_use]
    pub fn bbox(&self) -> BBox {
        let s = self.state();
        match self.noise.kind {
            EstimatorKind::Simple | EstimatorKind::Regular => BBox::new(
                s[0] as f32,
                s[1] as f32,
                s[2].max(0.0) as f32,
                s[3].max(0.0) as f32,
            ),
            EstimatorKind::RegularAspect => {
                let height = s[3].max(0.0);
                let width = (s[2] * height).max(0.0);
                BBox::new(
                    (s[0] - width / 2.0) as f32,
                    (s[1] - height / 2.0) as f32,
                    width as f32,
                    height as f32,
                )
            }
        }
    }

    fn height_state(&self) -> f64 {
        match &self.inner {
            Inner::Six(core) => core.state[3],
            Inner::Eight(core) => core.state[3],
        }
    }
}

/// The measurement vector of a box in the kind's coordinates.
fn measurement_of(kind: EstimatorKind, bbox: BBox) -> Meas {
    let (left, top) = (f64::from(bbox.left), f64::from(bbox.top));
    let (width, height) = (f64::from(bbox.width), f64::from(bbox.height));
    match kind {
        EstimatorKind::Simple | EstimatorKind::Regular => Meas::new(left, top, width, height),
        EstimatorKind::RegularAspect => Meas::new(
            left + width / 2.0,
            top + height / 2.0,
            width / height.max(MIN_HEIGHT),
            height,
        ),
    }
}

impl NoiseParams {
    fn aspect(&self) -> bool {
        self.kind == EstimatorKind::RegularAspect
    }

    /// The process noise variances of a state whose height is `height`.
    fn process_parts(&self, height: f64) -> Parts {
        match self.height {
            Some(w) => {
                let h = height.max(MIN_HEIGHT);
                let (sp, sv) = (w.loc * h, w.vel * h);
                self.with_aspect(
                    Meas::repeat(sp * sp),
                    Meas::repeat(sv * sv),
                    ASPECT_PROCESS_STD,
                    ASPECT_VELOCITY_PROCESS_STD,
                )
            }
            None => Parts {
                position: Meas::new(
                    self.process_loc,
                    self.process_loc,
                    self.process_size,
                    self.process_size,
                ),
                velocity: Meas::repeat(self.process_vel),
            },
        }
    }

    /// The initial covariance diagonal of a filter started on a box of height `height`.
    fn initial_parts(&self, height: f64, measurement_var: f64) -> Parts {
        match self.height {
            Some(w) => {
                let h = height.max(MIN_HEIGHT);
                let (sp, sv) = (
                    INITIAL_POSITION_SCALE * w.loc * h,
                    INITIAL_VELOCITY_SCALE * w.vel * h,
                );
                self.with_aspect(
                    Meas::repeat(sp * sp),
                    Meas::repeat(sv * sv),
                    ASPECT_INITIAL_STD,
                    ASPECT_VELOCITY_INITIAL_STD,
                )
            }
            None => Parts {
                position: Meas::repeat(measurement_var),
                velocity: Meas::repeat(measurement_var),
            },
        }
    }

    /// The measurement noise variances for a state of height `height`.
    fn measurement_noise(&self, height: f64, measurement_var: f64) -> Meas {
        match self.height {
            Some(w) => {
                let s = w.loc * height.max(MIN_HEIGHT);
                self.with_aspect(
                    Meas::repeat(s * s),
                    Meas::zeros(),
                    ASPECT_MEASUREMENT_STD,
                    0.0,
                )
                .position
            }
            None => Meas::repeat(measurement_var),
        }
    }

    /// `position` and `velocity` with the aspect-ratio entry (index 2) replaced by the fixed
    /// standard deviations when the kind keeps the aspect ratio.
    fn with_aspect(
        &self,
        mut position: Meas,
        mut velocity: Meas,
        position_std: f64,
        velocity_std: f64,
    ) -> Parts {
        if self.aspect() {
            position[2] = position_std * position_std;
            velocity[2] = velocity_std * velocity_std;
        }
        Parts { position, velocity }
    }
}
