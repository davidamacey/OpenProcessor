//! Five-point alignment (`frame_engine/faces/alignment.py`): the similarity from a face's five
//! landmarks to the ArcFace template (Umeyama's least squares, scale estimated, as scikit-image's
//! `_umeyama` and so InsightFace's `estimate_norm`), its inverse, and the warp kernel's taps.
//!
//! The SVD is `nalgebra`'s (<https://docs.rs/nalgebra/0.35.0/nalgebra/linalg/struct.SVD.html>,
//! `try_new`, singular values in descending order as LAPACK's `gesdd` gives them). The result
//! does not depend on the singular vectors' signs: every product here pairs a left vector with
//! its right one. Sums run in the order numpy's reductions run them on five rows; the reference's
//! two small matrix products go through BLAS, whose order is the library's, so the forward matrix
//! matches the reference to its last bits, not always to the bit (the golden test states the
//! bound).
//!
//! [`landmark_crop`] is the other crop of a face: MediaPipe's Face Landmarker crop for the 256 x 256
//! landmarker (`FaceMesh` V2), from the detector's box and its two eye points. The rule is read from
//! MediaPipe's own sources at tag `v1.3.0` (the graph of the bundle pinned in `ATTRIBUTION.md`):
//!
//! - `face_detector_graph.cc` lines 239-252: the rect is rotated by the vector from keypoint 0 to
//!   keypoint 1 (the eye on the observer's left to the one on the right; SCRFD's points 0 and 1 are
//!   the same two eyes) to a target angle of 0, then scaled by 1.5 on each axis, with no square rule
//!   and no shift.
//! - `detections_to_rects_calculator.cc` lines 66-76 (the rect is the box's centre and size) and
//!   309-328 (`rotation = NormalizeRadians(0 - atan2(-(y1 - y0), x1 - x0))` in image pixels);
//!   `rect_transformation_calculator.cc` lines 35-37 (`NormalizeRadians`) and 205-245 (width and
//!   height times the scale; a zero shift moves nothing).
//! - `image_to_tensor_utils.cc` lines 38-52 (`GetRoi`: the rect in pixels) and 54-60 (`PadRoi`
//!   pads nothing: `keep_aspect_ratio` is unset in `image_preprocessing_graph.cc` lines 76-116);
//!   `image_to_tensor_converter_opencv.cc` lines 135-158: the rect's corners (`cv::boxPoints`) go
//!   to the output's corners `(0, S)`, `(0, 0)`, `(S, 0)`, `(S, S)` and `cv::warpPerspective` reads
//!   one bilinear sample per output pixel (`cv::INTER_LINEAR`, the default of
//!   `image_to_tensor_converter_opencv.h` line 32) at the output index mapped back, so output index
//!   `(u, v)` reads `centre + R(rotation) ((u / S - 1/2) width, (v / S - 1/2) height)`. The warp
//!   kernel reads its map the same way (one tap at the output index).
//! - `landmark_projection_calculator.cc` lines 102-125 with `image_to_tensor_utils.cc` lines 116-199
//!   (`GetRotatedSubRectToRectTransformMatrix`): a landmark `(x, y)` of the crop, divided by `S`
//!   (`face_landmarks_detector_graph.cc` lines 134-138), goes back to the image by that same map;
//!   `landmarks_to_tensor_calculator.cc` lines 36-50 and 120-135 scale it to image pixels, which is
//!   what the blendshape model reads (`face_blendshapes_graph.cc` lines 136-148).
//!
//! The landmarker reads the crop turned 180 degrees (`faces_rs::facemesh::TURNED`), so the warp's map
//! is the straight one composed with the turn `u -> S - 1 - u` on both axes; the landmarks it answers
//! are in the straight crop. One difference stays: MediaPipe's converter replicates the border
//! (`BORDER_REPLICATE`, the default of `image_to_tensor_utils.cc` lines 242-251) and the warp kernel
//! reads 0 outside the frame, so a crop that passes the frame's edge differs there (kernel sources are
//! not edited by this lane).

use nalgebra::{Matrix2, Matrix3, SVD, Vector2};

/// The recogniser's input side.
pub const ARCFACE_SIZE: usize = 112;
/// The ArcFace template (InsightFace `utils/face_align.py` `arcface_dst`): left eye, right eye,
/// nose tip, left and right mouth corners, in 112 x 112 output pixels.
pub const ARCFACE_DST: [[f64; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];
/// Upper bound of the per-axis tap count.
pub const MAX_SAMPLES: i32 = 16;

/// A 2 x 3 affine map, rows `[a, b, tx]`, `[c, d, ty]`.
pub type Affine = [[f64; 3]; 2];

/// What the warp kernel reads for one face: its output-to-source map (`[6]` float32), its taps
/// per axis, and whether the landmarks gave a usable transform (a face without one is not
/// embedded).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceWarp {
    /// The output-to-source map, `a, b, tx, c, d, ty`.
    pub inv: [f32; 6],
    /// Bilinear taps per axis per output pixel.
    pub taps: i32,
    /// Whether the landmarks gave a usable transform.
    pub ok: bool,
}

/// The determinant of a 2 x 2 matrix as LAPACK's partial-pivot LU gives it (`np.linalg.det`),
/// so its sign at a near-singular matrix is the reference's.
fn det2(m: [[f64; 2]; 2]) -> f64 {
    let [[a, b], [c, d]] = m;
    if c.abs() > a.abs() {
        -(c * (b - a / c * d))
    } else if a == 0.0 {
        0.0
    } else {
        a * (d - c / a * b)
    }
}

fn mat2(m: &Matrix2<f64>) -> [[f64; 2]; 2] {
    [[m[(0, 0)], m[(0, 1)]], [m[(1, 0)], m[(1, 1)]]]
}

/// Column means of five points, summed in row order and divided by five (`ndarray.mean(0)`).
fn mean(p: &[[f64; 2]; 5]) -> [f64; 2] {
    let sum = |j: usize| p.iter().fold(0.0, |acc, r| acc + r[j]);
    [sum(0) / 5.0, sum(1) / 5.0]
}

fn demean(p: &[[f64; 2]; 5]) -> ([[f64; 2]; 5], [f64; 2]) {
    let m = mean(p);
    (p.map(|r| [r[0] - m[0], r[1] - m[1]]), m)
}

/// `var(axis=0).sum()` of demeaned points: each column's mean of squared deviations.
fn var_sum(p: &[[f64; 2]; 5]) -> f64 {
    let m = mean(p);
    let var = |j: usize| {
        p.iter().fold(0.0, |acc, r| {
            let x = r[j] - m[j];
            acc + x * x
        }) / 5.0
    };
    var(0) + var(1)
}

/// The rotation part `u diag(d) v` per the reference's rank cases; `None` at rank 0.
fn rotation(
    svd: &SVD<f64, nalgebra::U2, nalgebra::U2>,
    a_det: f64,
) -> Option<(Matrix2<f64>, [f64; 2])> {
    let (u, vt) = (svd.u?, svd.v_t?);
    let s = svd.singular_values;
    let tol = s[0].max(s[1]) * 2.0 * f64::EPSILON;
    let rank = s.iter().filter(|v| **v > tol).count();
    let d = [1.0, if a_det < 0.0 { -1.0 } else { 1.0 }];
    let diag = |d1: f64| Matrix2::from_diagonal(&Vector2::new(1.0, d1));
    match rank {
        0 => None,
        1 if det2(mat2(&u)) * det2(mat2(&vt)) > 0.0 => Some((u * vt, d)),
        1 => Some((u * diag(-1.0) * vt, d)),
        _ => Some((u * diag(d[1]) * vt, d)),
    }
}

/// `umeyama(src, ARCFACE_DST)[:2]` as `estimate`: the forward map of one face's landmarks (source
/// pixels to the 112 output). NaN at a degenerate set (rank 0); an error where numpy's SVD
/// fails (a non-finite landmark).
///
/// # Errors
///
/// A landmark is not finite: numpy's SVD does not converge on it.
pub fn estimate(src: &[[f64; 2]; 5]) -> Result<Affine, String> {
    let (src_d, src_mean) = demean(src);
    let (dst_d, dst_mean) = demean(&ARCFACE_DST);
    let mut a = Matrix2::zeros();
    for i in 0..2 {
        for j in 0..2 {
            a[(i, j)] = (0..5).fold(0.0, |acc, k| acc + dst_d[k][i] * src_d[k][j]) / 5.0;
        }
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err("the landmarks are not finite: SVD did not converge".into());
    }
    let svd = SVD::try_new(a, true, true, f64::EPSILON, 0).ok_or("SVD did not converge")?;
    let Some((t, d)) = rotation(&svd, det2(mat2(&a))) else {
        return Ok([[f64::NAN; 3]; 2]);
    };
    let s = svd.singular_values;
    let scale = 1.0 / var_sum(&src_d) * (s[0] * d[0] + s[1] * d[1]);
    let mut out = [[0.0; 3]; 2];
    for (i, row) in out.iter_mut().enumerate() {
        let moved = t[(i, 0)] * src_mean[0] + t[(i, 1)] * src_mean[1];
        *row = [
            t[(i, 0)] * scale,
            t[(i, 1)] * scale,
            dst_mean[i] - scale * moved,
        ];
    }
    Ok(out)
}

/// The map from output pixels back to source pixels; `None` when `forward` has no inverse.
pub fn inverse(forward: &Affine) -> Option<Affine> {
    let [[a, b, tx], [c, d, ty]] = *forward;
    let inv = Matrix3::new(a, b, tx, c, d, ty, 0.0, 0.0, 1.0).try_inverse()?;
    Some([
        [inv[(0, 0)], inv[(0, 1)], inv[(0, 2)]],
        [inv[(1, 0)], inv[(1, 1)], inv[(1, 2)]],
    ])
}

/// Taps per axis for one face: the source pixels one output pixel spans, rounded up.
pub fn samples(inv: &Affine) -> i32 {
    let span = det2([[inv[0][0], inv[0][1]], [inv[1][0], inv[1][1]]])
        .abs()
        .sqrt();
    if !span.is_finite() {
        return 1;
    }
    (span - 1e-6).ceil().clamp(1.0, f64::from(MAX_SAMPLES)) as i32
}

/// `warp_params` for one face's landmarks (`x, y` five times, float32 as the detector gave them).
///
/// # Errors
///
/// As [`estimate`].
pub fn warp_params(landmarks: &[f32; 10]) -> Result<FaceWarp, String> {
    let mut src = [[0.0; 2]; 5];
    for (k, p) in src.iter_mut().enumerate() {
        *p = [f64::from(landmarks[2 * k]), f64::from(landmarks[2 * k + 1])];
    }
    let fwd = estimate(&src)?;
    let unusable = FaceWarp {
        inv: [0.0; 6],
        taps: 1,
        ok: false,
    };
    let finite = fwd.iter().flatten().all(|v| v.is_finite());
    if !finite || det2([[fwd[0][0], fwd[0][1]], [fwd[1][0], fwd[1][1]]]).abs() < 1e-12 {
        return Ok(unusable);
    }
    let Some(m) = inverse(&fwd) else {
        return Ok(unusable);
    };
    let flat = [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]];
    Ok(FaceWarp {
        inv: flat.map(|v| v as f32),
        taps: samples(&m),
        ok: true,
    })
}

/// The landmarker's crop side: `FaceMesh` V2 reads `[1, 256, 256, 3]`.
pub const LANDMARK_SIZE: u32 = 256;

/// MediaPipe's scale of the detector's rect on each axis (`face_detector_graph.cc` line 250).
pub const LANDMARK_SCALE: f64 = 1.5;

/// MediaPipe's landmarker crop of one face: a rect of the frame, rotated so the eyes are level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandmarkCrop {
    /// The rect's centre, frame pixels.
    pub centre: [f64; 2],
    /// The rect's width and height, frame pixels: the box's, times [`LANDMARK_SCALE`].
    pub size: [f64; 2],
    /// The rect's rotation, radians in `[-pi, pi)`.
    pub rotation: f64,
}

/// `NormalizeRadians` of `rect_transformation_calculator.cc` lines 35-37.
fn normalize_radians(angle: f64) -> f64 {
    use std::f64::consts::PI;
    angle - 2.0 * PI * ((angle + PI) / (2.0 * PI)).floor()
}

/// The landmarker crop of a face with box `[x1, y1, x2, y2]` and the detector's five points (`x, y`
/// each, the two eyes first), all in frame pixels; `None` when the box is empty or a value is not
/// finite (such a face is not judged).
#[must_use]
pub fn landmark_crop(bbox: [f32; 4], landmarks: &[f32; 10]) -> Option<LandmarkCrop> {
    let [x1, y1, x2, y2] = bbox.map(f64::from);
    let eyes = landmarks[..4].iter().map(|v| f64::from(*v));
    let (w, h) = (x2 - x1, y2 - y1);
    if !(w > 0.0 && h > 0.0) || bbox.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let [ex0, ey0, ex1, ey1]: [f64; 4] = eyes.collect::<Vec<_>>().try_into().ok()?;
    if ![ex0, ey0, ex1, ey1].iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(LandmarkCrop {
        centre: [x1 + w / 2.0, y1 + h / 2.0],
        size: [w * LANDMARK_SCALE, h * LANDMARK_SCALE],
        rotation: normalize_radians(0.0 - (-(ey1 - ey0)).atan2(ex1 - ex0)),
    })
}

impl LandmarkCrop {
    /// The map from an index (or a landmark) of the straight crop to frame pixels: `centre +
    /// R(rotation) ((u / S - 1/2) width, (v / S - 1/2) height)`.
    #[must_use]
    pub fn straight(&self) -> Affine {
        let side = f64::from(LANDMARK_SIZE);
        let (sin, cos) = self.rotation.sin_cos();
        let [w, h] = self.size;
        let [cx, cy] = self.centre;
        let (a, b) = (cos * w / side, -sin * h / side);
        let (c, d) = (sin * w / side, cos * h / side);
        [
            [a, b, cx - cos * w / 2.0 + sin * h / 2.0],
            [c, d, cy - sin * w / 2.0 - cos * h / 2.0],
        ]
    }

    /// The map the warp kernel reads: output index `u` of the crop turned 180 degrees is index
    /// `S - 1 - u` of the straight crop, on both axes.
    #[must_use]
    pub fn turned(&self) -> Affine {
        let last = f64::from(LANDMARK_SIZE - 1);
        let [[a, b, tx], [c, d, ty]] = self.straight();
        [
            [-a, -b, a * last + b * last + tx],
            [-c, -d, c * last + d * last + ty],
        ]
    }

    /// The warp kernel's parameters: the turned map and one tap (MediaPipe's one bilinear sample).
    #[must_use]
    pub fn warp(&self) -> FaceWarp {
        let [[a, b, tx], [c, d, ty]] = self.turned();
        FaceWarp {
            inv: [a, b, tx, c, d, ty].map(|v| v as f32),
            taps: 1,
            ok: true,
        }
    }

    /// A landmark `(x, y)` of the straight crop (crop pixels) in frame pixels.
    #[must_use]
    pub fn project(&self, x: f32, y: f32) -> [f32; 2] {
        let [[a, b, tx], [c, d, ty]] = self.straight();
        let (x, y) = (f64::from(x), f64::from(y));
        [(a * x + b * y + tx) as f32, (c * x + d * y + ty) as f32]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box of 64 x 80 at `(100, 200)` with its eyes `(x0, y0)` and `(x1, y1)`.
    fn crop(eyes: [f32; 4]) -> LandmarkCrop {
        let mut points = [0.0_f32; 10];
        points[..4].copy_from_slice(&eyes);
        landmark_crop([100.0, 200.0, 164.0, 280.0], &points).expect("a crop")
    }

    fn close(got: &Affine, want: &Affine) {
        for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!((g - w).abs() < 1e-9, "{got:?} != {want:?}");
        }
    }

    #[test]
    fn level_eyes_give_the_box_grown_by_half_with_no_turn() {
        // DetectionsToRects: centre (132, 240), size 64 x 80; RectTransformation: 96 x 120;
        // atan2(-0, 24) = 0
        let c = crop([120.0, 230.0, 144.0, 230.0]);
        assert_eq!(
            (c.centre, c.size, c.rotation),
            ([132.0, 240.0], [96.0, 120.0], 0.0)
        );
        // boxPoints at 0 degrees: top-left corner (84, 180) is output (0, 0), bottom-right
        // (180, 300) is (256, 256)
        close(
            &c.straight(),
            &[[96.0 / 256.0, 0.0, 84.0], [0.0, 120.0 / 256.0, 180.0]],
        );
        // the turn: output index u reads straight index 255 - u
        close(
            &c.turned(),
            &[
                [-96.0 / 256.0, 0.0, 84.0 + 255.0 * 96.0 / 256.0],
                [0.0, -120.0 / 256.0, 180.0 + 255.0 * 120.0 / 256.0],
            ],
        );
    }

    #[test]
    fn eyes_one_above_the_other_turn_the_rect_a_quarter() {
        // the right eye 40 px below the left: rotation = -atan2(-40, 0) = pi / 2
        let c = crop([130.0, 200.0, 130.0, 240.0]);
        assert!((c.rotation - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let m = c.straight();
        // boxPoints at 90 degrees: the crop's top-left corner is the rect's corner
        // (cx + h / 2, cy - w / 2) = (192, 192), its x axis runs down the frame
        let at = |u: f64, v: f64| {
            [
                m[0][0] * u + m[0][1] * v + m[0][2],
                m[1][0] * u + m[1][1] * v + m[1][2],
            ]
        };
        let near =
            |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9;
        assert!(near(at(0.0, 0.0), [192.0, 192.0]), "{:?}", at(0.0, 0.0));
        assert!(near(at(256.0, 0.0), [192.0, 288.0]), "{:?}", at(256.0, 0.0));
        assert!(near(at(0.0, 256.0), [72.0, 192.0]), "{:?}", at(0.0, 256.0));
        assert!(near(at(128.0, 128.0), [132.0, 240.0]));
    }

    #[test]
    fn eyes_swapped_turn_the_rect_upside_down() {
        // atan2(-0, -24) = -pi, so 0 - (-pi) = pi, normalised to -pi
        let c = crop([144.0, 230.0, 120.0, 230.0]);
        assert!(
            (c.rotation + std::f64::consts::PI).abs() < 1e-12,
            "{}",
            c.rotation
        );
        let m = c.straight();
        assert!((m[0][0] + 96.0 / 256.0).abs() < 1e-9 && (m[1][1] + 120.0 / 256.0).abs() < 1e-9);
        assert!((m[0][2] - 180.0).abs() < 1e-9 && (m[1][2] - 300.0).abs() < 1e-9);
    }

    #[test]
    fn a_landmark_goes_back_by_the_straight_map_and_the_warp_reads_the_turned_one() {
        let c = crop([118.0, 228.0, 146.0, 236.0]);
        let m = c.straight();
        let [px, py] = c.project(40.0, 200.0);
        assert!((f64::from(px) - (m[0][0] * 40.0 + m[0][1] * 200.0 + m[0][2])).abs() < 1e-4);
        assert!((f64::from(py) - (m[1][0] * 40.0 + m[1][1] * 200.0 + m[1][2])).abs() < 1e-4);
        // the crop's centre goes to the rect's centre
        let [cx, cy] = c.project(128.0, 128.0);
        assert!((cx - 132.0).abs() < 1e-4 && (cy - 240.0).abs() < 1e-4);
        let w = c.warp();
        assert_eq!(w.taps, 1);
        // turned output (0, 0) is straight index (255, 255)
        let t = c.turned();
        let (sx, sy) = (
            m[0][0] * 255.0 + m[0][1] * 255.0 + m[0][2],
            m[1][0] * 255.0 + m[1][1] * 255.0 + m[1][2],
        );
        assert!((t[0][2] - sx).abs() < 1e-9 && (t[1][2] - sy).abs() < 1e-9);
        assert!((f64::from(w.inv[2]) - sx).abs() < 1e-3);
    }

    #[test]
    fn an_empty_box_or_a_point_that_is_not_finite_has_no_crop() {
        let points = [120.0, 230.0, 144.0, 230.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(landmark_crop([100.0, 200.0, 100.0, 280.0], &points).is_none());
        assert!(landmark_crop([100.0, 200.0, 164.0, f32::NAN], &points).is_none());
        let mut bad = points;
        bad[1] = f32::INFINITY;
        assert!(landmark_crop([100.0, 200.0, 164.0, 280.0], &bad).is_none());
        // the nose and mouth points are not read
        let mut rest = points;
        rest[6] = f32::NAN;
        assert!(landmark_crop([100.0, 200.0, 164.0, 280.0], &rest).is_some());
    }
}
