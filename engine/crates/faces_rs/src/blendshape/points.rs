//! The program's input: the 146 points of a face, centred and scaled as the model's first operators do
//! (`MEAN`, `SUB`, `MUL`, `SUM`, `SQRT`, `MEAN`, `DIV` of the source graph), in two rows of padded
//! channels.

use super::POINTS;
use crate::builder::padded;

/// The 146 of the landmarker's 478 points the model reads, in its order: `kLandmarksSubsetIdxs` of
/// MediaPipe's `face_blendshapes_graph.cc` (tag `v1.3.0`, lines 52-63). A manifest naming another
/// subset is refused ([`super::BlendshapeSpec::from_manifest`]).
pub const LANDMARK_SUBSET: [usize; POINTS] = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65,
    66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136,
    144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172,
    173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283,
    284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324,
    332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385,
    386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472,
    473, 474, 475, 476, 477,
];

/// Rows of the program's input: x and y, padded to eight.
pub const INPUT_ROWS: usize = padded(2);

/// Channels of the program's input: the points, padded to a multiple of eight.
pub const INPUT_CHANNELS: usize = padded(POINTS);

/// `f32` values of one image's input.
pub const INPUT_VALUES: usize = INPUT_ROWS * INPUT_CHANNELS;

/// The points centred on their mean and divided by the mean of their distances to it, each sum in
/// the order of the source graph (point by point, `f32`).
///
/// # Errors
///
/// A message for other than [`POINTS`] points or a point that is not finite.
pub fn normalise(points: &[[f32; 2]]) -> Result<Vec<[f32; 2]>, String> {
    if points.len() != POINTS {
        return Err(format!("{} points, {POINTS} expected", points.len()));
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("a landmark that is not finite".into());
    }
    let n = POINTS as f32;
    let mean = |axis: usize| points.iter().map(|p| p[axis]).sum::<f32>() / n;
    let centre = [mean(0), mean(1)];
    let shifted: Vec<[f32; 2]> = points
        .iter()
        .map(|p| [p[0] - centre[0], p[1] - centre[1]])
        .collect();
    let spread = shifted
        .iter()
        .map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt())
        .sum::<f32>()
        / n;
    Ok(shifted
        .iter()
        .map(|p| [p[0] / spread, p[1] / spread])
        .collect())
}

/// The input of one image: [`INPUT_VALUES`] values, x of the normalised points in row 0, y in row 1,
/// zeros everywhere else.
///
/// # Errors
///
/// As [`normalise`].
pub fn input_values(points: &[[f32; 2]]) -> Result<Vec<f32>, String> {
    let unit = normalise(points)?;
    let mut out = vec![0.0; INPUT_VALUES];
    for (i, p) in unit.iter().enumerate() {
        out[i] = p[0];
        out[INPUT_CHANNELS + i] = p[1];
    }
    Ok(out)
}
